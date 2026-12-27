// chat_session_concept.cpp — the concept-creation loop wired into the chat session (concept_loop.h is the pure state
// machine; this file does the I/O): residuals from the graph, the question in the chat, the look (turn, frame, crop), the
// VLM question, the two Python drivers as asynchronous QProcesses, the start of the new agent through the fleet tools, and
// the graph confirmation. Everything runs on the main thread (the digest timer, queued Qt signals); no raw threads.
#include <set>
#include "chat_session.h"

#include <array>
#include <chrono>
#include <filesystem>
#include <limits>
#include <numbers>
#include <print>

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QRegularExpression>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "concept_view.h"
#include "image_prep.h"
#include "remembered_goto.h"   // turn_to_face_deg
#include "residual_facts.h"

namespace rc::chat
{

namespace
{
QString q(const std::string& s) { return QString::fromStdString(s); }

std::int64_t wall_ms()   // the clock read_residuals stamps ResidualObs with (system_clock, ms)
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

QString strip_think_c(QString s)
{
    static const QRegularExpression re(QStringLiteral("<think>.*?</think>"), QRegularExpression::DotMatchesEverythingOption);
    return s.remove(re).trimmed();
}

/// The ZED's pinhole model for a frame of cols x rows (the graph's intrinsics scaled to it); nullopt if unreadable.
std::optional<concept_view::PinholeCamera> zed_camera(DSR::DSRGraph& G, int cols, int rows)
{
    const auto zn = G.get_node("zed");
    if (not zn.has_value()) return std::nullopt;
    const auto w = G.get_attrib_by_name<cam_rgb_width_att>(*zn);
    const auto h = G.get_attrib_by_name<cam_rgb_height_att>(*zn);
    const auto fx = G.get_attrib_by_name<cam_rgb_focalx_att>(*zn);
    const auto fy = G.get_attrib_by_name<cam_rgb_focaly_att>(*zn);
    if (not (w and h and fx and fy) or *w <= 0 or *h <= 0 or *fx <= 0 or *fy <= 0) return std::nullopt;
    return concept_view::PinholeCamera{cols, rows, static_cast<double>(*fx) * cols / *w, static_cast<double>(*fy) * rows / *h};
}

/// The residual box's 8 corners in the ZED frame (zed <- node at ts 0, main thread); nullopt if there is no transform.
std::optional<std::vector<std::array<double, 3>>> corners_in_zed(DSR::InnerEigenAPI& inner, const ResidualObs& o)
{
    const auto T = inner.get_transformation_matrix("zed", o.room_name);   // the cluster is a box in the ROOM frame
    if (not T.has_value()) return std::nullopt;
    const Eigen::Vector3d centre(o.x, o.y, o.z);
    const Eigen::AngleAxisd R(static_cast<double>(o.yaw), Eigen::Vector3d::UnitZ());
    std::vector<std::array<double, 3>> out;
    for (const double sx : {-0.5, 0.5})
        for (const double sy : {-0.5, 0.5})
            for (const double sz : {-0.5, 0.5})
            {
                const Eigen::Vector3d p = *T * (centre + R * Eigen::Vector3d(sx * o.w, sy * o.d, sz * o.h));
                out.push_back({p.x(), p.y(), p.z()});
            }
    return out;
}

cv::Point2d to_pixel(const std::array<double, 3>& p, const concept_view::PinholeCamera& c)   // ZED frame: x right, y depth, z up
{
    return {c.w / 2.0 + c.fx * p[0] / p[1], c.h / 2.0 - c.fy * p[2] / p[1]};
}

/// Pixel counts of the cluster's footprint by how the ZED depth relates to it (concept_view::classify_view).
struct OverlayStats { int seen = 0, hidden = 0, through = 0, unknown = 0; double scene_median = 0, near_median = 0; };

/// What the owner sees on the canvas (owner 12-19): the ZED frame with the cluster's unexplained cells (each a cell x cell
/// column from the floor to its top, near-plane clipped and projected), its box in green and the VLM crop in yellow. With a
/// depth image each covered pixel is compared with the cells' nearest/farthest depth there: cells the camera SEES are
/// filled red, cells HIDDEN behind something nearer are only outlined red, and where the camera SEES THROUGH them (the
/// scene is farther than the cells: they are empty space from here) they are filled magenta.
cv::Mat residual_overlay(const cv::Mat& frame, const Eigen::Transform<double, 3, Eigen::Affine>& zed_from_room,
                         const std::vector<std::array<float, 3>>& cells, float cell, const std::vector<std::array<double, 3>>& box,
                         const concept_view::PinholeCamera& cam, const std::optional<concept_view::PixelRect>& rect,
                         const cv::Mat& depth, OverlayStats& stats)
{
    cv::Mat out = frame.clone();
    const double inf = std::numeric_limits<double>::infinity();
    cv::Mat dnear(frame.size(), CV_64F, cv::Scalar(inf)), dfar(frame.size(), CV_64F, cv::Scalar(0.0));
    cv::Mat any = cv::Mat::zeros(frame.size(), CV_8U);
    const double lim = 4.0 * std::max(cam.w, cam.h);   // far-off-image points stay finite for fillConvexPoly
    const auto ipt = [&](const std::array<double, 3>& p)
    {
        const cv::Point2d u = to_pixel(p, cam);
        return cv::Point(static_cast<int>(std::clamp(u.x, -lim, lim)), static_cast<int>(std::clamp(u.y, -lim, lim)));
    };
    const cv::Rect img(0, 0, frame.cols, frame.rows);
    for (const auto& c : cells)
    {
        std::vector<std::array<double, 3>> cube;   // corner bits 4*ix + 2*iy + iz, as clip_at_near expects
        for (const double sx : {-0.5, 0.5})
            for (const double sy : {-0.5, 0.5})
                for (const double top : {0.0, 1.0})
                {
                    const Eigen::Vector3d q = zed_from_room * Eigen::Vector3d(c[0] + sx * cell, c[1] + sy * cell,
                                                                              top * std::max(c[2], cell));
                    cube.push_back({q.x(), q.y(), q.z()});
                }
        const auto vis = concept_view::clip_at_near(cube);
        if (vis.size() < 3) continue;
        std::vector<cv::Point> pts, hull;
        double nr = inf, fr = 0.0;
        for (const auto& p : vis) { pts.push_back(ipt(p)); nr = std::min(nr, p[1]); fr = std::max(fr, p[1]); }
        cv::convexHull(pts, hull);
        const cv::Rect bb = cv::boundingRect(hull) & img;
        if (bb.empty()) continue;
        cv::Mat m = cv::Mat::zeros(bb.size(), CV_8U);
        for (auto& h : hull) h -= bb.tl();
        cv::fillConvexPoly(m, hull, 255);
        cv::Mat n = dnear(bb), f = dfar(bb);
        cv::Mat nmin, fmax;
        cv::min(n, nr, nmin); nmin.copyTo(n, m);
        cv::max(f, fr, fmax); fmax.copyTo(f, m);
        any(bb).setTo(255, m);
    }
    cv::Mat seen = cv::Mat::zeros(frame.size(), CV_8U), hidden = seen.clone(), through = seen.clone();
    std::vector<double> scene_s, near_s;   // a sample for the log's medians (units sanity check)
    cv::Mat d;
    if (not depth.empty()) cv::resize(depth, d, frame.size(), 0, 0, cv::INTER_NEAREST);
    const cv::Rect roi = cv::boundingRect(any);
    for (int y = roi.y; y < roi.y + roi.height; ++y)
        for (int x = roi.x; x < roi.x + roi.width; ++x)
        {
            if (not any.at<uchar>(y, x)) continue;
            const double sc = d.empty() ? std::numeric_limits<double>::quiet_NaN() : static_cast<double>(d.at<float>(y, x));
            if (((x + y) % 7) == 0) { scene_s.push_back(sc); near_s.push_back(dnear.at<double>(y, x)); }
            switch (concept_view::classify_view(sc, dnear.at<double>(y, x), dfar.at<double>(y, x)))
            {
                case concept_view::CellView::seen: seen.at<uchar>(y, x) = 255; ++stats.seen; break;
                case concept_view::CellView::hidden: hidden.at<uchar>(y, x) = 255; ++stats.hidden; break;
                case concept_view::CellView::through: through.at<uchar>(y, x) = 255; ++stats.through; break;
                case concept_view::CellView::unknown: seen.at<uchar>(y, x) = 255; ++stats.unknown; break;   // no depth: draw as before
            }
        }
    const auto median = [](std::vector<double> v)
    {
        std::erase_if(v, [](double a) { return not std::isfinite(a); });
        if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
        std::ranges::nth_element(v, v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2));
        return v[v.size() / 2];
    };
    stats.scene_median = median(scene_s);
    stats.near_median = median(near_s);
    const auto tint = [&](const cv::Mat& mask, const cv::Scalar& colour)
    {
        cv::Mat t;
        cv::addWeighted(out, 0.55, cv::Mat(out.size(), out.type(), colour), 0.45, 0.0, t);
        t.copyTo(out, mask);
    };
    const auto outline = [&](const cv::Mat& mask, const cv::Scalar& colour, int th)
    {
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        cv::drawContours(out, contours, -1, colour, th, cv::LINE_AA);
    };
    tint(seen, cv::Scalar(0, 0, 255));
    tint(through, cv::Scalar(255, 0, 255));
    outline(seen, cv::Scalar(0, 0, 255), 2);
    outline(hidden, cv::Scalar(0, 0, 255), 1);
    outline(through, cv::Scalar(255, 0, 255), 2);
    if (box.size() == 8)
        for (int i = 0; i < 8; ++i)
            for (const int bit : {1, 2, 4})
            {
                const int j = i ^ bit;
                if (j < i) continue;
                auto a = box[i], b = box[j];
                const double near = concept_view::kNearPlane;
                if (a[1] < near and b[1] < near) continue;
                if (a[1] < near or b[1] < near)
                {
                    auto& behind = a[1] < near ? a : b;
                    const auto& front = a[1] < near ? b : a;
                    const double t = (near - behind[1]) / (front[1] - behind[1]);
                    behind = {behind[0] + t * (front[0] - behind[0]), near, behind[2] + t * (front[2] - behind[2])};
                }
                cv::line(out, ipt(a), ipt(b), cv::Scalar(0, 200, 0), 2, cv::LINE_AA);
            }
    if (rect.has_value()) cv::rectangle(out, cv::Rect(rect->x, rect->y, rect->w, rect->h), cv::Scalar(0, 220, 255), 2);
    cv::putText(out, depth.empty() ? "unexplained cells (red)  box (green)  crop (yellow)  [no depth]"
                                   : "seen (red)  hidden (red outline)  seen through = empty (magenta)  box (green)  crop (yellow)",
                {12, 28}, cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
    return out;
}

QImage bgr_to_qimage(const cv::Mat& bgr)
{
    return QImage(bgr.data, bgr.cols, bgr.rows, static_cast<qsizetype>(bgr.step), QImage::Format_BGR888).copy();
}

std::string dir_safe(std::string_view label)
{
    std::string s(label);
    for (auto& c : s) if (not std::isalnum(static_cast<unsigned char>(c))) c = '_';
    return s;
}
}   // namespace

// ── every digest tick ───────────────────────────────────────────────────────────────────────────────────────────

void ChatSession::tick_concept()
{
    if (not cfg_.concept_cfg.enabled or not inner_ or not G_) return;
    const std::int64_t now = wall_ms();
    if (const auto obs = residual_reader_.read_residuals(*G_, *inner_); obs.has_value())   // only on a new grid stamp
    {
        residual_watch_.update(*obs, now);
        concept_select_dirty_ = true;   // a new grid: the visibility ranking below is recomputed once
        // Diagnostic (12-19, "a vertical bar at different places"): the components of the latest grid read, overwritten
        // each stamp, so what the loop can ask about is inspectable from outside.
        QJsonArray comps;
        for (const auto& o : *obs)
            comps.append(QJsonObject{{"id", static_cast<qint64>(o.id)}, {"x", o.x}, {"y", o.y}, {"w", o.w}, {"d", o.d}, {"h", o.h},
                                     {"yaw", o.yaw}, {"n", o.n_cells}, {"room", q(o.room_name)}});
        if (QFile f(q(cfg_.log_dir) + "/residual_components.json"); f.open(QIODevice::WriteOnly | QIODevice::Truncate))
            f.write(QJsonDocument(QJsonObject{{"t", static_cast<qint64>(now)}, {"cell", residual_reader_.cell_size()},
                                              {"components", comps}}).toJson(QJsonDocument::Compact));
    }
    residual_watch_.set_busy(concept_loop_.busy());
    using St = ConceptLoop::Stage;
    switch (concept_loop_.stage())
    {
        case St::asked:
            if (concept_overlay_pending_)
            {
                if (auto fr = cameras_.grab(Camera::front); fr.has_value())
                {
                    concept_overlay_pending_ = false;
                    concept_show_overlay(fr->bgr.clone(), false);
                }
                else if (not concept_overlay_logged_)
                {
                    concept_overlay_logged_ = true;
                    log_.write("concept_overlay_wait", QJsonObject{{"why", q(fr.error())}});
                }
            }
            // An unanswered question: the loop's own window rule turns a late message into "no" and parks the node.
            if (cfg_.concept_cfg.confirm_window_s > 0 and now - concept_asked_ms_ > concept_loop_.confirm_window_ms())
            {
                log_.write("concept_ask_expired", QJsonObject{{"residual", q(concept_obs_.name)}});
                concept_quiet_until_turn_ = user_turn_ + 1;   // unanswered: no new question until the person writes again
                concept_handle(concept_loop_.on_owner_message("", true, now));
            }
            break;
        case St::looking:
            if (concept_phase_ == ConceptPhase::turning)
            {
                const IntentionStatus s = intention_.read();
                if (s.stamp == concept_turn_stamp_ and not s.state.empty() and s.state != "in_progress")
                {
                    if (s.state == "completed") concept_capture();
                    else concept_handle(concept_loop_.on_look_done(false, "turn " + s.state));
                }
                else if (now - concept_phase_ms_ > fleet::kStartWaitMs)
                    concept_handle(concept_loop_.on_look_done(false, "the turn toward it did not finish in time"));
            }
            break;
        case St::vlm:
            if (concept_phase_ == ConceptPhase::vlm_wait) concept_send_vlm();   // the chat model was busy
            break;
        case St::confirming:
            concept_handle(concept_loop_.on_graph(concept_object_covers_centre(),
                                                  residual_grid::gone(residual_reader_.components(), concept_obs_.x, concept_obs_.y), now));   // no component holds the old centre
            break;
        case St::idle:
        case St::done:
        case St::failed:
        {
            // Raise a candidate only when nothing else is waiting on the person (the same quiet test as LTOM's questions).
            const bool quiet = not llm_->busy() and not planner_.has_value() and not pending_mission_.has_value() and
                               not pending_claim_.has_value() and not posted_claim_.has_value() and not raised_.has_value();
            if (not quiet or user_turn_ < concept_quiet_until_turn_) break;
            if (not concept_select_dirty_) break;
            concept_select_dirty_ = false;
            const auto cand = concept_pick_visible();
            if (not cand.has_value()) break;
            // Where it lies from the robot, in the words a person uses ("in front of me"); the room when it cannot be placed.
            std::string_view where;
            if (const auto Tb = inner_->get_transformation_matrix("body", cand->room_name); Tb.has_value())   // body <- room
            {
                const Eigen::Vector3d p = *Tb * Eigen::Vector3d(cand->x, cand->y, cand->z);
                where = where_of_turn(turn_to_face_deg(p.x(), p.y()));
            }
            const auto act = concept_loop_.on_candidate(*cand, now, where);
            if (act.kind == ConceptLoop::Action::none) break;
            concept_obs_ = *cand;
            concept_where_ = where.empty() ? "in " + cand->room_name : std::string(where);
            log_.write("concept_candidate", QJsonObject{{"residual", q(cand->name)}, {"x", cand->x}, {"y", cand->y}, {"w", cand->w},
                                                        {"d", cand->d}, {"h", cand->h}, {"n", cand->n_cells}, {"where", q(concept_where_)}});
            concept_overlay_pending_ = true;   // shown WITH the question, before any yes (owner 12-19); retried below until a frame exists
            concept_ask_turn_ = user_turn_;
            concept_asked_ms_ = now;
            concept_label_.clear();
            concept_agent_.clear();
            concept_phase_ = ConceptPhase::none;
            concept_run_dir_.clear();
            concept_handle(act);
            break;
        }
        default: break;
    }
}

bool ChatSession::concept_consume_message(const QString& text)
{
    if (not cfg_.concept_cfg.enabled or concept_loop_.stage() != ConceptLoop::Stage::asked) return false;
    // Same notion as fleet_control's confirmation: only a message typed AFTER the question can answer it.
    const bool is_new = user_turn_ > concept_ask_turn_;
    const auto act = concept_loop_.on_owner_message(text.toStdString(), is_new, wall_ms());
    log_.write("concept_owner_message", QJsonObject{{"text", text}, {"new", is_new}, {"started", act.kind != ConceptLoop::Action::none}});
    if (act.kind == ConceptLoop::Action::none)
    {
        concept_park_sync();   // a "no": the loop parked the node, the watch must agree
        return false;          // the message is the person's business as usual
    }
    concept_handle(act);
    return true;
}

void ChatSession::concept_park_sync()
{
    using St = ConceptLoop::Stage;
    const auto st = concept_loop_.stage();
    if ((st == St::idle or st == St::done or st == St::failed) and concept_obs_.id != 0) residual_watch_.park(concept_obs_.id);
    residual_watch_.set_busy(concept_loop_.busy());
}

// ── action -> handler ───────────────────────────────────────────────────────────────────────────────────────────

void ChatSession::concept_handle(const ConceptLoop::Action& act)
{
    using K = ConceptLoop::Action;
    if (act.kind != K::none)
        log_.write("concept_action", QJsonObject{{"kind", static_cast<int>(act.kind)}, {"text", q(act.text)}});
    switch (act.kind)
    {
        case K::none: break;
        case K::say: say_now(act.text); break;
        case K::look:
            say_now("Looking at it now.");
            concept_look();
            break;
        case K::ask_vlm: concept_send_vlm(); break;
        case K::run_create:
        {
            concept_label_ = act.text;
            // The run folder takes the label's name now that it is known.
            const QDir old(concept_run_dir_);
            const QString renamed = QDir::cleanPath(old.absolutePath() + "/../" +
                                    old.dirName().section('_', 0, 1) + "_" + q(dir_safe(concept_label_)));
            if (QDir().rename(concept_run_dir_, renamed)) concept_run_dir_ = renamed;
            concept_write("description.txt", concept_description_.toUtf8());
            const QDir repo(q(cfg_.concept_cfg.repo));
            QStringList args{repo.absoluteFilePath("tools/class_gen/create_concept.py"), q(concept_label_),
                             "--run-dir", concept_run_dir_, "--description-file",
                             QDir(concept_run_dir_).absoluteFilePath("description.txt"), "--repo", repo.absolutePath(),
                             "--ollama-url", cfg_.llm.url, "--model", cfg_.llm.model};
            if (cfg_.llm_backend == "anthropic") args << "--llm" << "claude";   // Gemma may be unloaded: the card is drafted on Claude
            if (cfg_.concept_cfg.accept_failed_fit) args << "--accept-failed-fit";
            if (cfg_.concept_cfg.box_only) args << "--box-only";
            concept_run_driver(true, args);
            break;
        }
        case K::run_install:
        {
            QStringList ids;
            for (const auto& a : system_.agents()) ids << QString::number(a.id);   // every [Agent] id in the graph, stale ones too
            const QDir repo(q(cfg_.concept_cfg.repo));
            concept_run_driver(false, {repo.absoluteFilePath("tools/class_gen/install_concept.py"), q(act.text),
                                       "--live-ids", ids.join(','), "--repo", repo.absolutePath()});
            break;
        }
        case K::start_agent: concept_start_agent(act.text); break;
        case K::report: concept_report(act.text); break;
    }
    concept_park_sync();
}

// ── look: turn if out of view, then frame + crop ────────────────────────────────────────────────────────────────

void ChatSession::concept_look()
{
    const QString ts = QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss");
    concept_run_dir_ = QDir(q(cfg_.concept_cfg.runs_dir)).absoluteFilePath(ts + "_unlabelled");
    if (not QDir().mkpath(concept_run_dir_))
    {
        concept_handle(concept_loop_.on_look_done(false, "the run folder could not be created: " + concept_run_dir_.toStdString()));
        return;
    }
    concept_phase_ = ConceptPhase::none;
    auto fr = cameras_.grab(Camera::front);
    if (not fr.has_value())
    {
        concept_handle(concept_loop_.on_look_done(false, fr.error()));
        return;
    }
    const auto cam = zed_camera(*G_, fr->bgr.cols, fr->bgr.rows);
    const auto corners = corners_in_zed(*inner_, concept_obs_);
    if (cam.has_value() and corners.has_value() and concept_view::crop_of_corners(*corners, *cam).has_value())
    {
        concept_capture();   // already in view
        return;
    }
    // Out of view: turn in place toward the cluster centre (body frame), through the same gate the chat's move_relative uses.
    const auto Tb = inner_->get_transformation_matrix("body", concept_obs_.room_name);   // body <- room
    if (not Tb.has_value())
    {
        concept_handle(concept_loop_.on_look_done(false, "I cannot place the cluster relative to myself"));
        return;
    }
    const Eigen::Vector3d in_body = *Tb * Eigen::Vector3d(concept_obs_.x, concept_obs_.y, concept_obs_.z);
    const int turn = turn_to_face_deg(in_body.x(), in_body.y());
    if (turn == 0)
    {
        concept_capture();
        return;
    }
    const QString res = dispatch({.name = "move_relative", .distance_m = 0.0, .turn_deg = static_cast<double>(turn)}, "concept_loop");
    if (not res.startsWith("OK"))
    {
        concept_handle(concept_loop_.on_look_done(false, "the turn toward it was not possible: " + res.toStdString()));
        return;
    }
    concept_turn_stamp_ = sent_stamp_;
    concept_phase_ = ConceptPhase::turning;
    concept_phase_ms_ = wall_ms();
}

std::optional<ResidualObs> ChatSession::concept_pick_visible()
{
    // Owner 12-19: it asked about a cluster behind a wall. Rank the candidates by how much of each the camera SEES from
    // here (pixels whose measured depth matches the cells): a look is worth what it can see, so a fully hidden cluster is
    // worth nothing from this spot and is not asked about. No depth or no frame yet: nothing is asked (a crop of the
    // occluder is what made the VLM say "sofa" for a cluster behind the sofa).
    const auto all = residual_watch_.candidates();
    if (all.empty()) return std::nullopt;
    auto fr = cameras_.grab(Camera::front);
    auto depth = cameras_.grab_depth();
    if (not fr.has_value() or not depth.has_value()) return std::nullopt;
    const auto cam = zed_camera(*G_, fr->bgr.cols, fr->bgr.rows);
    if (not cam.has_value()) return std::nullopt;
    std::optional<ResidualObs> best;
    int best_px = 0;
    QJsonArray ranked;
    for (const auto& c : all)
    {
        const auto T = inner_->get_transformation_matrix("zed", c.room_name);
        if (not T.has_value()) continue;
        const auto corners = corners_in_zed(*inner_, c);
        OverlayStats st;
        (void)residual_overlay(fr->bgr, *T, residual_reader_.cells_of(c.id), residual_reader_.cell_size(),
                               corners.value_or(std::vector<std::array<double, 3>>{}), *cam, std::nullopt, *depth, st);
        ranked.append(QJsonObject{{"residual", q(c.name)}, {"n", c.n_cells}, {"seen_px", st.seen}, {"hidden_px", st.hidden},
                                  {"through_px", st.through}});
        if (st.seen > best_px) { best_px = st.seen; best = c; }
    }
    log_.write("concept_ranking", QJsonObject{{"candidates", ranked}, {"picked", best.has_value() ? q(best->name) : QString()}});
    return best;
}

void ChatSession::concept_show_overlay(const cv::Mat& frame, bool save)
{
    const auto cam = zed_camera(*G_, frame.cols, frame.rows);
    const auto T = inner_->get_transformation_matrix("zed", concept_obs_.room_name);
    if (not cam.has_value() or not T.has_value())
    {
        log_.write("concept_overlay_skip", QJsonObject{{"camera", cam.has_value()}, {"zed_from_room", T.has_value()}});
        return;
    }
    const auto corners = corners_in_zed(*inner_, concept_obs_);
    const auto rect = corners.has_value() ? concept_view::crop_of_corners(*corners, *cam) : std::nullopt;
    const auto depth = cameras_.grab_depth();
    OverlayStats st;
    const cv::Mat ov = residual_overlay(frame, *T, residual_reader_.cells_of(concept_obs_.id), residual_reader_.cell_size(),
                                        corners.value_or(std::vector<std::array<double, 3>>{}), *cam, rect,
                                        depth.has_value() ? *depth : cv::Mat{}, st);
    // Debug (12-19): the depth image, colour-coded (0..8 m), with the RGB frame blended in, to check the two line up.
    if (depth.has_value() and not depth->empty())
    {
        cv::Mat d8, dc, dr, blend;
        cv::Mat clipped;
        cv::min(cv::max(*depth, 0.0), 8.0, clipped);
        clipped.convertTo(d8, CV_8U, 255.0 / 8.0);
        cv::applyColorMap(d8, dc, cv::COLORMAP_TURBO);
        cv::resize(dc, dr, frame.size(), 0, 0, cv::INTER_NEAREST);
        cv::addWeighted(dr, 0.6, ov, 0.4, 0.0, blend);
        for (int m = 1; m <= 8; ++m)
            cv::putText(blend, std::format("{} m", m), {12 + (m - 1) * 70, frame.rows - 12}, cv::FONT_HERSHEY_SIMPLEX, 0.6,
                        cv::Scalar(255, 255, 255), 2);
        cv::imwrite(cfg_.log_dir + "/depth_debug.png", blend);
        cv::imwrite(cfg_.log_dir + "/overlay_debug.png", ov);
        log_.write("concept_depth_size", QJsonObject{{"depth_w", depth->cols}, {"depth_h", depth->rows}, {"rgb_w", frame.cols}, {"rgb_h", frame.rows}});
    }
    // The phantom check (owner 12-19): how much of the cluster the camera sees, cannot see, or sees straight through.
    const int covered = st.seen + st.hidden + st.through;
    log_.write("concept_overlay", QJsonObject{{"residual", q(concept_obs_.name)}, {"seen_px", st.seen}, {"hidden_px", st.hidden},
                                              {"through_px", st.through}, {"no_depth_px", st.unknown},
                                              {"scene_depth_median_m", st.scene_median}, {"cell_near_median_m", st.near_median},
                                              {"depth", depth.has_value() ? QString("ok") : q(depth.error())}});
    canvas_stop();
    canvas_job_ = CanvasJob{};   // nothing script-drawn is on the canvas now: save_drawing must not keep an older script
    window_->show_canvas();
    QString title = rect.has_value() ? QStringLiteral("unexplained, %1").arg(q(concept_where_))
                                     : QStringLiteral("unexplained, %1 (out of view)").arg(q(concept_where_));
    if (covered > 0)
        title += QStringLiteral(" — camera: %1% seen, %2% hidden, %3% seen through")
                     .arg(100 * st.seen / covered).arg(100 * st.hidden / covered).arg(100 * st.through / covered);
    window_->canvas()->show_drawing(title, bgr_to_qimage(ov), false, QString(), false);
    if (save)
        if (std::vector<uchar> buf; cv::imencode(".jpg", ov, buf))
            concept_write("overlay.jpg", QByteArray(reinterpret_cast<const char*>(buf.data()), static_cast<qsizetype>(buf.size())));
}

void ChatSession::concept_capture()
{
    concept_phase_ = ConceptPhase::none;
    auto fr = cameras_.grab(Camera::front);
    if (not fr.has_value())
    {
        concept_handle(concept_loop_.on_look_done(false, fr.error()));
        return;
    }
    const cv::Mat frame = fr->bgr.clone();   // deep copy: the grabber's cache is not ours
    const auto full = prepare_image(frame, cfg_.look_max_side, cfg_.look_jpeg_quality);
    if (not full.has_value())
    {
        concept_handle(concept_loop_.on_look_done(false, "the frame could not be encoded"));
        return;
    }
    concept_frame_jpeg_ = QByteArray(reinterpret_cast<const char*>(full->jpeg.data()), static_cast<qsizetype>(full->jpeg.size()));
    concept_crop_jpeg_.clear();
    std::optional<concept_view::PixelRect> rect;
    const auto cam = zed_camera(*G_, frame.cols, frame.rows);
    const auto corners = corners_in_zed(*inner_, concept_obs_);
    if (cam.has_value() and corners.has_value()) rect = concept_view::crop_of_corners(*corners, *cam);
    if (rect.has_value())
    {
        const cv::Mat crop = frame(cv::Rect(rect->x, rect->y, rect->w, rect->h)).clone();
        if (const auto c = prepare_image(crop, cfg_.look_max_side, cfg_.look_jpeg_quality); c.has_value())
            concept_crop_jpeg_ = QByteArray(reinterpret_cast<const char*>(c->jpeg.data()), static_cast<qsizetype>(c->jpeg.size()));
    }
    concept_write("frame.jpg", concept_frame_jpeg_);
    concept_show_overlay(frame, true);   // the canvas (owner 12-19): what it asks about, on the frame it saw
    if (not concept_crop_jpeg_.isEmpty()) concept_write("crop.jpg", concept_crop_jpeg_);
    const QJsonObject res{{"id", static_cast<qint64>(concept_obs_.id)}, {"name", q(concept_obs_.name)}, {"room", q(concept_obs_.room_name)},
                          {"x", concept_obs_.x}, {"y", concept_obs_.y}, {"w", concept_obs_.w}, {"d", concept_obs_.d},
                          {"h", concept_obs_.h}, {"crop", rect.has_value()}};
    // Diagnostic: what the crop was computed from (zed-frame corners, camera, resulting rect) so a bad crop is visible in the log.
    QJsonArray zc;
    if (corners.has_value())
        for (const auto& p : *corners) zc.append(QJsonArray{p[0], p[1], p[2]});
    QJsonObject ev = res;
    ev.insert("yaw", static_cast<double>(concept_obs_.yaw));
    ev.insert("z", static_cast<double>(concept_obs_.z));
    ev.insert("zed_corners", zc);
    ev.insert("frame_wh", QJsonArray{frame.cols, frame.rows});
    if (cam.has_value()) ev.insert("cam", QJsonObject{{"fx", cam->fx}, {"fy", cam->fy}});
    if (rect.has_value()) ev.insert("rect", QJsonArray{rect->x, rect->y, rect->w, rect->h});
    concept_write("residual.json", QJsonDocument(res).toJson());
    log_.write("concept_look", ev);
    // No corner projects even after turning: say so and stop; the VLM is not asked (spec step 3).
    const auto verdict = concept_view::look_verdict(rect);
    concept_handle(concept_loop_.on_look_done(verdict.has_value(), verdict.has_value() ? std::string{} : verdict.error()));
}

// ── the VLM question ────────────────────────────────────────────────────────────────────────────────────────────

std::vector<std::string> ChatSession::concept_accepted_labels()
{
    if (concept_accepted_.empty())
    {
        QFile f(q(cfg_.concept_cfg.retina_config));
        if (f.open(QIODevice::ReadOnly)) concept_accepted_ = concept_view::parse_accepted_labels(f.readAll().toStdString());
    }
    return concept_accepted_;
}

std::vector<std::string> ChatSession::concept_vocabulary()
{
    std::set<std::string> existing;
    const QDir dir(QDir(q(cfg_.concept_cfg.repo)).absoluteFilePath("common/concept_manifest"));
    for (const auto& f : dir.entryList({"*.concept.toml"}, QDir::Files))
        existing.insert(f.chopped(QStringLiteral(".concept.toml").size()).toStdString());
    return concept_view::usable_labels(concept_accepted_labels(), existing);
}

void ChatSession::concept_send_vlm()
{
    if (concept_accepted_labels().empty())
    {
        concept_handle(concept_loop_.on_vlm(std::unexpected("retina's accepted_labels could not be read from " + cfg_.concept_cfg.retina_config), {}));
        return;
    }
    const auto labels = concept_vocabulary();
    if (labels.empty())
    {
        concept_handle(concept_loop_.on_no_vocabulary());
        return;
    }
    if (llm_->busy() or planner_.has_value())   // one request at a time: ask again on the next tick
    {
        concept_phase_ = ConceptPhase::vlm_wait;
        return;
    }
    const bool with_crop = not concept_crop_jpeg_.isEmpty();
    // With a crop the VLM gets the crop ONLY: given the whole frame too, gemma named whatever was salient in it (live
    // 12-19: the radiator at the frame's edge, twice, while the crop showed the sofa). frame.jpg stays in the run folder.
    const QJsonArray images{QString::fromLatin1((with_crop ? concept_crop_jpeg_ : concept_frame_jpeg_).toBase64())};
    const QJsonArray msgs{QJsonObject{{"role", "user"}, {"content", q(concept_view::vlm_prompt(labels, with_crop))}, {"images", images}}};
    concept_vlm_reply_.clear();
    concept_phase_ = ConceptPhase::vlm_sent;
    const bool ok = llm_->chat(msgs, {}, LlmClient::Callbacks{
        .on_token = [this](const QString& tok) { concept_vlm_reply_ += tok; },
        .on_tool_calls = {},
        .on_done = [this](const ChatStats&) { concept_on_vlm_reply(strip_think_c(concept_vlm_reply_)); },
        .on_error = [this](const QString& err)
        {
            if (concept_loop_.stage() != ConceptLoop::Stage::vlm) return;
            concept_phase_ = ConceptPhase::none;
            concept_handle(concept_loop_.on_vlm(std::unexpected(err.toStdString()), {}));
        },
    }, RequestOptions{.model = {}, .temperature = 0.0, .stream = false});
    if (not ok)
    {
        concept_phase_ = ConceptPhase::vlm_wait;   // the client was busy after all: try again next tick
    }
}

void ChatSession::concept_on_vlm_reply(const QString& reply)
{
    if (concept_loop_.stage() != ConceptLoop::Stage::vlm) return;
    concept_phase_ = ConceptPhase::none;
    auto ans = parse_vlm_answer(concept_view::extract_json_object(reply.toStdString()));
    if (ans.has_value())
    {
        ans->label = concept_view::normalize_label(ans->label);   // retina's own normalisation (tv -> monitor)
        concept_description_ = q(ans->description);
    }
    concept_write("vlm.json", QJsonDocument(QJsonObject{{"label", ans.has_value() ? q(ans->label) : QString{}},
                                                         {"description", concept_description_}, {"raw", reply},
                                                         {"error", ans.has_value() ? QString{} : q(ans.error())}}).toJson());
    concept_handle(concept_loop_.on_vlm(ans, concept_vocabulary()));
}

// ── the two drivers ─────────────────────────────────────────────────────────────────────────────────────────────

void ChatSession::concept_run_driver(bool create, const QStringList& args)
{
    concept_proc_create_ = create;   // before any early return: concept_driver_finished reads it
    if (concept_proc_.state() != QProcess::NotRunning)
    {
        concept_driver_finished(R"({"status":"failed","stage":"driver","reason":"a previous driver is still running"})");
        return;
    }
    concept_proc_timed_out_ = false;
    concept_proc_out_.clear();
    concept_write("create.log", QStringLiteral("\n=== %1 %2 ===\n").arg(create ? "create" : "install", args.join(' ')).toUtf8());
    concept_proc_.setProgram(q(cfg_.concept_cfg.python));
    concept_proc_.setArguments(args);
    concept_proc_.setWorkingDirectory(QDir(q(cfg_.concept_cfg.repo)).absolutePath());
    concept_proc_.setStandardInputFile(QProcess::nullDevice());
    concept_proc_.setProcessChannelMode(QProcess::SeparateChannels);
    concept_proc_timer_.start(cfg_.concept_cfg.driver_timeout_s * 1000);
    concept_proc_.start();   // asynchronous: finished() / errorOccurred() (connected in start()) carry on
}

void ChatSession::concept_driver_finished(const std::string& line)
{
    log_.write("concept_driver", QJsonObject{{"create", concept_proc_create_}, {"line", q(line)}});
    if (not concept_proc_create_) concept_write("install.json", QByteArray::fromStdString(line) + "\n");
    const auto act = concept_proc_create_ ? concept_loop_.on_create(line) : concept_loop_.on_install(line);
    concept_handle(act);
}

void ChatSession::concept_start_agent(const std::string& agent)
{
    concept_agent_ = agent;
    if (std::ranges::find(fleet_policy_.agents, agent) == fleet_policy_.agents.end()) fleet_policy_.agents.push_back(agent);
    const QString res = do_agent_control(QJsonObject{{"action", "start"}, {"agent", q(agent)}});
    const bool ok = res.startsWith("OK");
    if (not ok) window_->append_system(QStringLiteral("agents — ") + res);   // refused / busy with another op / no executable
    // Defer to the fleet timer only when the op in progress is OUR start; anything else would never end for us.
    if (ok and fleet_op_.has_value() and fleet_op_->agent() == agent and fleet_op_->action() == fleet::Action::start) return;
    concept_handle(concept_loop_.on_agent_started(ok));
}

void ChatSession::concept_report(const std::string& text)
{
    say_now(text);
    concept_write("verdict.json", QJsonDocument(QJsonObject{{"text", q(text)}, {"label", q(concept_label_)}, {"agent", q(concept_agent_)},
                                                             {"residual", q(concept_obs_.name)}}).toJson());
}

void ChatSession::concept_write(const char* file, const QByteArray& bytes) const
{
    if (concept_run_dir_.isEmpty()) return;
    QFile f(QDir(concept_run_dir_).absoluteFilePath(file));
    if (f.open(QIODevice::WriteOnly | QIODevice::Append)) f.write(bytes);
}

// ── confirmation poll ───────────────────────────────────────────────────────────────────────────────────────────

bool ChatSession::concept_object_covers_centre() const
{
    if (concept_label_.empty()) return false;
    for (const auto& n : G_->get_nodes_by_type("object"))
    {
        const auto st = G_->get_attrib_by_name<object_subtype_att>(n);
        const std::string cls = st.has_value() and not st->empty() ? st.value() : n.name().substr(0, n.name().find('_'));
        if (cls != concept_label_) continue;
        const auto w = G_->get_attrib_by_name<width_m_att>(n);
        const auto d = G_->get_attrib_by_name<depth_m_att>(n);
        if (not (w.has_value() and d.has_value())) continue;
        const auto T = inner_->get_transformation_matrix(concept_obs_.room_name, n.name());
        if (not T.has_value()) continue;
        // The cluster centre in the object's own frame; its footprint is the w x d rectangle there.
        const Eigen::Vector3d local = T->inverse() * Eigen::Vector3d(concept_obs_.x, concept_obs_.y, T->translation().z());
        if (std::abs(local.x()) <= 0.5 * w.value() and std::abs(local.y()) <= 0.5 * d.value()) return true;
    }
    return false;
}

}   // namespace rc::chat
