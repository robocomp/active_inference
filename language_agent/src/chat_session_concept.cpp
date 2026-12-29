// chat_session_concept.cpp — the concept-creation loop wired into the chat session (concept_loop.h is the pure state machine; this file does
// the I/O): residuals and retina's masks from the graph, the look (frame, crop, VLM), the two questions with their drawings, the Python drivers
// as asynchronous QProcesses, the start and stop of the new agent through the fleet tools, and the readings of its trial. The robot never moves
// for it. Everything runs on the main thread (the digest timer, queued Qt signals); no raw threads.
#include <set>
#include "chat_session.h"

#include <array>
#include <chrono>
#include <filesystem>
#include <limits>
#include <numbers>
#include <print>
#include <ranges>

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QRegularExpression>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "../../common/graph_provenance/creation_stamp.h"   // rc::provenance::now_ms
#include "concept_box.h"
#include "concept_view.h"
#include "image_prep.h"
#include "remembered_goto.h"   // turn_to_face_deg
#include "residual_facts.h"
#include "room_resolve/room_resolve.h"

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

/// The 8 corners of a w x d x h box in the ZED frame, `centre` its centre in the frame zed_from is from.
std::vector<std::array<double, 3>> box_corners(const Eigen::Transform<double, 3, Eigen::Affine>& zed_from, const Eigen::Vector3d& centre, double yaw,
                                               double w, double d, double h)
{
    const Eigen::AngleAxisd R(yaw, Eigen::Vector3d::UnitZ());
    std::vector<std::array<double, 3>> out;
    for (const double sx : {-0.5, 0.5})
        for (const double sy : {-0.5, 0.5})
            for (const double sz : {-0.5, 0.5})
            {
                const Eigen::Vector3d p = zed_from * (centre + R * Eigen::Vector3d(sx * w, sy * d, sz * h));
                out.push_back({p.x(), p.y(), p.z()});
            }
    return out;
}

/// The residual box's 8 corners in the ZED frame (zed <- room at ts 0, main thread); nullopt if there is no transform.
std::optional<std::vector<std::array<double, 3>>> corners_in_zed(DSR::InnerEigenAPI& inner, const ResidualObs& o)
{
    const auto T = inner.get_transformation_matrix("zed", o.room_name);   // the cluster is a box in the ROOM frame
    if (not T.has_value()) return std::nullopt;
    return box_corners(*T, {o.x, o.y, o.z}, o.yaw, o.w, o.d, o.h);
}

cv::Point2d to_pixel(const std::array<double, 3>& p, const concept_view::PinholeCamera& c)   // ZED frame: x right, y depth, z up
{
    return {c.w / 2.0 + c.fx * p[0] / p[1], c.h / 2.0 - c.fy * p[2] / p[1]};
}

void draw_box_edges(cv::Mat& out, const std::vector<std::array<double, 3>>& box, const concept_view::PinholeCamera& cam, const cv::Scalar& colour)
{
    const double lim = 4.0 * std::max(cam.w, cam.h);
    const auto pt = [&](const std::array<double, 2>& p)
    { return cv::Point(static_cast<int>(std::clamp(p[0], -lim, lim)), static_cast<int>(std::clamp(p[1], -lim, lim))); };
    for (const auto& e : concept_view::box_edges(box, cam)) cv::line(out, pt(e[0]), pt(e[1]), colour, 2, cv::LINE_AA);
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
    draw_box_edges(out, box, cam, cv::Scalar(0, 200, 0));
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
    if (not concept_resumed_) concept_resume();
    if (not concept_loop_.busy()) concept_vote();
    using St = ConceptLoop::Stage;
    switch (concept_loop_.stage())
    {
        case St::asked:
            if (concept_overlay_pending_)
            {
                if (auto fr = cameras_.grab(Camera::front); fr.has_value())
                {
                    concept_overlay_pending_ = false;
                    concept_show_overlay(fr->bgr.clone(), true);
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
        case St::vlm:
            if (concept_phase_ == ConceptPhase::vlm_wait) concept_send_vlm();   // the chat model was busy
            break;
        case St::starting:
            if (concept_start_waits_) concept_start_agent();   // a tour, or another start / stop, was in the way
            break;
        case St::trial:
        case St::validating:
        case St::ask_stop:
        {
            const auto obj = concept_trial_object();
            concept_handle(concept_loop_.on_trial(concept_trial_facts(obj), now));
            if (concept_loop_.stage() == St::validating) concept_show_model(obj);
            break;
        }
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
            const auto whole = concept_boxes_.find(cand->id);
            const ResidualObs box = whole != concept_boxes_.end() ? whole->second : *cand;
            const std::string_view where = concept_where(box);
            const auto act = concept_loop_.on_candidate(*cand, now, where);
            if (act.kind == ConceptLoop::Action::none) break;
            concept_obs_ = *cand;
            concept_box_ = box;
            concept_where_ = where.empty() ? "in " + cand->room_name : std::string(where);
            log_.write("concept_candidate", QJsonObject{{"residual", q(cand->name)}, {"x", cand->x}, {"y", cand->y}, {"w", cand->w},
                                                        {"d", cand->d}, {"h", cand->h}, {"n", cand->n_cells}, {"where", q(concept_where_)},
                                                        {"retina", q(concept_retina_label(cand->id).value_or(""))},
                                                        {"box", QJsonArray{box.x, box.y, box.z, box.w, box.d, box.h, box.yaw}},
                                                        {"box_from_mask", whole != concept_boxes_.end()}});
            concept_phase_ = ConceptPhase::none;
            concept_run_dir_.clear();
            concept_description_.clear();
            concept_views_.clear();
            concept_starts_.clear();
            concept_handle(act);
            break;
        }
        default: break;
    }
}

bool ChatSession::concept_consume_message(const QString& text)
{
    if (not cfg_.concept_cfg.enabled) return false;
    using St = ConceptLoop::Stage;
    const auto before = concept_loop_.stage();
    const std::string msg = text.toStdString();
    ConceptLoop::Action act;
    if (before == St::asked or before == St::validating or before == St::ask_stop)
    {
        const bool is_new = user_turn_ > concept_ask_turn_;   // fleet_control's notion: only a message typed AFTER the question can answer it
        act = concept_loop_.on_owner_message(msg, is_new, wall_ms());
        log_.write("concept_owner_message", QJsonObject{{"text", text}, {"new", is_new}, {"started", act.kind != ConceptLoop::Action::none}});
        if (act.kind == ConceptLoop::Action::none and before == St::validating and not concept_open_said_)
        {
            concept_open_said_ = true;
            window_->append_system(QStringLiteral("The question about the %1 is still open: write \"keep the %1\" or \"remove the %1\".")
                                       .arg(q(concept_loop_.label())));
        }
    }
    if (act.kind == ConceptLoop::Action::none)
        if (const auto label = requested_concept(msg, concept_vocabulary()); label.has_value()) act = concept_requested(*label);
    if (act.kind == ConceptLoop::Action::none and concept_loop_.stage() == before) act = concept_named(msg);
    if (act.kind == ConceptLoop::Action::none) return false;   // the message is the person's business as usual
    push_history({{"role", "user"}, {"content", text}});       // before the loop's own words
    concept_handle(act);
    return true;
}

std::string_view ChatSession::concept_where(const ResidualObs& box) const
{
    const auto T = inner_->get_transformation_matrix("body", box.room_name);   // body <- room
    if (not T.has_value()) return {};
    const Eigen::Vector3d p = *T * Eigen::Vector3d(box.x, box.y, box.z);
    return where_of_turn(turn_to_face_deg(p.x(), p.y()));
}

// "create a concept for the mirror": with one in view the question comes at once, with its drawing; else the robot waits for something unexplained.
ConceptLoop::Action ChatSession::concept_requested(const std::string& label)
{
    auto box = concept_loop_.busy() or not concept_masks_ ? std::nullopt : seen_box(concept_mask_points(), label, residual_reader_.cell_size());
    if (not box.has_value()) return concept_loop_.on_request(label);
    box->room_name = rc::room::resolve_frame(*G_, "room");
    concept_loop_.set_vocabulary(concept_accepted_labels(), concept_vocabulary());
    const std::string_view where = concept_where(*box);
    const auto act = concept_loop_.on_request_seen(label, where, wall_ms());
    concept_obs_ = {};   // no cluster to follow: any object of the new class in this room is the one (concept_trial_object)
    concept_box_ = *box;
    concept_where_ = where.empty() ? "in " + box->room_name : std::string(where);
    concept_phase_ = ConceptPhase::none;
    concept_description_.clear(); concept_vlm_label_.clear();
    concept_views_.clear(); concept_starts_.clear();
    concept_run_dir_ = QDir(q(cfg_.concept_cfg.runs_dir)).absoluteFilePath(QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss") + "_asked");
    if (not QDir().mkpath(concept_run_dir_)) log_.write("concept_look_failed", QJsonObject{{"why", "the run folder could not be created: " + concept_run_dir_}});
    log_.write("concept_requested", QJsonObject{{"label", q(label)}, {"where", q(concept_where_)},
                                                {"box", QJsonArray{box->x, box->y, box->z, box->w, box->d, box->h, box->yaw}}});
    return act;
}

// "sofa_1 is an armchair", "that is a bathroom vanity": the developer names an object the robot holds.
ConceptLoop::Action ChatSession::concept_named(const std::string& msg)
{
    const std::string room = rc::room::resolve_frame(*G_, "room");
    std::vector<ConceptObject> held;
    std::vector<std::string> names;
    for (const auto& n : G_->get_nodes_by_type("object"))
        if (auto o = concept_object(n, room); o.has_value()) { names.push_back(o->name); held.push_back(std::move(*o)); }
    const auto accepted = concept_accepted_labels();
    const auto said = named_object(msg, names, accepted);
    if (not said.has_value()) return {};
    const std::string cls = concept_view::slug(said->label);
    const ConceptObject* o = nullptr;
    if (not said->object.empty()) o = &held[static_cast<std::size_t>(std::ranges::find(names, said->object) - names.begin())];
    else
    {   // "that": what the camera has in front of it and is not held as that class already
        std::vector<const ConceptObject*> ahead;
        for (const auto& h : held)
        {
            const auto T = inner_->get_transformation_matrix("body", h.name);
            if (not T.has_value() or rc::reported::class_of_node(h.name) == cls) continue;
            if (std::abs(turn_to_face_deg(T->translation().x(), T->translation().y())) <= front_half_fov_deg()) ahead.push_back(&h);
        }
        if (ahead.empty()) return {};                                    // nothing held in view: the message is ordinary talk
        if (ahead.size() > 1)
        {
            std::string list;
            for (const auto* a : ahead) list += (list.empty() ? "" : ", ") + a->name;
            return {ConceptLoop::Action::say, std::format("I hold several things there: {}. Which one is {}? Write for example \"{} is {}\".", list,
                                                          concept_names::with_article(said->label), ahead.front()->name, concept_names::with_article(said->label))};
        }
        o = ahead.front();
    }
    // The place travels with the claim, to the centimetre (rc::kPlaceRounding in the engine).
    const auto cm = [](double v) { return static_cast<float>(std::round(100.0 * v) / 100.0); };
    const auto& T = o->room_from_object;
    const rc::reported::Place at{room, cm(T.translation().x()), cm(T.translation().y()), cm(std::atan2(T.linear()(1, 0), T.linear()(0, 0))), cm(o->size.w), cm(o->size.d)};
    const std::string held_as = rc::reported::class_of_node(o->name);
    ConceptLoop::Named n{.object = o->name, .held_as = rc::reported::label_of_class(held_as), .give = rc::reported::encode_class({o->name, cls, at}),
                         .back = rc::reported::encode_class({o->name, held_as, at})};
    n.has_concept = cls == held_as or QFile::exists(QDir(q(cfg_.concept_cfg.repo)).absoluteFilePath(q("common/concept_manifest/" + cls + ".concept.toml")));
    n.running = cls == held_as or not fleet::find_pids("/proc", cls + "_concept").empty();
    concept_loop_.set_vocabulary(accepted, concept_vocabulary());
    const auto act = concept_loop_.on_named(n, said->label, wall_ms());
    if (concept_loop_.stage() != ConceptLoop::Stage::asked or not concept_loop_.naming()) return act;
    concept_obs_ = {};
    concept_obs_.id = o->id; concept_obs_.name = o->name; concept_obs_.room_name = room;
    concept_obs_.x = at.x; concept_obs_.y = at.y; concept_obs_.w = at.w; concept_obs_.d = at.d; concept_obs_.h = o->size.h; concept_obs_.yaw = at.yaw;
    concept_box_ = concept_obs_;
    concept_named_ = QJsonObject{{"object", q(o->name)}, {"give", q(n.give)}, {"back", q(n.back)}};
    concept_named_words_ = msg;
    concept_phase_ = ConceptPhase::none;
    concept_run_dir_.clear(); concept_description_.clear(); concept_vlm_label_.clear();
    concept_views_.clear(); concept_starts_.clear();
    log_.write("concept_named", concept_named_);
    return act;
}

// The person's word on the class of an object, to LTOM (the agents read it from there). One claim at a time: a newer one replaces it.
void ChatSession::concept_send_claim(const std::string& target)
{
    const std::string object = target.substr(0, target.find('#'));
    HumanClaim c{.kind = "observes", .value = rc::reported::encode_claim({rc::reported::Predicate::is_a, target}), .words = concept_named_words_};
    if (posted_claim_.has_value()) intention_.clear_claim();
    posted_claim_.reset();
    const auto stamp = intention_.post_claim(c);
    log_.write("concept_claim", QJsonObject{{"value", q(c.value)}, {"posted", stamp.has_value()}});
    if (stamp.has_value())
        posted_claim_ = PostedClaim{.claim = c, .readback = {}, .object_name = object, .stamp = *stamp, .posted_ms = static_cast<std::int64_t>(rc::provenance::now_ms())};
    else say_now("I could not write it to the graph; nothing was stored.");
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
        case K::say:
            say_now(act.text);
            concept_ask_turn_ = user_turn_;   // every question the loop asks is answered by a LATER message
            concept_asked_ms_ = wall_ms();
            concept_open_said_ = false;
            concept_overlay_pending_ = concept_loop_.stage() == ConceptLoop::Stage::asked and not concept_loop_.naming();   // shown WITH the question (owner 12-19)
            break;
        case K::look: concept_capture(); break;
        case K::ask_vlm: concept_send_vlm(); break;
        case K::run_create:
        {
            if (concept_loop_.naming())   // nothing was looked at: the folder starts here
            {
                concept_run_dir_ = QDir(q(cfg_.concept_cfg.runs_dir)).absoluteFilePath(QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss") + "_named");
                QDir().mkpath(concept_run_dir_);
                concept_write("handover.json", QJsonDocument(concept_named_).toJson());   // a restart during the trial finds the claims here
            }
            // The run folder takes the label's name now that it is known.
            const QDir old(concept_run_dir_);
            const QString renamed = QDir::cleanPath(old.absolutePath() + "/../" +
                                    old.dirName().section('_', 0, 1) + "_" + q(dir_safe(act.text)));
            if (QDir().rename(concept_run_dir_, renamed)) concept_run_dir_ = renamed;
            // The VLM's description goes with the label it gave: with another name it would describe another thing.
            if (concept_vlm_label_ != act.text) concept_description_.clear();
            concept_write("description.txt", concept_description_.toUtf8());
            const QDir repo(q(cfg_.concept_cfg.repo));
            QStringList args{repo.absoluteFilePath("tools/class_gen/create_concept.py"), q(act.text),
                             "--run-dir", concept_run_dir_, "--description-file",
                             QDir(concept_run_dir_).absoluteFilePath("description.txt"), "--repo", repo.absolutePath(),
                             "--ollama-url", cfg_.llm.url, "--model", cfg_.llm.model};
            if (cfg_.llm_backend == "anthropic") args << "--llm" << "claude";   // Gemma may be unloaded: the card is drafted on Claude
            say_now(std::format("Yes received. I am creating the concept of {} now. It takes a minute or two, and I will tell you how it ends.", concept_names::with_article(act.text)));   // in the robot's own voice: as a grey system line it was missed (12-29)
            concept_run_driver(ConceptDriver::create, args);
            break;
        }
        case K::run_install:
        {
            QStringList ids;
            for (const auto& a : system_.agents()) ids << QString::number(a.id);   // every [Agent] id in the graph, stale ones too
            const QDir repo(q(cfg_.concept_cfg.repo));
            concept_run_driver(ConceptDriver::install, {repo.absoluteFilePath("tools/class_gen/install_concept.py"), q(act.text),
                                       "--live-ids", ids.join(','), "--run-dir", concept_run_dir_, "--repo", repo.absolutePath()});
            break;
        }
        case K::start_agent: concept_start_agent(); break;
        case K::stop_agent: concept_stop_agent(); break;
        case K::run_accept:
        case K::run_reject:
        {
            const QDir repo(q(cfg_.concept_cfg.repo));
            concept_run_driver(ConceptDriver::conclude, {repo.absoluteFilePath("tools/class_gen/conclude_concept.py"),
                                                         act.kind == K::run_accept ? "accept" : "reject", concept_run_dir_, "--repo", repo.absolutePath()});
            break;
        }
        case K::report: concept_report(act.text); break;
        case K::send_claim:
            concept_send_claim(act.text);
            concept_handle(concept_loop_.on_claim_sent());
            break;
    }
    residual_watch_.set_busy(concept_loop_.busy());
}

// ── the names retina gives the clusters ─────────────────────────────────────────────────────────────────────────

std::vector<LabelledPoints> ChatSession::concept_mask_points() const
{
    const auto& pk = concept_masks_->packet();
    std::vector<LabelledPoints> masks;
    for (const auto& m : pk.slices)
        if (m.may_fit_geometry() and m.centroid_in_target and m.is_instance() and m.support_end <= pk.support_points.size() and m.support_begin < m.support_end)
            masks.push_back({m.label, m.confidence, std::span(pk.support_points).subspan(m.support_begin, m.support_end - m.support_begin)});
    return masks;
}

void ChatSession::concept_vote()
{
    if (not concept_masks_)
    {
        concept_masks_ = std::make_unique<rc::MaskIngestor>(G_);
        concept_masks_->set_frames("zed", "room");   // "room" = whichever room is current
    }
    if (not concept_masks_->refresh()) return;       // no new frame: the same masks do not vote twice
    const std::string room = rc::room::resolve_frame(*G_, "room");
    const auto masks = concept_mask_points();
    std::map<std::uint64_t, LabelVotes> next;        // the clusters of now; a dissolved one takes its votes with it
    std::map<std::uint64_t, ResidualObs> boxes;
    for (const auto& o : residual_watch_.candidates())
    {
        LabelVotes v;
        if (const auto it = concept_votes_.find(o.id); it != concept_votes_.end()) v = it->second;
        if (const auto it = concept_boxes_.find(o.id); it != concept_boxes_.end()) boxes.insert(*it);   // kept while the detector misses it
        if (o.room_name == room)
        {
            v.add(o, masks);
            if (const auto top = v.top(); top.has_value())
                if (auto b = object_box(o, residual_reader_.cells_of(o.id), residual_reader_.cell_size(), masks, *top); b.has_value())
                    boxes.insert_or_assign(o.id, std::move(*b));
        }
        next.emplace(o.id, std::move(v));
    }
    concept_votes_ = std::move(next);
    concept_boxes_ = std::move(boxes);
    concept_select_dirty_ = true;                    // a name may have arrived for a cluster that had none
}

std::optional<std::string> ChatSession::concept_retina_label(std::uint64_t id)
{
    const auto it = concept_votes_.find(id);
    if (it == concept_votes_.end()) return std::nullopt;
    const auto top = it->second.top();
    if (not top.has_value() or concept_loop_.rejected(*top) or not std::ranges::contains(concept_vocabulary(), *top)) return std::nullopt;
    return top;
}

// ── a restart during a trial ────────────────────────────────────────────────────────────────────────────────────

void ChatSession::concept_resume()
{
    concept_resumed_ = true;
    const std::filesystem::path runs = QDir(q(cfg_.concept_cfg.runs_dir)).absolutePath().toStdString();
    concept_loop_.set_rejected(rejected_labels(runs));
    for (const auto& r : read_trials(runs))   // the chat may start and stop what it has learned
        if (r.state != "rejected" and std::ranges::find(fleet_policy_.agents, r.agent) == fleet_policy_.agents.end()) fleet_policy_.agents.push_back(r.agent);
    const auto t = find_trial(runs);
    if (not t.has_value()) return;
    concept_obs_ = {};
    concept_run_dir_ = q(t->run_dir);
    log_.write("concept_resume", QJsonObject{{"label", q(t->label)}, {"agent", q(t->agent)}, {"run_dir", concept_run_dir_}});
    concept_handle(concept_loop_.resume_trial(*t));
}

// ── which cluster ───────────────────────────────────────────────────────────────────────────────────────────────

std::optional<ResidualObs> ChatSession::concept_pick_visible()
{
    // Owner 12-19: it asked about a cluster behind a wall. Rank the candidates by how much of each the camera SEES from
    // here (pixels whose measured depth matches the cells): a look is worth what it can see, so a fully hidden cluster is
    // worth nothing from this spot and is not asked about. No depth or no frame yet: nothing is asked (a crop of the
    // occluder is what made the VLM say "sofa" for a cluster behind the sofa).
    // Without a name from retina that a concept can be made for there is no question (a new agent would receive no masks), so no look either.
    auto all = residual_watch_.candidates();
    std::erase_if(all, [&](const auto& c) { return concept_loop_.parked(c.id) or not concept_retina_label(c.id).has_value(); });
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
    const auto T = inner_->get_transformation_matrix("zed", concept_box_.room_name);
    if (not cam.has_value() or not T.has_value())
    {
        log_.write("concept_overlay_skip", QJsonObject{{"camera", cam.has_value()}, {"zed_from_room", T.has_value()}});
        return;
    }
    const auto corners = corners_in_zed(*inner_, concept_box_);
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
    const QString what = concept_obs_.id != 0 ? QStringLiteral("unexplained") : q(concept_loop_.label());   // no cluster: the developer named it
    QString title = rect.has_value() ? QStringLiteral("%1, %2").arg(what, q(concept_where_))
                                     : QStringLiteral("%1, %2 (out of view)").arg(what, q(concept_where_));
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
    concept_run_dir_ = QDir(q(cfg_.concept_cfg.runs_dir)).absoluteFilePath(QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss") + "_unlabelled");
    if (not QDir().mkpath(concept_run_dir_))
    {
        log_.write("concept_look_failed", QJsonObject{{"why", "the run folder could not be created: " + concept_run_dir_}});
        concept_handle(concept_loop_.on_look_done(false, "no run folder"));
        return;
    }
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
    const auto corners = corners_in_zed(*inner_, concept_box_);
    if (cam.has_value() and corners.has_value()) rect = concept_view::crop_of_corners(*corners, *cam);
    if (rect.has_value())
    {
        const cv::Mat crop = frame(cv::Rect(rect->x, rect->y, rect->w, rect->h)).clone();
        if (const auto c = prepare_image(crop, cfg_.look_max_side, cfg_.look_jpeg_quality); c.has_value())
            concept_crop_jpeg_ = QByteArray(reinterpret_cast<const char*>(c->jpeg.data()), static_cast<qsizetype>(c->jpeg.size()));
    }
    concept_write("frame.jpg", concept_frame_jpeg_);
    if (not concept_crop_jpeg_.isEmpty()) concept_write("crop.jpg", concept_crop_jpeg_);
    const QJsonObject res{{"id", static_cast<qint64>(concept_obs_.id)}, {"name", q(concept_obs_.name)}, {"room", q(concept_obs_.room_name)},
                          {"x", concept_obs_.x}, {"y", concept_obs_.y}, {"w", concept_obs_.w}, {"d", concept_obs_.d},
                          {"h", concept_obs_.h}, {"crop", rect.has_value()}};
    // Diagnostic: what the crop was computed from (zed-frame corners, camera, resulting rect) so a bad crop is visible in the log.
    QJsonArray zc;
    if (corners.has_value())
        for (const auto& p : *corners) zc.append(QJsonArray{p[0], p[1], p[2]});
    QJsonObject ev = res;
    ev.insert("box", QJsonArray{concept_box_.x, concept_box_.y, concept_box_.z, concept_box_.w, concept_box_.d, concept_box_.h, concept_box_.yaw});
    ev.insert("yaw", static_cast<double>(concept_obs_.yaw));
    ev.insert("z", static_cast<double>(concept_obs_.z));
    ev.insert("zed_corners", zc);
    ev.insert("frame_wh", QJsonArray{frame.cols, frame.rows});
    if (cam.has_value()) ev.insert("cam", QJsonObject{{"fx", cam->fx}, {"fy", cam->fy}});
    if (rect.has_value()) ev.insert("rect", QJsonArray{rect->x, rect->y, rect->w, rect->h});
    concept_write("residual.json", QJsonDocument(res).toJson());
    log_.write("concept_look", ev);
    concept_handle(concept_loop_.on_look_done(rect.has_value(), "not in view"));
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
    const auto labels = concept_vocabulary();
    concept_loop_.set_vocabulary(concept_accepted_labels(), labels);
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
            concept_vlm_label_.clear();
            concept_handle(concept_loop_.on_names(std::unexpected(err.toStdString()), concept_retina_label(concept_obs_.id), wall_ms()));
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
    concept_vlm_label_.clear();
    auto ans = parse_vlm_answer(concept_view::extract_json_object(reply.toStdString()));
    if (ans.has_value())
    {
        ans->label = concept_view::normalize_label(ans->label);   // retina's own normalisation (tv -> monitor)
        concept_vlm_label_ = ans->label;
        concept_description_ = q(ans->description);
    }
    concept_write("vlm.json", QJsonDocument(QJsonObject{{"label", ans.has_value() ? q(ans->label) : QString{}},
                                                         {"description", concept_description_}, {"raw", reply},
                                                         {"retina", q(concept_retina_label(concept_obs_.id).value_or(""))},
                                                         {"error", ans.has_value() ? QString{} : q(ans.error())}}).toJson());
    concept_handle(concept_loop_.on_names(ans, concept_retina_label(concept_obs_.id), wall_ms()));
}

// ── the three drivers ─────────────────────────────────────────────────────────────────────────────────────────────

static constexpr std::array<const char*, 3> kDriverNames{"create", "install", "conclude"};   // by ConceptDriver

void ChatSession::concept_run_driver(ConceptDriver which, const QStringList& args)
{
    concept_driver_ = which;   // before any early return: concept_driver_finished reads it
    if (concept_proc_.state() != QProcess::NotRunning)
    {
        concept_driver_finished(R"({"status":"failed","stage":"driver","reason":"a previous driver is still running"})");
        return;
    }
    concept_proc_timed_out_ = false;
    concept_proc_out_.clear();
    concept_write("create.log", QStringLiteral("\n=== %1 %2 ===\n").arg(kDriverNames[static_cast<std::size_t>(which)], args.join(' ')).toUtf8());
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
    log_.write("concept_driver", QJsonObject{{"driver", kDriverNames[static_cast<std::size_t>(concept_driver_)]}, {"line", q(line)}});
    ConceptLoop::Action act;
    switch (concept_driver_)
    {
        case ConceptDriver::create: act = concept_loop_.on_create(line); break;
        case ConceptDriver::install:
            concept_write("install.json", QByteArray::fromStdString(line) + "\n");
            act = concept_loop_.on_install(line);
            break;
        case ConceptDriver::conclude: act = concept_loop_.on_concluded(line); break;
    }
    concept_handle(act);
}

bool ChatSession::concept_fleet_free() const
{
    return not fleet_op_.has_value() and not fleet::tour_running(fleet_lock_path(), "/proc");
}

void ChatSession::concept_start_agent()
{
    const std::string agent = concept_loop_.agent();
    if (std::ranges::find(fleet_policy_.agents, agent) == fleet_policy_.agents.end()) fleet_policy_.agents.push_back(agent);
    if (not fleet::find_pids("/proc", agent).empty())   // after a restart of the chat alone: it never stopped
    {
        concept_start_waits_ = false;
        concept_handle(concept_loop_.on_agent_started(true));
        return;
    }
    if (not concept_fleet_free())
    {
        if (not concept_start_waits_) window_->append_system(QStringLiteral("agents — %1 starts when the tour, or the start / stop in progress, is over").arg(q(agent)));
        concept_start_waits_ = true;
        return;
    }
    concept_start_waits_ = false;
    concept_fleet_done(concept_fleet("start"));
}

void ChatSession::concept_stop_agent()
{
    if (fleet::find_pids("/proc", concept_loop_.agent()).empty()) { concept_fleet_done(true); return; }   // nothing left to stop
    concept_fleet_done(concept_fleet("stop"));
}

/// The fleet tool on the trial's agent. nullopt: it runs, and the fleet timer brings the outcome (concept_fleet_done).
std::optional<bool> ChatSession::concept_fleet(const char* action)
{
    const std::string agent = concept_loop_.agent();
    const QString res = do_agent_control(QJsonObject{{"action", action}, {"agent", q(agent)}});
    const bool ok = res.startsWith("OK");
    if (not ok) window_->append_system(QStringLiteral("agents — ") + res);   // refused / no executable
    if (ok and fleet_op_.has_value() and fleet_op_->agent() == agent) return std::nullopt;
    return ok;
}

void ChatSession::concept_fleet_done(std::optional<bool> ok)
{
    if (not ok.has_value()) return;
    using St = ConceptLoop::Stage;
    if (concept_loop_.stage() == St::starting) concept_handle(concept_loop_.on_agent_started(*ok));
    else if (concept_loop_.stage() == St::concluding) concept_handle(concept_loop_.on_agent_stopped(*ok));
}

void ChatSession::concept_report(const std::string& text)
{
    say_now(text);
    concept_write("verdict.json", QJsonDocument(QJsonObject{{"text", q(text)}, {"label", q(concept_loop_.label())}, {"agent", q(concept_loop_.agent())},
                                                             {"residual", q(concept_obs_.name)}}).toJson());
}

void ChatSession::concept_write(const char* file, const QByteArray& bytes) const
{
    if (concept_run_dir_.isEmpty()) return;
    QFile f(QDir(concept_run_dir_).absoluteFilePath(file));
    if (f.open(QIODevice::WriteOnly | QIODevice::Append)) f.write(bytes);
}

// ── the trial ───────────────────────────────────────────────────────────────────────────────────────────────────

std::optional<ChatSession::ConceptObject> ChatSession::concept_object(const DSR::Node& n, const std::string& room) const
{
    const auto w = G_->get_attrib_by_name<width_m_att>(n);
    const auto d = G_->get_attrib_by_name<depth_m_att>(n);
    const auto h = G_->get_attrib_by_name<height_m_att>(n);
    if (not (w.has_value() and d.has_value() and h.has_value())) return std::nullopt;
    const auto T = inner_->get_transformation_matrix(room, n.name());
    if (not T.has_value()) return std::nullopt;
    return ConceptObject{.id = n.id(), .name = n.name(), .room = room, .room_from_object = *T, .size = {*w, *d, *h}};
}

/// The object of the new class that holds the place of the cluster (after a restart the cluster is not known: any object of the class).
std::optional<ChatSession::ConceptObject> ChatSession::concept_trial_object() const
{
    const std::string room = concept_obs_.id != 0 ? concept_obs_.room_name : rc::room::resolve_frame(*G_, "room");
    for (const auto& n : G_->get_nodes_by_type("object"))
    {
        const auto st = G_->get_attrib_by_name<object_subtype_att>(n);
        if ((st.has_value() and not st->empty() ? st.value() : n.name().substr(0, n.name().find_last_of('_'))) != concept_view::slug(concept_loop_.label())) continue;
        auto o = concept_object(n, room);
        if (o.has_value() and (concept_obs_.id == 0 or o->covers(concept_obs_.x, concept_obs_.y))) return o;
    }
    return std::nullopt;
}

TrialFacts ChatSession::concept_trial_facts(const std::optional<ConceptObject>& o)
{
    TrialFacts f;
    f.agent_alive = not fleet::find_pids("/proc", concept_loop_.agent()).empty();
    f.moving = mission_progress_.status == "in_progress" or seen_state_ == "in_progress"
               or std::ranges::any_of(G_->get_nodes_by_type("affordance"), [&](const auto& a)
                  { return G_->get_attrib_by_name<active_att>(a).value_or(false) and G_->get_attrib_by_name<epistemic_pending_att>(a).value_or(false); });
    f.covers = o.has_value();
    if (o.has_value())
    {
        const auto& now = residual_reader_.components();
        f.dissolved = concept_loop_.naming() ? true   // an object was there, nothing unexplained
                      : concept_obs_.id != 0 ? residual_grid::gone(now, concept_obs_.x, concept_obs_.y)
                                           : std::ranges::none_of(now, [&](const auto& c) { return o->covers(c.centre.x(), c.centre.y()); });
        f.size = o->size;
        concept_starts_.insert(o->id);
        // A view counts only when the camera sees the object: the depth at its projected centre lies on it.
        const auto T = inner_->get_transformation_matrix("zed", o->name);
        const auto depth = cameras_.grab_depth();
        const auto cam = depth.has_value() and not depth->empty() ? zed_camera(*G_, depth->cols, depth->rows) : std::nullopt;
        if (T.has_value() and cam.has_value())
        {
            const auto corners = box_corners(*T, {0.0, 0.0, 0.5 * o->size.h}, 0.0, o->size.w, o->size.d, o->size.h);
            const auto [near, far] = std::ranges::minmax(corners | std::views::transform([](const auto& c) { return c[1]; }));
            const Eigen::Vector3d c = *T * Eigen::Vector3d(0.0, 0.0, 0.5 * o->size.h);
            const cv::Point2d u = c.y() > concept_view::kNearPlane ? to_pixel({c.x(), c.y(), c.z()}, *cam) : cv::Point2d(-1, -1);
            if (u.x >= 0 and u.y >= 0 and u.x < cam->w and u.y < cam->h and
                concept_view::classify_view(static_cast<double>(depth->at<float>(static_cast<int>(u.y), static_cast<int>(u.x))), near, far) == concept_view::CellView::seen)
            {
                const Eigen::Vector3d eye = (o->room_from_object * T->inverse()).translation(), at = o->room_from_object.translation();
                concept_views_.look({static_cast<float>(eye.x()), static_cast<float>(eye.y())}, {static_cast<float>(at.x()), static_cast<float>(at.y())}, o->size);
            }
        }
    }
    f.views = concept_views_.count();
    f.size_sd = concept_views_.size_sd();
    f.times_started = static_cast<int>(concept_starts_.size());
    return f;
}

/// The second question's drawing: the model's box on the live frame, until it is answered or something else is put on the canvas.
void ChatSession::concept_show_model(const std::optional<ConceptObject>& o)
{
    if (not o.has_value()) return;
    const QString title = QStringLiteral("what I learned: %1").arg(q(concept_loop_.label()));
    const bool first = concept_model_asked_ms_ != concept_asked_ms_;
    if (not first and window_->canvas()->title() != title) return;
    const auto fr = cameras_.grab(Camera::front);
    const auto T = inner_->get_transformation_matrix("zed", o->name);
    if (not fr.has_value() or not T.has_value()) return;
    const auto cam = zed_camera(*G_, fr->bgr.cols, fr->bgr.rows);
    if (not cam.has_value()) return;
    const auto corners = box_corners(*T, {0.0, 0.0, 0.5 * o->size.h}, 0.0, o->size.w, o->size.d, o->size.h);
    const auto vis = concept_view::clip_at_near(corners);
    if (vis.size() < 3) return;                         // behind the camera: the last picture stays
    cv::Mat out = fr->bgr.clone(), tinted = fr->bgr.clone();
    const double lim = 4.0 * std::max(cam->w, cam->h);
    std::vector<cv::Point> pts, hull;
    for (const auto& p : vis)
    {
        const cv::Point2d u = to_pixel(p, *cam);
        pts.emplace_back(static_cast<int>(std::clamp(u.x, -lim, lim)), static_cast<int>(std::clamp(u.y, -lim, lim)));
    }
    cv::convexHull(pts, hull);
    cv::fillConvexPoly(tinted, hull, cv::Scalar(255, 160, 0));
    cv::addWeighted(out, 0.7, tinted, 0.3, 0.0, out);
    draw_box_edges(out, corners, *cam, cv::Scalar(255, 160, 0));
    cv::putText(out, std::format("{}  {:.2f} x {:.2f} x {:.2f} m", concept_loop_.label(), std::max(o->size.w, o->size.d), std::min(o->size.w, o->size.d), o->size.h),
                {12, 28}, cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
    if (first)
    {
        concept_model_asked_ms_ = concept_asked_ms_;
        canvas_stop();
        canvas_job_ = CanvasJob{};
        window_->show_canvas();
        if (std::vector<uchar> buf; cv::imencode(".jpg", out, buf))
        {
            QFile f(QDir(concept_run_dir_).absoluteFilePath("validation.jpg"));   // the last one asked about
            if (f.open(QIODevice::WriteOnly | QIODevice::Truncate)) f.write(reinterpret_cast<const char*>(buf.data()), static_cast<qint64>(buf.size()));
        }
    }
    window_->canvas()->show_drawing(title, bgr_to_qimage(out), false, QString(), false);
}

}   // namespace rc::chat
