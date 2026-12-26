// webots_masks.cpp — the Webots test (docs/superpowers/specs/2026-12-21-webots-masks-boxer-design.md): the UNMODIFIED fitter, driven
// exactly as in multiview.cpp, on RECORDED looks: the ZED depth + a mask PNG (true or YOLOE) + 10 recorded LiDAR sweeps per look.
// usage: webots_masks MANIFEST_DIR CONFIG CARD CLASS SENSOR_FILE SCENE_DIR OUT_CSV
//   SCENE_DIR/looks.txt (tools/webots_masks/prep.py): "name bad true_x true_y true_yaw bel_x bel_y bel_yaw", node frame (forward +y)
//   SCENE_DIR/<name>/{depth.tiff, mask_true.png, mask_yoloe.png, lidar.bin}
// Writes, per mask (true, yoloe) and sensor set (camera+LiDAR, camera only): the estimate after every look, the birth, and the
// visible-points rectangle (cv::minAreaRect of every mask point so far, longer side = w).
#define MULTIVIEW_NO_MAIN
#include "multiview.cpp"
#include <opencv2/imgcodecs.hpp>

// the room the scenes were recorded in, world frame (the living room of threerooms-piso-living, measured walls)
static const std::vector<Vector2f> kLiving{{-8.45f, .12f}, {-5.3f, .06f}, {-5.3f, .83f}, {-4.35f, .83f}, {-4.35f, 2.55f}, {-4.2f, 2.55f},
    {-4.2f, .87f}, {-3.25f, .87f}, {-3.25f, .07f}, {-.2f, .02f}, {-.1f, 7.1f}, {-4.05f, 7.15f}, {-4.05f, 5.0f}, {-4.3f, 5.0f},
    {-4.3f, 9.2f}, {-5.9f, 9.2f}, {-6.0f, 7.1f}, {-8.4f, 7.1f}};

struct LookFile { std::string name; int bad = 0; Pose tru, bel; };
static std::vector<LookFile> read_looks(const fs::path& p)
{
    std::vector<LookFile> r; std::ifstream f(p); std::string l;
    while (std::getline(f, l))
    {
        if (l.empty() or l[0] == '#') continue;
        LookFile L; const auto sp = l.find(' '); L.name = l.substr(0, sp);
        std::vector<double> v; const char *b = l.data() + sp + 1, *e = l.data() + l.size();
        while (b < e) { while (b < e and *b == ' ') ++b; if (b == e) break; double x = 0; const auto q = std::from_chars(b, e, x); if (q.ec != std::errc{}) return {}; v.push_back(x); b = q.ptr; }
        if (v.size() != 7) return {};
        L.bad = int(v[0]); L.tru.xy = {float(v[1]), float(v[2])}; L.tru.yaw = float(v[3]); L.bel.xy = {float(v[4]), float(v[5])}; L.bel.yaw = float(v[6]);
        r.push_back(L);
    }
    return r;
}
static std::vector<std::vector<Vector3f>> read_sweeps(const fs::path& p)
{   // uint32 count + count x 3 float32, Helios device frame → body: (x, y, z) → (−x, y, −z) + (0, −0.155, 1.1075)
    std::ifstream f(p, std::ios::binary); std::vector<std::vector<Vector3f>> r;
    for (std::uint32_t n = 0; f.read(reinterpret_cast<char*>(&n), 4);)
    {
        std::vector<float> b(3 * std::size_t(n)); f.read(reinterpret_cast<char*>(b.data()), std::streamsize(12 * std::size_t(n)));
        auto& s = r.emplace_back(); s.reserve(n);
        for (std::size_t i = 0; i < n; ++i) s.emplace_back(-b[3 * i], b[3 * i + 1] + kHelY, -b[3 * i + 2] + kHelZ);
    }
    return r;
}
static Look recorded_look(const fs::path& d, const LookFile& lf, const std::string& mask)
{
    Look L; L.tru = lf.tru; L.bel = lf.bel;
    const cv::Mat m = cv::imread((d / ("mask_" + mask + ".png")).string(), cv::IMREAD_GRAYSCALE);
    const cv::Mat dep = cv::imread((d / "depth.tiff").string(), cv::IMREAD_UNCHANGED);
    if (m.empty() or dep.type() != CV_32F or m.size() != cv::Size(kW, kH)) throw std::runtime_error("bad look files in " + d.string());
    L.sweeps_body = read_sweeps(d / "lidar.bin");
    if (cv::countNonZero(m) == 0) return L;   // no detection: the look gives the camera nothing
    const cv::Rect bb = cv::boundingRect(m);
    std::vector<Vector3f> g; std::vector<Eigen::Vector2f> gp; int border = 0;
    for (int v = bb.y; v < bb.y + bb.height; v += 2) for (int c = bb.x; c < bb.x + bb.width; c += 2)
        if (m.at<std::uint8_t>(v, c))
        {
            L.pixels.emplace_back(float(c), float(v)); border += c <= 0 or v <= 0 or c >= kW - 1 or v >= kH - 1;
            const float z = dep.at<float>(v, c); if (not std::isfinite(z) or z <= 0) continue;
            g.emplace_back((float(c) - kW / 2) * z / kF, z, (kH / 2 - float(v)) * z / kF); gp.emplace_back(float(c), float(v));
        }
    L.trunc = L.pixels.empty() ? 0.0f : float(border) / float(L.pixels.size());
    double sz = 0;
    for (int i : producer_filter(g))
    {
        L.cam_pts.push_back(g[i]); L.pt_px.push_back(gp[i]); sz += g[i].y();
        L.pts.push_back(L.bel.to_room({g[i].x(), g[i].y() + kZedY, g[i].z() + kCamZ}));
    }
    L.range = L.pts.empty() ? 0.0f : float(sz / double(L.pts.size()));
    if (L.pts.empty()) L.pixels.clear();
    return L;
}
static Est min_rect(const std::vector<Look>& Ls, std::size_t upto)
{
    std::vector<cv::Point2f> P; for (std::size_t k = 0; k <= upto; ++k) for (const auto& p : Ls[k].pts) P.emplace_back(p.x(), p.y());
    if (P.size() < 3) return {};
    const auto r = cv::minAreaRect(P); Est e; const bool wide = r.size.width >= r.size.height;
    e.w = std::max(r.size.width, r.size.height); e.d = std::min(r.size.width, r.size.height); e.cx = r.center.x; e.cy = r.center.y;
    e.yaw = double(r.angle) * M_PI / 180.0 + (wide ? 0.0 : M_PI / 2);   // direction of the w side
    return e;
}

int main(int argc, char** argv)
{
    std::setlocale(LC_ALL, "");
    const std::vector<std::string> A(argv + 1, argv + argc);
    if (A.size() != 7) { std::print(stderr, "usage: webots_masks MANIFEST_DIR CONFIG CARD CLASS SENSOR_FILE SCENE_DIR OUT_CSV\n"); return 2; }
    const fs::path man = fs::absolute(A[0]), cfgf = fs::absolute(A[1]), card = fs::absolute(A[2]), sens = fs::absolute(A[4]), sd = fs::absolute(A[5]), oc = fs::absolute(A[6]);
    const std::string cls = A[3];
    { std::ifstream f(sens); std::string t((std::istreambuf_iterator<char>(f)), {}), err; if (not rc::replay::parse_lidar_sensor(t, out.lidar, err)) { std::print(stderr, "{}\n", err); return 2; } }
    const auto LF = read_looks(sd / "looks.txt"); if (LF.empty()) { std::print(stderr, "no looks in {}\n", (sd / "looks.txt").string()); return 2; }
    g_label = cls; g_class_id = cls == "chair" ? 56 : 57; g_room = kLiving; g_interior = {-2.0f, 3.5f};
    // the config is loaded in a private box: <class>_concept/etc/config.toml + common/concept_manifest/<class>.concept.toml (= CARD)
    const fs::path box = oc.parent_path() / (oc.stem().string() + "_box");
    fs::create_directories(box / "common"); fs::create_directories(box / (cls + "_concept") / "etc");
    fs::copy(man, box / "common" / "concept_manifest", fs::copy_options::recursive | fs::copy_options::overwrite_existing);
    fs::copy_file(card, box / "common" / "concept_manifest" / (cls + ".concept.toml"), fs::copy_options::overwrite_existing);
    fs::copy_file(cfgf, box / (cls + "_concept") / "etc" / "config.toml", fs::copy_options::overwrite_existing);
    fs::current_path(box / (cls + "_concept"));
    ConfigLoader cl; cl.load("etc/config.toml"); auto cfg = rc::load_countable_config(cl); cfg.replay_dump = false;
    const char* dd = std::getenv("WM_DUMP_DIR"); if (dd) cfg.replay_dump = true;   // truth-stationary test
    if (cfg.concept_class != cls) { std::print(stderr, "config class {} != {}\n", cfg.concept_class, cls); return 2; }
    std::ofstream f(oc); f.imbue(std::locale::classic());
    f << "mask,look,est,w,d,cx,cy,H,yaw,sw,sd,cxx,cxy,cyy,points,trunc\n";
    Vector2f centre(0, 0);   // the drive between looks circles the mean of the believed mask points: no truth used
    for (const std::string mask : {"true", "yoloe"})
    {
        std::vector<Look> Ls; for (const auto& lf : LF) Ls.push_back(recorded_look(sd / lf.name, lf, mask));
        long np = 0; centre.setZero(); for (const auto& L : Ls) for (const auto& p : L.pts) { centre += p.head<2>(); ++np; }
        if (np) centre /= float(np); else centre = Ls[0].tru.xy;
        for (std::size_t k = 0; k < Ls.size(); ++k)
            f << std::format("{},{},rect,{},{},{}\n", mask, k, csv(min_rect(Ls, k)), Ls[k].pts.size(), Ls[k].trunc);
        for (const bool li : {true, false})
        {
            const long p0 = out.n_pose, o0 = out.n_odo, s0 = out.n_sensor;
            if (dd) g_dump_as = (fs::path(dd) / std::format("{}_{}_{}.bin", sd.filename().string(), mask, li ? "live" : "cam")).string();
            const auto r = run_engine(Ls, centre, 48, cfg, li, 0);
            if (out.n_pose == p0 or out.n_odo == o0 or out.n_sensor == s0) { std::print(stderr, "the graph lookups were not replaced\n"); return 3; }
            f << std::format("{},-1,{},{},0,0\n", mask, li ? "birth" : "birth_cam", csv(r.birth));
            for (std::size_t q = 0; q < r.after_look.size(); ++q) f << std::format("{},{},{},{},{},{}\n", mask, q, li ? "engine" : "engine_cam", csv(r.after_look[q]), Ls[q].pts.size(), Ls[q].trunc);
        }
    }
    return 0;
}
