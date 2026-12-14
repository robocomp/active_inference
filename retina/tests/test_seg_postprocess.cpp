// test_seg_postprocess.cpp — retina's ONNX-free detection post-processing.
//
//   A. rc::merge_same_label_duplicates (detection_dedup.h). Live (tourDY dump, 1065 frames): the round dining table
//      was published TWICE in 145 of 307 table frames — label_id 3 (desk) and 2 (coffee table), identical pixels,
//      both normalised to "table". The end2end (yolo26) path runs no NMS at all, and the legacy class-wise NMS
//      compares RAW class ids, so neither can see a synonym pair. The same dump also holds end2end duplicates of
//      ONE raw class (toilet 0.856/0.825 with identical pixels, 26 same-class pairs at mask IoU > 0.95).
//   B. rc::explain_away_self_body (self_body_mask.h). Live (tourDY): the robot's own top plate was labelled "bed"
//      in nearly every frame (conf 0.26-0.65, 10-13.7k px, flat at z 0.79-0.80, within 0.3 m of the camera) and
//      the bed agent consumed it — the old tray filter only fired on label == "table".
//
// The synthetic camera is the live ZED: 1280x720, f 448, principal point at the centre, mounted at body
// (0, -0.075, +0.945) with no rotation (robot_concept/shadow.json); the plate top is 0.770 m in the body frame
// (max z of the plate in webots-shadow/protos/meshes/shadow.stl), the silhouette is rc::RobotFootprint::shadow().
//
// Build+run: retina/tests/run_seg_postprocess_test.sh   (or cmake -DRETINA_BUILD_TESTS=ON … && ctest)
#include <clocale>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "../src/detection_dedup.h"
#include "../src/self_body_mask.h"
#include "robot_footprint/robot_footprint.h"
#include "self_body/self_body.h"

static int fails = 0, checks = 0;
#define CHECK(c, ...) do { ++checks;                                                                          \
                           if (not (c)) { ++fails; std::printf("FAIL %s:%d  %s  ", __FILE__, __LINE__, #c); } \
                           else { std::printf("ok   "); }                                                     \
                           std::printf(__VA_ARGS__); std::printf("\n"); } while (0)

namespace
{
constexpr int W = 1280, H = 720;

SegDetection det(const char* label, const char* raw, int cls, float conf, const cv::Mat& mask)
{
    SegDetection d{cv::boundingRect(mask), cls, label, conf, mask.clone(), -1, {}, 0.f, raw};
    return d;
}

cv::Mat rect_mask(cv::Rect r)
{
    cv::Mat m = cv::Mat::zeros(H, W, CV_8UC1);
    m(r).setTo(255);
    return m;
}

// ── the synthetic ZED looking at its own robot ──────────────────────────────────────────────────────────────
struct Scene
{
    rc::SelfBodyModel model;
    rc::SelfBodyView  view;
    std::vector<float> depth;
    cv::Mat plate_px;   // 255 where the ray lands on the plate
};

Scene make_scene()
{
    Scene s;
    s.model.footprint = rc::RobotFootprint::shadow().polygon();
    s.model.top_z_m   = 0.770f;
    s.model.sigma_m   = 0.03f;
    s.view.width = W; s.view.height = H;
    s.view.fx = s.view.fy = 448.f;
    s.view.cx = W * 0.5f; s.view.cy = H * 0.5f;
    s.view.body_T_cam = Eigen::Translation3f(0.f, -0.075f, 0.945f) * Eigen::Affine3f::Identity();
    s.depth.assign(static_cast<std::size_t>(W) * H, 5.0f);
    s.plate_px = cv::Mat::zeros(H, W, CV_8UC1);
    const Eigen::Vector3f o(0.f, -0.075f, 0.945f);
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
        {
            const Eigen::Vector3f ray((c - s.view.cx) / s.view.fx, 1.f, (s.view.cy - r) / s.view.fy);
            if (ray.z() >= 0.f) continue;                                  // above the horizon: a wall at 5 m
            const float lp = (s.model.top_z_m - o.z()) / ray.z();           // plate plane (body frame)
            const Eigen::Vector3f q = o + lp * ray;
            float d;
            if (rc::self_body::signed_distance(s.model.footprint, q.head<2>()) < 0.f)
            { d = lp; s.plate_px.at<std::uint8_t>(r, c) = 255; }
            else
                d = (-0.0325f - o.z()) / ray.z();                          // the floor (body z of the floor)
            s.depth[static_cast<std::size_t>(r) * W + c] = std::min(d, 5.0f);
        }
    s.view.depth = s.depth;
    return s;
}
} // namespace

int main()
{
    std::setlocale(LC_ALL, "");   // agents run under es_ES; nothing here parses text, but keep the harness honest

    // ═══ A. same-label dedup ═════════════════════════════════════════════════════════════════════════════════
    {
        const cv::Mat table = rect_mask({500, 300, 200, 80});
        std::vector<SegDetection> d{det("table", "desk", 3, 0.40f, table), det("table", "coffee table", 2, 0.55f, table)};
        rc::merge_same_label_duplicates(d, 0.45f);
        CHECK(d.size() == 1, "A1 synonym pair with identical pixels (desk/coffee table -> table) is published ONCE (n=%zu)", d.size());
        if (d.size() == 1)
        {
            CHECK(d[0].confidence == 0.55f and d[0].raw_label == "coffee table", "A2 the stronger reading is kept (conf %.2f, raw '%s')",
                  d[0].confidence, d[0].raw_label.c_str());
            CHECK(d[0].second_label == "desk" and d[0].second_confidence == 0.40f and d[0].second_class_id == 3,
                  "A3 the weaker synonym is COMBINED as the mask's runner-up, not lost ('%s' %.2f)",
                  d[0].second_label.c_str(), d[0].second_confidence);
        }
    }
    {
        const cv::Mat cup = rect_mask({600, 400, 9, 8});
        std::vector<SegDetection> d{det("cup", "cup", 36, 0.38f, cup), det("cup", "cup", 36, 0.34f, cup)};
        rc::merge_same_label_duplicates(d, 0.45f);
        CHECK(d.size() == 1, "A4 an end2end same-class duplicate (identical pixels) is published once (n=%zu)", d.size());
    }
    {
        // 97% IoU: the near-identical end2end pairs in the dump (radiator 0.979, nightstand 0.98, chair 0.997 …).
        std::vector<SegDetection> d{det("chair", "chair", 5, 0.65f, rect_mask({400, 300, 100, 100})),
                                    det("chair", "chair", 5, 0.30f, rect_mask({400, 301, 100, 100}))};
        rc::merge_same_label_duplicates(d, 0.45f);
        CHECK(d.size() == 1 and d[0].confidence == 0.65f, "A5 near-identical same-label masks merge, stronger kept (n=%zu)", d.size());
    }
    {
        // Two real tables (the dump's diff-class pairs are either IoU 1.0 or ~0, never between): both stay.
        std::vector<SegDetection> d{det("table", "desk", 3, 0.5f, rect_mask({100, 300, 200, 80})),
                                    det("table", "coffee table", 2, 0.5f, rect_mask({800, 300, 200, 80}))};
        rc::merge_same_label_duplicates(d, 0.45f);
        CHECK(d.size() == 2, "A6 two separate tables stay two (n=%zu)", d.size());
    }
    {
        // Different NORMALISED labels on the same pixels are a classification dispute, not a duplicate: untouched.
        const cv::Mat m = rect_mask({500, 300, 200, 80});
        std::vector<SegDetection> d{det("table", "desk", 3, 0.5f, m), det("chair", "chair", 5, 0.4f, m)};
        rc::merge_same_label_duplicates(d, 0.45f);
        CHECK(d.size() == 2, "A7 same pixels, different labels: both stay (n=%zu)", d.size());
    }
    {
        // A part fully inside a whole with IoU below the NMS level stays (cabinet 19472 vs 4788 px, IoU 0.246 in the dump).
        std::vector<SegDetection> d{det("cabinet", "cabinet", 9, 0.31f, rect_mask({100, 100, 400, 200})),
                                    det("cabinet", "cabinet", 9, 0.29f, rect_mask({100, 100, 100, 200}))};
        rc::merge_same_label_duplicates(d, 0.45f);
        CHECK(d.size() == 2, "A8 a part at IoU 0.25 inside a whole is not merged (n=%zu)", d.size());
    }

    // ═══ B. self-body explaining-away ════════════════════════════════════════════════════════════════════════
    const Scene sc = make_scene();
    const int plate_n = cv::countNonZero(sc.plate_px);
    // The prism is the silhouette extruded to the plate top, so it claims more of the bottom rows than the real,
    // rounded plate (the config's hand-drawn tray polygon is ~45k px; a live "bed" mask covered 10-13.7k of it).
    // With depth that does not matter — a ray that misses the real plate returns the floor beyond, which is world.
    std::printf("     synthetic ZED sees %d plate pixels (config tray polygon ~45k, live 'bed' masks 10-13.7k)\n", plate_n);
    CHECK(plate_n > 13700, "B0 the synthetic plate covers at least a live tray mask");
    const float floor_conf = 0.25f;   // Yolo.conf_thresh

    {
        std::vector<SegDetection> d{det("bed", "bed", 70, 0.65f, sc.plate_px)};
        const auto st = rc::explain_away_self_body(d, sc.model, sc.view, floor_conf);
        CHECK(d.empty(), "B1 the plate labelled 'bed' (tourDY) is explained by the robot and dropped (n=%zu, dropped %d)",
              d.size(), st.dropped);
    }
    {
        std::vector<SegDetection> d{det("table", "dining table", 1, 0.65f, sc.plate_px)};
        rc::explain_away_self_body(d, sc.model, sc.view, floor_conf);
        CHECK(d.empty(), "B2 …and labelled 'table' (the old filter's only case) it is still dropped (n=%zu)", d.size());
    }
    {
        // Mask over-reach: 5% of the mask bleeds past the front edge onto the floor beyond.
        cv::Mat m = sc.plate_px.clone();
        cv::Mat grown;
        cv::dilate(m, grown, cv::getStructuringElement(cv::MORPH_RECT, {1, 5}));
        cv::Mat bleed = grown & ~sc.plate_px;
        m |= bleed;
        std::printf("     bleed %d of %d px\n", cv::countNonZero(bleed), cv::countNonZero(m));
        std::vector<SegDetection> d{det("bed", "bed", 70, 0.65f, m)};
        rc::explain_away_self_body(d, sc.model, sc.view, floor_conf);
        CHECK(d.empty(), "B3 a plate mask that bleeds onto the floor beyond is still the robot (n=%zu)", d.size());
    }
    {
        // No depth on the plate (stereo dropout): the RAY still lands on the body, so the pixels are still explained.
        Scene s2 = make_scene();
        for (int r = 0; r < H; ++r)
            for (int c = 0; c < W; ++c)
                if (s2.plate_px.at<std::uint8_t>(r, c))
                    s2.depth[static_cast<std::size_t>(r) * W + c] = std::numeric_limits<float>::quiet_NaN();
        s2.view.depth = s2.depth;
        std::vector<SegDetection> d{det("bed", "bed", 70, 0.65f, s2.plate_px)};
        rc::explain_away_self_body(d, s2.model, s2.view, floor_conf);
        CHECK(d.empty(), "B4 without depth the projected body still explains the plate (n=%zu)", d.size());
    }
    {
        // A real table further out, its bbox reaching the plate region of the image: world, untouched.
        const cv::Mat m = rect_mask({300, 380, 680, 120}) & ~sc.plate_px;
        std::vector<SegDetection> d{det("table", "dining table", 1, 0.6f, m)};
        rc::explain_away_self_body(d, sc.model, sc.view, floor_conf);
        CHECK(d.size() == 1 and d[0].confidence == 0.6f and cv::countNonZero(d[0].mask) == cv::countNonZero(m),
              "B5 a real table beyond the robot is untouched (n=%zu)", d.size());
    }
    {
        // A bottle CARRIED on the plate (the old filter's reason to spare non-table labels): its surface is
        // above the plate, inside the silhouette — world, kept.
        Scene s3 = make_scene();
        const cv::Rect br(620, 430, 40, 290);
        for (int r = br.y; r < br.y + br.height; ++r)
            for (int c = br.x; c < br.x + br.width; ++c)
                s3.depth[static_cast<std::size_t>(r) * W + c] = 0.175f;   // lands at body y = +0.10, z 0.81-0.92
        s3.view.depth = s3.depth;
        std::vector<SegDetection> d{det("bottle", "bottle", 39, 0.7f, rect_mask(br))};
        rc::explain_away_self_body(d, s3.model, s3.view, floor_conf);
        CHECK(d.size() == 1 and cv::countNonZero(d[0].mask) > 0.9 * br.area(),
              "B6 a bottle standing on the plate is world and kept (n=%zu)", d.size());
    }
    {
        // A real bed in front whose mask bleeds onto the plate: the plate pixels are carved, the bed stays.
        const cv::Mat bed = rect_mask({200, 380, 880, 230}) & ~sc.plate_px;
        cv::Mat m = bed | (sc.plate_px & rect_mask({500, 600, 280, 120}));
        const int n_plate = cv::countNonZero(m & sc.plate_px);
        std::vector<SegDetection> d{det("bed", "bed", 70, 0.6f, m)};
        const auto st = rc::explain_away_self_body(d, sc.model, sc.view, floor_conf);
        CHECK(d.size() == 1, "B7 a real bed bleeding onto the plate is kept (n=%zu)", d.size());
        if (d.size() == 1)
        {
            // Within ~σ of the silhouette's edge a plate point is honestly ambiguous (it may be the floor just
            // past the edge); every plate pixel whose point lies 2σ or more INSIDE the silhouette must be carved.
            int deep_left = 0, left = 0;
            const Eigen::Vector3f o = sc.view.body_T_cam.translation();
            for (int r = 0; r < H; ++r)
                for (int c = 0; c < W; ++c)
                    if (d[0].mask.at<std::uint8_t>(r, c) and sc.plate_px.at<std::uint8_t>(r, c))
                    {
                        ++left;
                        const float dd = sc.depth[static_cast<std::size_t>(r) * W + c];
                        const Eigen::Vector3f q = o + dd * Eigen::Vector3f((c - sc.view.cx) / sc.view.fx, 1.f,
                                                                           (sc.view.cy - r) / sc.view.fy);
                        if (rc::self_body::signed_distance(sc.model.footprint, q.head<2>()) < -2.f * sc.model.sigma_m)
                            ++deep_left;
                    }
            CHECK(deep_left == 0, "B8 …with every plate pixel 2σ inside the silhouette carved (%d deep left; %d of %d "
                  "plate px left, all within 2σ of the edge; carved %ld)", deep_left, left, n_plate, st.carved_px);
            CHECK(d[0].confidence < 0.6f and d[0].confidence > 0.5f,
                  "B9 …and its confidence scaled by the world fraction (%.3f)", d[0].confidence);
        }
    }

    std::printf("%d/%d checks passed\n", checks - fails, checks);
    return fails == 0 ? 0 : 1;
}
