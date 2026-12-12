#ifndef CAMERA_VISUALIZER_H
#define CAMERA_VISUALIZER_H

#include <QDialog>
#include <QPointer>
#include <QPushButton>
#include <QHideEvent>
#include <QLabel>
#include <QImage>
#include <QShowEvent>
#include <QTimer>
#include <QElapsedTimer>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <Eigen/Dense>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>
#include <memory>
#include <string>

#include <unordered_map>

#include "corner_detector.h"
#include "model_silhouette.h"   // rc::overlay — the model depth buffer + class part solids (pure)
#include "image_edge_types.h"   // rc::CornerDetector::CornerMatch (matched-corner overlay)
#include "../../common/room_resolve/room_resolve.h"   // rc::room::current_room_frame (the room is room_1, room_2, …)

// Forward declarations
namespace DSR {
    class DSRGraph;
    class CameraAPI;
    class InnerEigenAPI;
}
using DSRGraph = DSR::DSRGraph;

#include "camera_stream_hub.h"   // rc::CameraStreamHub — the ONE shared reader per camera (no fastdds)

namespace rc {

/**
 * @brief Camera visualization dialog that displays RGB frames from the DSR zed node
 *        and overlays room layout projections at two z-heights (0 and 2.5m)
 */
class CameraVisualizer : public QDialog
{
    Q_OBJECT

    public:
        /// `camera_node` is the DSR node name. "zed" is a pinhole camera carrying an `rgb` stream;
        /// "ricoh" is a 360 model carrying `rgb360`, which is a DIFFERENT DDS type (Image360Frame,
        /// ~5.5 MB) — so the stream key is chosen from the node's own descriptor rather than
        /// assumed, exactly as CameraIngestor does.
        ///
        /// ★ The OVERLAY needs no special case: every projection here goes through
        ///   CameraAPI::project(), which dispatches on the node's projection model. The equirect
        ///   geometry is therefore free. What is NOT free is the column SEAM — a wall segment can
        ///   run off one edge and back on the other — and that is handled where segments are drawn.
        explicit CameraVisualizer(std::shared_ptr<DSRGraph> graph, const std::vector<Eigen::Vector2f>& room_polygon,
                                  std::vector<std::string> overlay_object_types = {"object"},
                                  std::string camera_node = "zed",
                                  QWidget* parent = nullptr);

        /// RGB triple points (floor/ceiling wall-wall corners) for the overlay, from the image-edge
        /// path. Drawn only when this visualiser's camera IS the one that produced them.
        void set_triple_points(std::vector<rc::TriplePoint> pts, const std::string& from_camera);
        ~CameraVisualizer();  // detaches from the hub (a barrier against in-flight callbacks)

        // Enable the media plane for this window. Frames come from the process-wide
        // CameraStreamHub for the node (ONE subscriber shared with CameraIngestor, created lazily
        // on the hub's thread from the node's descriptor). The window attaches while SHOWN and
        // detaches when hidden, so a viewer-only stream is subscribed only while visible.
        // Call once after construction.
        void start_media_plane();

        // Hand the latest matched corners (localizer thread → GUI) for the RGB uncertainty overlay.
        // Each is projected as a translucent circle whose radius grows with det(Σ_corner). Thread-safe.
        /// `robot_pose` turns CornerMatch::detected — which is in the ROBOT frame — into room
        /// coordinates so it can be projected. The struct carries model_world but no detected_world,
        /// and the model position is where the corner is BELIEVED to be, not where the LiDAR found
        /// it: drawing that instead would show the map agreeing with itself.
        void set_corner_matches(std::vector<rc::CornerDetector::CornerMatch> matches,
                                const Eigen::Affine2f& robot_pose = Eigen::Affine2f::Identity());

        void update_frame();  // Call this periodically to refresh the visualization

    protected:
        void showEvent(QShowEvent* event) override;
        void hideEvent(QHideEvent* event) override;

    private:
        std::shared_ptr<DSRGraph> graph_;
        std::vector<Eigen::Vector2f> room_polygon_;
        std::vector<std::string> overlay_object_types_;  // DSR node types projected as boxes (config Overlay.ObjectTypes)

        // Latest matched corners for the uncertainty overlay (set from the GUI thread each frame).
        // ── All / Matched, for the corner overlays ───────────────────────────────────────────────
        // The 2-D canvas draws only corners that are matched to a model vertex and believed
        // (rc::CornerDetector::matched_for_display). Without this control the camera overlays drew
        // EVERY match, so the two views of the same state disagreed about which corners exist —
        // which reads as a broken detector rather than as two different questions being asked.
        //
        // Defaults to MATCHED so the window agrees with the canvas out of the box; press the button
        // to see everything the detector produced, which is what you want when asking "why was that
        // corner dropped?". Display-only: the estimator sees every match either way.
        bool corners_matched_only_ = true;
        QPointer<QPushButton> corner_filter_btn_;
        std::mutex corner_matches_mtx_;
        std::vector<rc::CornerDetector::CornerMatch> corner_matches_;
        QLabel* image_label_;

        // Cached camera data
        struct CameraData
        {
            int width = 0;
            int height = 0;
            Eigen::Matrix3f K = Eigen::Matrix3f::Zero();  // Intrinsic matrix
            bool valid = false;
        };
        CameraData camera_data_;
        QTimer* refresh_timer_ = nullptr;
        QElapsedTimer fps_timer_;
        int frames_since_fps_log_ = 0;
        std::unique_ptr<DSR::CameraAPI> camera_api_;
        std::unique_ptr<DSR::InnerEigenAPI> inner_eigen_api_;
        std::string camera_node_name_ = "zed";
        // THE ROOM'S FRAME NAME, RESOLVED FROM THE GRAPH — never a literal. room_concept names its first
        // room `room_1` and later ones `room_<k>`, so a hard-coded "room" would name a node that does not
        // exist and every RT lookup below would answer nullopt without saying why. "" when no room is
        // resolvable yet, which the callers already treat as "no chain this frame".
        [[nodiscard]] std::string room_frame_name() const
        { return graph_ ? rc::room::current_room_frame(*graph_) : std::string{}; }

        // ── Media-plane RGB consumer: the shared per-node CameraStreamHub ─────────
        // No subscriber and no thread of its own (2026-10-10): the hub owns the ONE reader per
        // camera (shared with CameraIngestor) and calls on_frame() on ITS thread; on_frame deep-
        // copies into media_rgb_ under media_rgb_mtx_. Attached only while the window is shown.
        std::shared_ptr<CameraStreamHub> hub_;   // GUI thread only
        int                              hub_id_ = -1;
        bool                             media_enabled_ = false;   // set by start_media_plane()
        void attach_stream();                    // showEvent / start_media_plane (GUI thread)
        void detach_stream();                    // hideEvent / destructor (GUI thread); a barrier
        void on_frame(const CameraFrameView& f); // HUB THREAD: deep-copy into media_rgb_
        std::mutex                     triple_mtx_;
        std::vector<rc::TriplePoint>   triple_points_;
        std::string                    triple_from_;
        Eigen::Affine2f                corner_pose_ = Eigen::Affine2f::Identity();
        struct MediaRgbCache
        {
            std::vector<std::uint8_t> bytes;
            int width = 0;
            int height = 0;
            std::uint32_t format = 0;
            std::uint64_t stamp = 0;
            bool valid = false;
        };
        MediaRgbCache media_rgb_;                 // written by the hub thread, read by GUI — under media_rgb_mtx_
        std::mutex media_rgb_mtx_;
        std::vector<std::uint8_t> render_bytes_;  // GUI-thread scratch: a copy of the latest frame's bytes

        struct TimingStats
        {
            std::uint64_t timer_callbacks = 0;
            std::uint64_t rendered_frames = 0;
            std::uint64_t fetch_failures = 0;
            std::uint64_t repeated_source_frames = 0;
            std::uint64_t unique_source_frames = 0;
            std::uint64_t zero_timestamps = 0;
            std::uint64_t source_regressions = 0;
            std::uint64_t callback_gap_samples = 0;
            std::uint64_t source_delta_samples = 0;
            float total_fetch_ms = 0.f;
            float total_draw_ms = 0.f;
            float total_present_ms = 0.f;
            float total_callback_ms = 0.f;
            float total_callback_gap_ms = 0.f;
            float max_callback_ms = 0.f;
            float max_callback_gap_ms = 0.f;
            double total_source_delta = 0.0;
        };
        TimingStats timing_stats_;
        QElapsedTimer timing_window_timer_;
        QElapsedTimer callback_gap_timer_;
        std::uint64_t last_source_timestamp_ = 0;
        // Thesis/figure snapshots: touching tmp/camera_snapshot makes every OPEN camera window save its next rendered
        // frame (projections drawn, no status overlay, full resolution) to tmp/snapshots/<camera>_<ms>.png.
        void maybe_save_snapshot(const QImage& image, std::uint64_t frame_timestamp);
        std::int64_t snapshot_trigger_seen_ = 0;   // mtime (ns) of the trigger file already served
        qint64       snapshot_last_check_ms_ = 0;
        bool have_last_source_timestamp_ = false;
        double estimated_source_period_ms_ = 50.0;
        bool have_estimated_source_period_ = false;

        // Methods
        bool fetch_rgb_from_dsr(QImage& rgb_image, std::uint64_t& frame_timestamp);
        bool fetch_camera_intrinsics();
        std::vector<Eigen::Vector3f> get_room_corners_3d() const;
        std::vector<Eigen::Vector2f> project_points_to_image(const std::vector<Eigen::Vector3f>& world_points,
                                                            std::uint64_t rt_timestamp) const;

        // Oriented 3D box of a DSR object/table/cylinder node, with its 8 corners already
        // transformed to the ROOM frame (same 8-corner convention as the retina's
        // GraphObjectBox: 0-3 = bottom face CCW, 4-7 = top face CCW). Drawn on top of the
        // room-layout overlay so every modelled object is projected onto the live image.
        struct ObjectBox
        {
            std::array<Eigen::Vector3f, 8> corners;  // room frame, metres
            std::string category;                    // drives the overlay colour
            std::string node_name;
            // The same box as a pose + dims, for the part-model silhouette (model_silhouette.h): room←object, the published
            // width/depth/height, the body's base in the object frame (0 base-anchored, −h/2 for a centre-anchored bottle),
            // and the class (object_subtype) whose manifest holds the parts.
            Eigen::Affine3f room_T_object = Eigen::Affine3f::Identity();
            float width = 0.f, depth = 0.f, height = 0.f, z_lo = 0.f;
            std::string concept_class;
        };
        // Read every DSR node whose type is in overlay_object_types_ (config Overlay.ObjectTypes:
        // object/table/cylinder/chair/…) and build its oriented room-frame box from
        // width/depth/height + the room←node RT transform at rt_timestamp.
        std::vector<ObjectBox> get_dsr_object_boxes(std::uint64_t rt_timestamp) const;

        // Planar quad of a DSR wall node, 4 corners in the ROOM frame (CCW). A wall is a vertical
        // rectangle: width_m along its local X, height_m along local Z, centred on its RT origin.
        struct WallQuad
        {
            std::array<Eigen::Vector3f, 4> corners;  // room frame, metres (bottom-left, bottom-right, top-right, top-left)
            std::string node_name;
        };
        std::vector<WallQuad> get_dsr_wall_quads(std::uint64_t rt_timestamp) const;

        // Forward-predict the camera←room transform (maps room points → camera frame) to the RGB
        // frame's capture time using the robot body twist on the room→robot RT edge. The localizer
        // pose trails the camera stream and DSR clamps at the leading edge (never extrapolates), so
        // a plain RT lookup returns a stale pose and the overlay lags the image during motion. This
        // dead-reckons the latest pose forward by (frame_ts − leading_edge_stamp). Returns nullopt
        // when inputs are missing → caller falls back to the plain RT lookup.
        std::optional<Eigen::Affine3d> predicted_camera_from_room(std::uint64_t frame_ts) const;
        bool overlay_predict_pose_ = true;   // toggle the dead-reckoning latency compensation

        // (rt_bracket_total_/before_oldest_/after_newest_ were here — the "TEST 2026-09-07" hand
        // classification of this query against the retained window, added because RT_API clamped
        // silently and nothing else could tell you it had. RT_API::TimeQueryInfo reports it natively
        // now, per outcome AND with the gap, so these are superseded rather than duplicated. Their
        // successor is common/rt_query_probe, wired at the query in the .cpp.)

        // ── Occlusion-aware model overlay (pinhole cameras) ───────────────────────────────────────────
        // Walls and every object's CLASS PART MODEL go into one depth buffer (model_silhouette.h); each is painted only where
        // it is the nearest model surface, and the floor/ceiling lines and grid are cut where a model surface hides them.
        // The class parts are read once per class from common/concept_manifest (nullopt cached = box fallback).
        const rc::overlay::ClassParts* class_parts_for(const std::string& concept_class);
        std::unordered_map<std::string, std::optional<rc::overlay::ClassParts>> class_parts_;
        // Per-frame cost of the model z-buffer (build + raster + compose), logged every ~10 s.
        double model_raster_ms_sum_ = 0.0, model_raster_ms_max_ = 0.0;
        int    model_raster_frames_ = 0;
        QElapsedTimer model_raster_log_timer_;
        std::vector<std::uint32_t> model_overlay_argb_;   // GUI-thread scratch: the composed overlay (buffer resolution)

        void draw_projections(QImage& image, std::uint64_t rt_timestamp);
        void draw_status_overlay(QImage& image) const;
        void reset_timing_window();
        void log_timing_summary(const char* reason);
        static double raw_timestamp_delta_to_ms(std::uint64_t raw_delta);
        void adapt_refresh_interval(std::uint64_t raw_delta);
    };

}  // namespace rc

#endif // CAMERA_VISUALIZER_H
