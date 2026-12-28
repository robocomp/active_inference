// depth_tap: ZED depth, camera pose, masks and object footprints as a record stream for producer.py.
//
//   depth_tap --graph-domain N --agent-id ID [--hz 5] > stream
//
// For the PRIVATE Stage 1 graph and media domains only. Refuses production domains 0 and 7.
// This file makes no DSR writes. The DSR library itself is not passive, see README.md.
#include "wire.h"
#include "../../../common/media_transport/media_transport.h"
#include "../../../common/room_resolve/room_resolve.h"

#include <dsr/api/dsr_api.h>
#include <QCoreApplication>
#include <QTimer>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstring>
#include <deque>
#include <print>
#include <sstream>
#include <unistd.h>

namespace tap = rc::geometry_tap;

namespace
{
std::int64_t epoch_ms()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

template <class T> bool parse(const char *s, T &out)
{
    const char *end = s + std::strlen(s);
    const auto [p, e] = std::from_chars(s, end, out);
    return e == std::errc{} and p == end;
}

class Tap
{
public:
    Tap(DSR::DSRGraph &graph, std::FILE *out, int hz)
        : G(graph), inner(graph.get_inner_eigen_api()), out(out), period(1000 / hz) {}

    // Everything runs on the main thread, which also owns `inner`.
    void step()
    {
        const auto now = epoch_ms();
        if (not depth and now >= retry) { retry = now + 1000; subscribe(); }
        if (now >= next_objects) { next_objects = now + 500; objects(now); }
        masks(now);
        if (depth) depth->poll([&](const rc::media::ImageFrame &f, std::int64_t) { take(f); });
        while (not queue.empty() and send(queue.front(), epoch_ms())) queue.pop_front();
    }

private:
    void subscribe()
    {
        const auto media = rc::media::descriptor_from_graph(G, "zed");
        if (not media) return;
        if (media->domain_id == 0 or media->domain_id == 7)
        {
            std::println(stderr, "depth_tap: refusing production media domain {}", media->domain_id);
            std::exit(2);
        }
        depth = rc::media::make_image_subscriber_from_graph(G, "zed", "depth");
    }

    // Own a copy. The loaned frame is valid only inside the callback.
    void take(const rc::media::ImageFrame &f)
    {
        const unsigned bytes = f.format() == rc::media::FORMAT_DEPTH_F32 ? 4 : f.format() == rc::media::FORMAT_Z16 ? 2 : 0;
        const std::size_t row = f.step() ? f.step() : std::size_t(bytes) * f.width();
        if (not bytes or not f.stamp_ms() or not f.width() or not f.height() or f.width() > 4096 or f.height() > 4096 or
            row < std::size_t(bytes) * f.width() or row * f.height() > f.size() or f.size() > f.data().size() or
            f.stamp_ms() < last + period)
            return;
        last = f.stamp_ms();
        tap::Depth d;
        d.stamp = f.stamp_ms(); d.frame_id = f.frame_id(); d.received_ms = epoch_ms();
        d.width = f.width(); d.height = f.height();
        d.metres.resize(std::size_t(d.width) * d.height);
        for (int y = 0; y < d.height; ++y)
        {
            const auto *src = f.data().data() + row * y;
            auto *dst = d.metres.data() + std::size_t(y) * d.width;
            if (bytes == 4) std::memcpy(dst, src, 4 * std::size_t(d.width));
            else for (int x = 0; x < d.width; ++x)
            {
                std::uint16_t mm; std::memcpy(&mm, src + 2 * x, 2);
                dst[x] = mm * .001f;                    // 0 is a miss, and the producer drops it
            }
        }
        queue.push_back(std::move(d));
        while (queue.size() > 8) queue.pop_front();
    }

    // Hold a frame briefly for a robot pose on both sides of its capture. True once written.
    bool send(tap::Depth &d, std::int64_t now)
    {
        const auto camera = G.get_node("zed");
        const auto robots = G.get_nodes_by_type("robot");
        d.room = rc::room::current_room_frame(G);
        if (camera and robots.size() == 1 and not d.room.empty())
        {
            DSR::RT_API::TimeQueryInfo info;
            const auto robot = inner->get_transformation_matrix(d.room, robots.front().name(), d.stamp, "RT",
                                                                DSR::RT_API::TimeQuery::Interpolated, &info);
            if (robot and info.gap_ms != 0 and now - d.received_ms < 200) return false;
            // The mount is static and carries only its bootstrap stamp, so it is asked for untimed.
            const auto mount = inner->get_transformation_matrix(robots.front().name(), "zed", 0);
            if (robot and mount)
            {
                const Eigen::Matrix4d T = (robot.value() * mount.value()).matrix();
                d.room_T_camera.emplace();
                for (int i = 0; i < 16; ++i) (*d.room_T_camera)[i] = T(i / 4, i % 4);
                d.gap_ms = info.gap_ms;
            }
            // Intrinsics describe one image size. Any other size goes out with none and is rejected.
            const auto w = G.get_attrib_by_name<cam_depth_width_att>(*camera), h = G.get_attrib_by_name<cam_depth_height_att>(*camera);
            if (w and h and *w == d.width and *h == d.height)
            {
                d.fx = G.get_attrib_by_name<cam_depth_focalx_att>(*camera).value_or(0);
                d.fy = G.get_attrib_by_name<cam_depth_focaly_att>(*camera).value_or(0);
            }
        }
        check(tap::write(out, d));
        return true;
    }

    void masks(std::int64_t now)
    {
        const auto node = G.get_node("masks_zed");
        if (not node) return;
        const auto stamp = G.get_attrib_by_name<mask_timestamp_ms_att>(*node);
        const auto labels = G.get_attrib_by_name<mask_labels_att>(*node);
        const auto offsets = G.get_attrib_by_name<mask_support_offsets_att>(*node);
        const auto points = G.get_attrib_by_name<mask_support_points_cam_att>(*node);
        if (not stamp or *stamp == last_mask or not labels or not offsets or not points) return;
        last_mask = *stamp;
        const auto &at = offsets->get();
        const auto &xyz = points->get();
        std::vector<tap::Mask> found;
        std::istringstream names(labels->get());
        std::string label;
        for (std::size_t i = 0; std::getline(names, label, '|') and i + 1 < at.size(); ++i)
        {
            if (label != "person" and label != "bed" and label != "sofa") continue;
            tap::Mask m{label, {}};
            const auto from = std::size_t(std::max(0.f, at[i])), to = std::min(std::size_t(std::max(0.f, at[i + 1])), xyz.size() / 3);
            for (std::size_t k = from; k < to; k += std::max<std::size_t>(1, (to - from) / 400))
                if (std::isfinite(xyz[3*k]) and std::isfinite(xyz[3*k+1]) and std::isfinite(xyz[3*k+2]))
                    m.points.push_back({xyz[3*k], xyz[3*k+1], xyz[3*k+2]});
            found.push_back(std::move(m));
        }
        check(tap::write_masks(out, *stamp, now, found));
    }

    void objects(std::int64_t now)
    {
        const auto id = rc::room::current_room(G);
        const auto room = rc::room::current_room_frame(G);
        std::optional<std::vector<tap::Object>> found;
        if (id and not room.empty())
        {
            found.emplace();
            for (const auto &node : G.get_nodes_by_type("object"))
            {
                const auto parent = G.get_attrib_by_name<parent_att>(node);
                if (parent and *parent != *id) continue;            // belongs to another room or rests on something
                const auto w = G.get_attrib_by_name<width_m_att>(node), d = G.get_attrib_by_name<depth_m_att>(node);
                const auto T = inner->get_transformation_matrix(room, node.name(), 0);
                if (not parent or not w or not d or not T or not (*w > 0) or not (*d > 0))
                {   // An object that cannot be placed could be anywhere, so the whole reading is unavailable.
                    found.reset();
                    break;
                }
                tap::Object o{node.name(), G.get_attrib_by_name<object_subtype_att>(node).value_or(""), {}};
                for (int k = 0; k < 4; ++k)
                {
                    const Eigen::Vector3d corner = *T * Eigen::Vector3d((k == 0 or k == 3 ? -.5 : .5) * *w, (k < 2 ? -.5 : .5) * *d, 0);
                    o.polygon[k] = {corner.x(), corner.y()};
                }
                found->push_back(std::move(o));
            }
        }
        check(tap::write_objects(out, now, room, found));
    }

    void check(bool ok) { if (not ok) QCoreApplication::exit(1); }

    DSR::DSRGraph &G;
    std::unique_ptr<DSR::InnerEigenAPI> inner;
    std::FILE *out;
    std::uint64_t period, last = 0, last_mask = 0;
    std::int64_t retry = 0, next_objects = 0;
    std::unique_ptr<rc::media::MediaSubscriber> depth;
    std::deque<tap::Depth> queue;
};
}

int main(int argc, char **argv)
{
    int domain = -1, id = -1, hz = 5;
    bool ok = argc % 2 == 1;
    for (int i = 1; ok and i < argc; i += 2)
    {
        const std::string key = argv[i];
        ok = key == "--graph-domain" ? parse(argv[i + 1], domain) : key == "--agent-id" ? parse(argv[i + 1], id)
           : key == "--hz" ? parse(argv[i + 1], hz) : false;
    }
    if (not ok or domain < 1 or domain > 127 or domain == 7 or id < 1 or hz < 1 or hz > 40)
    {
        std::println(stderr, "usage: depth_tap --graph-domain N --agent-id UNIQUE_ID [--hz 5]\n"
                             "N is the private Stage 1 graph domain. Domains 0 and 7 are refused.");
        return 2;
    }
    // CORTEX and the media library print on stdout. Keep the stream on its own descriptor.
    std::FILE *out = fdopen(dup(STDOUT_FILENO), "wb");
    if (not out or dup2(STDERR_FILENO, STDOUT_FILENO) < 0) return 1;
    std::signal(SIGPIPE, SIG_IGN);
    QCoreApplication app(argc, argv);
    std::signal(SIGINT, [](int) { QCoreApplication::quit(); });
    std::signal(SIGTERM, [](int) { QCoreApplication::quit(); });
    DSR::DSRGraph graph("geometry_tap", static_cast<std::uint32_t>(id), "", true, static_cast<std::int8_t>(domain));
    Tap reader(graph, out, hz);
    QTimer timer;
    QObject::connect(&timer, &QTimer::timeout, [&] { reader.step(); });
    timer.start(10);
    return app.exec();
}
