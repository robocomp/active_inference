// RgbIngestor / DepthIngestor on a real media plane and a real graph: colours, missing depth = NaN, and a frame that a consumer
// still holds does not change when the next one arrives. Opens a DSR graph: run it ONLY in a container without network
// (docker --network none --ipc private), never beside a live fleet.
#include "../depth_ingestor.h"
#include "../rgb_ingestor.h"
#include "../../media_transport/media_transport.h"
#include <QCoreApplication>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
static int bad = 0;
#define CHECK(c) do { if (not (c)) { ++bad; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)
int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    const auto cfg = std::filesystem::temp_directory_path() / "ingestors_test.json";
    std::ofstream(cfg) << R"({"DSRModel":{"symbols":{"100":{"attribute":{},"id":"100","links":[],"name":"root","type":"root"}}}})";
    auto G = std::make_shared<DSR::DSRGraph>("ingestors_test", 78, cfg.string());
    rc::media::MediaDescriptor desc;
    desc.domain_id = 93; desc.ready = true;
    desc.streams["rgb"] = "rc/test/ing_rgb"; desc.streams["depth"] = "rc/test/ing_depth";
    auto zed = DSR::Node::create<rgbd_node_type>("zed");
    G->add_or_modify_attrib_local<media_descriptor_att>(zed, desc.to_json());
    CHECK(G->insert_node(zed).has_value());
    rc::media::MediaPublisher prgb, pdep;
    CHECK(prgb.init(*desc.publisher_config("rgb")) and pdep.init(*desc.publisher_config("depth")));
    const auto send = [](rc::media::MediaPublisher& p, std::uint64_t stamp, std::uint32_t fmt, std::uint32_t size, auto&& fill)
    {
        auto* f = p.loan();
        if (f == nullptr) { CHECK(false); return; }
        f->stream_id(0); f->frame_id(stamp); f->stamp_ms(stamp); f->width(64); f->height(48); f->step(0); f->format(fmt); f->size(size);
        fill(f->data().data());
        CHECK(p.publish(f));
    };
    const auto colour = [&](std::uint64_t stamp, std::uint32_t fmt, std::uint8_t a, std::uint8_t b, std::uint8_t c)
    { send(prgb, stamp, fmt, 64 * 48 * 3, [&](std::uint8_t* d) { for (int i = 0; i < 64 * 48; ++i) { d[3 * i] = a; d[3 * i + 1] = b; d[3 * i + 2] = c; } }); };
    bool on = true;
    rc::RgbIngestor rgb(G, &on); rc::DepthIngestor dep(G, &on);
    const auto until = [](auto& ing, std::uint64_t stamp, auto&& resend)
    {
        for (int i = 0; i < 300 and ing.stamp_ms() != stamp; ++i) { if (i % 20 == 0) resend(); ing.pump(); std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
        return ing.stamp_ms() == stamp;
    };
    CHECK(until(rgb, 1, [&] { colour(1, rc::media::FORMAT_BGR8, 10, 20, 30); }));
    CHECK(rgb.fresh() and rgb.frame().size() == cv::Size(64, 48) and rgb.frame().type() == CV_8UC3);
    const cv::Mat held = rgb.frame();
    CHECK(held.at<cv::Vec3b>(47, 63) == cv::Vec3b(10, 20, 30));
    CHECK(until(rgb, 2, [&] { colour(2, rc::media::FORMAT_RGB8, 1, 2, 3); }));
    CHECK(rgb.frame().at<cv::Vec3b>(47, 63) == cv::Vec3b(3, 2, 1));
    const cv::Mat held2 = rgb.frame();
    CHECK(until(rgb, 3, [&] { colour(3, rc::media::FORMAT_RGB8, 7, 8, 9); }));
    CHECK(held.at<cv::Vec3b>(47, 63) == cv::Vec3b(10, 20, 30));       // frames still held by somebody
    CHECK(held2.at<cv::Vec3b>(47, 63) == cv::Vec3b(3, 2, 1));
    CHECK(until(rgb, 4, [&] { send(prgb, 4, rc::media::FORMAT_GRAY8, 64 * 48, [](auto* d) { std::memset(d, 77, 64 * 48); }); }));
    CHECK(rgb.frame().at<cv::Vec3b>(0, 0) == cv::Vec3b(77, 77, 77));
    rgb.pump();
    send(prgb, 5, rc::media::FORMAT_BGR8, 100, [](auto*) {});          // smaller than it says
    for (int i = 0; i < 20; ++i) { CHECK(not rgb.pump()); std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
    CHECK(rgb.stamp_ms() == 4 and not rgb.fresh());

    CHECK(until(dep, 1, [&] { send(pdep, 1, rc::media::FORMAT_Z16, 64 * 48 * 2, [](auto* d) { std::vector<std::uint16_t> z(64 * 48, 2500); z[5] = 0; std::memcpy(d, z.data(), z.size() * 2); }); }));
    CHECK(dep.width() == 64 and dep.height() == 48 and std::abs(dep.frame().at<float>(0, 4) - 2.5f) < 1e-4f and std::isnan(dep.frame().at<float>(0, 5)));
    const cv::Mat hz = dep.frame();
    CHECK(until(dep, 2, [&] { send(pdep, 2, rc::media::FORMAT_DEPTH_F32, 64 * 48 * 4, [](auto* d) { std::vector<float> z(64 * 48, 1.25f); z[6] = INFINITY; std::memcpy(d, z.data(), z.size() * 4); }); }));
    CHECK(dep.frame().at<float>(0, 4) == 1.25f and std::isnan(dep.frame().at<float>(0, 6)));
    CHECK(std::abs(hz.at<float>(0, 4) - 2.5f) < 1e-4f);
    std::printf("%s\n", bad ? "FAILURES" : "ALL OK");
    std::fflush(stdout);
    std::_Exit(bad != 0);
}
