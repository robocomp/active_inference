// recorder — for each directory named on stdin, writes the next ZED colour (rgb.png), ZED depth (depth.tiff, float metres) and
// N_SWEEP helios sweeps (lidar.bin: per sweep uint32 count, then count x 3 float32, device frame) captured AFTER the request.
// A pure reader of the media plane (domain 7). Prints "ok <dir> <rgb_ms> <depth_ms>" or "fail <dir> <what>".
#include "../../../common/media_transport/media_transport.h"
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
constexpr int N_SWEEP = 10;
int main()
{
    const auto cfg = [](const char* t) { rc::media::SubscriberConfig c; c.domain_id = 7; c.topic_name = t; c.history_depth = 2; c.shared_memory_only = true; c.data_sharing = true; return c; };
    rc::media::MediaSubscriber rgb, dep; rc::media::LidarSubscriber lid;
    if (not rgb.init(cfg("rc/zed/rgb")) or not dep.init(cfg("rc/zed/depth")) or not lid.init(cfg("rc/lidar3d/points"))) { std::puts("fail - init"); return 1; }
    const auto wall_ms = [] { return std::uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count()); };
    std::string dir;
    while (std::getline(std::cin, dir))
    {
        const bool bg = dir.starts_with("BG "); if (bg) dir = dir.substr(3);   // BG: depth only, written as depth_bg.tiff
        std::filesystem::create_directories(dir);
        const std::uint64_t t0 = wall_ms(); std::uint64_t tr = 0, td = 0; std::vector<std::vector<float>> sw;
        cv::Mat R, D;
        while (wall_ms() < t0 + 15000 and (not td or (not bg and (not tr or int(sw.size()) < N_SWEEP))))
        {
            rgb.poll([&](const rc::media::ImageFrame& f, std::int64_t)
            {
                if (tr or f.stamp_ms() <= t0) return;
                const cv::Mat m(int(f.height()), int(f.width()), CV_8UC3, const_cast<unsigned char*>(f.data().data()));
                if (f.format() == rc::media::FORMAT_RGB8) cv::cvtColor(m, R, cv::COLOR_RGB2BGR); else R = m.clone();
                tr = f.stamp_ms();
            });
            dep.poll([&](const rc::media::ImageFrame& f, std::int64_t)
            {
                if (td or f.stamp_ms() <= t0) return;
                auto* p = const_cast<unsigned char*>(f.data().data()); const int h = int(f.height()), w = int(f.width());
                if (f.format() == rc::media::FORMAT_Z16) cv::Mat(h, w, CV_16UC1, p).convertTo(D, CV_32F, 1e-3); else D = cv::Mat(h, w, CV_32FC1, p).clone();
                D.setTo(0.0f, ~((D > 0.0f) & (D == D) & (D < 1e6f))); td = f.stamp_ms();
            });
            lid.poll([&](const rc::media::LidarFrame& f, std::int64_t)
            {
                if (int(sw.size()) >= N_SWEEP or f.stamp_ms() <= t0) return;
                sw.emplace_back(f.points().data(), f.points().data() + 3 * std::size_t(f.count()));
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
        }
        if (bg) { const bool k = td and cv::imwrite(dir + "/depth_bg.tiff", D); std::printf("%s %s\n", k ? "ok" : "fail", dir.c_str()); std::fflush(stdout); continue; }
        if (not tr or not td or int(sw.size()) < N_SWEEP) { std::printf("fail %s rgb=%d depth=%d sweeps=%zu\n", dir.c_str(), tr > 0, td > 0, sw.size()); std::fflush(stdout); continue; }
        std::ofstream f(dir + "/lidar.bin", std::ios::binary);
        for (const auto& s : sw) { const auto n = std::uint32_t(s.size() / 3); f.write(reinterpret_cast<const char*>(&n), 4); f.write(reinterpret_cast<const char*>(s.data()), std::streamsize(4 * s.size())); }
        const bool ok = cv::imwrite(dir + "/rgb.png", R) and cv::imwrite(dir + "/depth.tiff", D) and f.good();
        std::printf("%s %s %llu %llu\n", ok ? "ok" : "fail", dir.c_str(), (unsigned long long)tr, (unsigned long long)td); std::fflush(stdout);
    }
}
