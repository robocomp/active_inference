// Zero-copy data sharing is ON by default, and a matching producer/consumer pair really uses it.
//
// What this pins, in order of how it has gone wrong before:
//   1. the config DEFAULTS (PublisherConfig, SubscriberConfig, MediaDescriptor) request data sharing, so
//      a consumer that builds its config by hand (retina's fallback paths) does not silently opt out;
//   2. the descriptor carries the flag producer -> graph -> consumer (subscriber_config());
//   3. every frame type is data-sharing CAPABLE (plain AND unkeyed). Until 2026-10-10 all four IDLs had
//      `@key stream_id`, FastDDS AUTOMATIC silently fell back to serialising, and the old
//      "zero-copy possible: yes" log could not see it;
//   4. a writer and a reader built from the same descriptor exchange a frame byte-exact, and the process
//      holds a fast_datasharing segment mapping (the physical proof; nothing else shows it);
//   5. MEDIA_NO_DATASHARING still forces it off.
//
// Runs on DDS domain 93 over SHM only: never the fleet's media domain (7) or DSR domain (0), no Webots.
#include "media_transport.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <unistd.h>

namespace
{
int bad = 0;
void check(const char* what, bool ok)
{
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    bad += not ok;
}

int datasharing_mappings()
{
    std::ifstream maps("/proc/self/maps");
    int n = 0;
    for (std::string line; std::getline(maps, line);)
        if (line.find("fast_datasharing") != std::string::npos) ++n;
    return n;
}

constexpr std::uint32_t kDomain = 93;
}  // namespace

int main()
{
    const std::string tag = std::to_string(::getpid());

    std::printf("1. defaults request data sharing\n");
    check("PublisherConfig{}.data_sharing", rc::media::PublisherConfig{}.data_sharing);
    check("SubscriberConfig{}.data_sharing", rc::media::SubscriberConfig{}.data_sharing);
    check("MediaDescriptor{}.data_sharing", rc::media::MediaDescriptor{}.data_sharing);

    std::printf("2. the descriptor carries the flag\n");
    rc::media::MediaDescriptor desc;
    desc.domain_id = kDomain;
    desc.ready = true;
    desc.streams["rgb"] = "rc/test/ds_rgb_" + tag;
    const auto back = rc::media::MediaDescriptor::from_json(desc.to_json());
    check("from_json(to_json()) keeps data_sharing", back.has_value() and back->data_sharing);
    const auto pcfg = back ? back->publisher_config("rgb") : std::nullopt;
    const auto scfg = back ? back->subscriber_config("rgb") : std::nullopt;
    check("publisher_config / subscriber_config request it",
          pcfg.has_value() and scfg.has_value() and pcfg->data_sharing and scfg->data_sharing);
    if (not pcfg or not scfg) { std::printf("\nFAILURES\n"); return 1; }

    std::printf("3. every frame type is data-sharing capable (plain, unkeyed)\n");
    {
        auto cfg = *pcfg;
        rc::media::Image360Publisher p360; cfg.topic_name = "rc/test/ds_360_" + tag;
        check("Image360Publisher active", p360.init(cfg) and p360.data_sharing_active());
        rc::media::LidarPublisher plid;    cfg.topic_name = "rc/test/ds_lidar_" + tag;
        check("LidarPublisher active", plid.init(cfg) and plid.data_sharing_active());
        rc::media::ImuPublisher pimu;      cfg.topic_name = "rc/test/ds_imu_" + tag;
        check("ImuPublisher active", pimu.init(cfg) and pimu.data_sharing_active());
        rc::media::OdomPublisher podo;     cfg.topic_name = "rc/test/ds_odom_" + tag;
        check("OdomPublisher active", podo.init(cfg) and podo.data_sharing_active());
    }

    std::printf("4. a matching pair exchanges a frame over data sharing\n");
    rc::media::MediaPublisher pub;
    rc::media::MediaSubscriber sub;
    check("publisher init + data_sharing_active()", pub.init(*pcfg) and pub.data_sharing_active());
    check("subscriber init + data_sharing_active()", sub.init(*scfg) and sub.data_sharing_active());

    constexpr std::uint32_t kW = 64, kH = 48, kBytes = kW * kH * 3;
    bool got = false, intact = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (std::uint64_t fid = 1; not got and std::chrono::steady_clock::now() < deadline; ++fid)
    {
        if (auto* f = pub.loan(); f != nullptr)
        {
            f->stream_id(rc::media::STREAM_ZED_RGB);
            f->frame_id(fid);
            f->stamp_ms(fid);
            f->width(kW); f->height(kH); f->step(kW * 3);
            f->format(rc::media::FORMAT_BGR8);
            f->size(kBytes);
            std::memset(f->data().data(), static_cast<int>(fid & 0xFF), kBytes);
            if (not pub.publish(f)) pub.discard(f);
        }
        sub.wait_and_poll([&](const rc::media::ImageFrame& fr, std::int64_t)
        {
            got = true;
            const auto want = static_cast<std::uint8_t>(fr.frame_id() & 0xFF);
            intact = fr.size() == kBytes and fr.data()[0] == want and fr.data()[kBytes - 1] == want;
        }, 100);
    }
    check("a frame arrived within 10 s", got);
    check("payload intact (sentinel bytes)", intact);
    const int maps = datasharing_mappings();
    std::printf("     /proc/self/maps fast_datasharing mappings: %d\n", maps);
    check("process maps a fast_datasharing segment", maps > 0);

    std::printf("5. MEDIA_NO_DATASHARING forces it off\n");
    ::setenv("MEDIA_NO_DATASHARING", "1", 1);
    {
        auto cfg = *scfg; cfg.topic_name = "rc/test/ds_off_" + tag;
        rc::media::MediaSubscriber off;
        check("subscriber inactive under the env override", off.init(cfg) and not off.data_sharing_active());
    }
    ::unsetenv("MEDIA_NO_DATASHARING");

    std::printf("\n%s\n", bad ? "FAILURES" : "ALL OK");
    return bad != 0;
}
