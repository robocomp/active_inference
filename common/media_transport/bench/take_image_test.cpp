// take_image(): the consumer reads straight from the shared-memory loan, so a frame costs ONE copy. What may not change with respect
// to poll(): a frame the producer overwrites during the read is never delivered, only the newest frame is delivered, and the sizes
// the consumer sees can never lead outside the buffer. DDS domain 93, SHM only, no Webots (run it in a container without network).
#include "media_transport.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>
static int bad = 0;
static void check(const char* what, bool ok) { std::printf("  %-70s %s\n", what, ok ? "ok" : "FAIL"); bad += not ok; }

constexpr std::uint32_t kW = 1280, kH = 720, kBytes = kW * kH * 3;
template <class Pub, class Sub> void run(const char* title, const std::string& topic)
{
    std::printf("%s\n", title);
    constexpr int kDepth = 4;
    rc::media::PublisherConfig pc;  pc.domain_id = 93; pc.topic_name = topic; pc.history_depth = kDepth;
    rc::media::SubscriberConfig sc; sc.domain_id = 93; sc.topic_name = topic; sc.history_depth = kDepth;
    Pub pub; Sub sub;
    check("both ends use the shared memory", pub.init(pc) and sub.init(sc) and pub.data_sharing_active() and sub.data_sharing_active());
    const auto publish = [&](std::uint64_t id, std::uint32_t size = kBytes)
    {
        auto* f = pub.loan();
        if (f == nullptr) return false;
        f->stream_id(0); f->frame_id(id); f->stamp_ms(1000 + id); f->width(kW); f->height(kH); f->step(kW * 3); f->format(0); f->size(size);
        std::memset(f->data().data(), static_cast<int>(id & 0xFF), kBytes);
        if (pub.publish(f)) return true;
        pub.discard(f); return false;
    };
    std::vector<std::uint8_t> got; std::uint64_t id = 0, stamp = 0; int reads = 0, commits = 0; std::int64_t recv = 0;
    const auto read = [&](const rc::media::ImageView& v) { ++reads; got.assign(v.data.begin(), v.data.end()); };
    const auto commit = [&](const rc::media::ImageHeader& h, std::int64_t r) { ++commits; id = h.frame_id; stamp = h.stamp_ms; recv = r; };
    for (int i = 0; i < 200 and commits == 0; ++i) { publish(1); sub.wait_and_take_image(read, commit, 50); }   // discovery
    check("first frame delivered", commits > 0 and id == 1 and stamp == 1001 and recv > 0);
    while (sub.take_image(read, commit) > 0) {}

    reads = commits = 0;
    publish(2); publish(3);
    int n = 0;
    for (int i = 0; i < 20 and id != 3; ++i) n += sub.wait_and_take_image(read, commit, 50);
    check("newest frame delivered, whole", id == 3 and got.size() == kBytes and got.front() == 3 and got.back() == 3);
    check("both frames counted", n == 2);
    check("source time known", sub.last_source_ns() > 0);

    // the producer goes round its whole ring while the consumer is reading
    reads = commits = 0;
    publish(4);
    const auto slow = [&](const rc::media::ImageView& v) { read(v); if (reads == 1) for (int k = 0; k < 3 * kDepth; ++k) publish(50 + k); };
    for (int i = 0; i < 20 and reads == 0; ++i) { sub.wait_and_take_image(slow, [&](const rc::media::ImageHeader& h, std::int64_t r) { check("the overwritten frame is not delivered", h.frame_id != 4 and h.frame_id >= 50); commit(h, r); }, 50); }
    check("the frame was being read when it was overwritten", reads >= 1);
    while (sub.take_image(read, commit) > 0) {}
    publish(70);
    for (int i = 0; i < 20 and id != 70; ++i) sub.wait_and_take_image(read, commit, 50);
    check("the next frame arrives normally", id == 70 and got.front() == 70 and got.back() == 70);

    publish(71, 0xFFFFFFFFu);   // a size no buffer has
    for (int i = 0; i < 20 and id != 71; ++i) sub.wait_and_take_image(read, commit, 50);
    check("the data never reach past the buffer", id == 71 and got.size() >= kBytes and got.size() < 6'000'000);

    bool thrown = false;        // a loan that is not returned would stop the reader after a few frames
    for (int k = 0; k < 20; ++k)
    {
        publish(80 + k);
        try { for (int i = 0; i < 20; ++i) if (sub.wait_and_take_image([](const auto&) { throw 1; }, commit, 50) > 0) break; } catch (int) { thrown = true; }
    }
    publish(120);
    for (int i = 0; i < 20 and id != 120; ++i) sub.wait_and_take_image(read, commit, 50);
    check("a reader that throws gives the frame back", thrown and id == 120);

    publish(121);               // poll() still works on the same subscriber
    std::uint64_t old = 0;
    for (int i = 0; i < 20 and old != 121; ++i) sub.wait_and_poll([&](const auto& f, std::int64_t) { old = f.frame_id(); }, 50);
    check("poll() is unchanged", old == 121);
}

int main()
{
    const std::string tag = std::to_string(::getpid());
    run<rc::media::MediaPublisher, rc::media::MediaSubscriber>("ImageFrame", "rc/test/take_" + tag);
    run<rc::media::Image360Publisher, rc::media::Image360Subscriber>("Image360Frame", "rc/test/take360_" + tag);
    std::printf("%s\n", bad ? "FAILURES" : "ALL OK");
    return bad != 0;
}
