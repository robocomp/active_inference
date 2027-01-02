#include "shadow_worker.h"
#include "shadow_engine.h"
#include "human_fitter.h"
#include "../../common/human_shadow.h"
#include <media_transport.h>
#include <genericworker.h>
#include <QDebug>
#include <atomic>
#include <cstring>
#include <thread>
#include <mutex>
#include <condition_variable>

namespace rc {
struct ShadowWorker::Impl {
    shadow::Engine engine;
    std::mutex depth_mutex;
    std::unique_ptr<media::MediaSubscriber> subscriber;
    std::atomic<float> depth_fx{0}, depth_fy{0};
    std::deque<std::shared_ptr<shadow::Depth>> images;
    QJsonArray recent;
    qint64 retry{}, last{};
    // Only the compute thread reads the graph. The fitter and disk I/O run
    // on private copies, with a bounded backlog when the scene is crowded.
    std::mutex mutex;
    std::condition_variable_any wake;
    std::deque<shadow::Frame> pending;
    std::jthread depth_worker;
    std::jthread worker;
    explicit Impl(const HumanFitter &f) : engine(f.config()),
        depth_worker([this](std::stop_token stop){ poll_loop(stop); }),
        worker([this](std::stop_token stop){ run(stop); }) {}

    void poll_loop(std::stop_token stop)
    {
        while (!stop.stop_requested()) {
            poll_subscriber();
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }

    void poll_subscriber()
    {
        const float fx=depth_fx.load(std::memory_order_relaxed);
        const float fy=depth_fy.load(std::memory_order_relaxed);
        if (!(fx>0 && fy>0)) return;
        std::lock_guard lock(depth_mutex);
        if (!subscriber) return;
        std::shared_ptr<shadow::Depth> next;
        subscriber->take_image([&](const media::ImageView &f){
            next.reset();
            const unsigned bytes=f.format==media::FORMAT_DEPTH_F32 ? 4 :
                                 f.format==media::FORMAT_Z16 ? 2 : 0;
            if (!bytes || !f.stamp_ms || !f.width || !f.height ||
                f.width>4096 || f.height>4096) return;
            const size_t stride=f.step ? f.step : bytes*f.width;
            if (stride<bytes*f.width || stride*f.height>f.data.size()) return;
            auto d=std::make_shared<shadow::Depth>();
            d->w=f.width; d->h=f.height; d->fx=fx; d->fy=fy; d->stamp=f.stamp_ms;
            d->z.resize(d->w*d->h);
            for (int y=0;y<d->h;++y) {
                auto src=f.data.data()+stride*y;
                auto dst=d->z.data()+y*d->w;
                if (bytes==4) std::memcpy(dst,src,4*d->w);
                else for (int x=0;x<d->w;++x) {
                    uint16_t mm;
                    std::memcpy(&mm,src+2*x,2);
                    dst[x]=mm*.001f;
                }
            }
            next=std::move(d);
        },[&](const media::ImageHeader &,std::int64_t){
            if (!next) return;
            images.push_back(std::move(next));
            while (images.size()>64) images.pop_front();
        });
    }

    void run(std::stop_token stop)
    {
        qint64 latest=0;
        while (!stop.stop_requested()) {
            try {
                std::unique_lock lock(mutex);
                wake.wait_for(lock,stop,std::chrono::milliseconds(300),[this]{return !pending.empty();});
                if (stop.stop_requested()) break;
                QJsonArray rows;
                if (pending.empty()) {
                    lock.unlock();
                    if (!latest) continue;
                    rows=engine.flush(latest+300);
                    latest=0;
                } else {
                    auto frame=std::move(pending.front());
                    pending.pop_front();
                    lock.unlock();
                    latest=frame.stamp;
                    rows=engine.push(std::move(frame),shadow::read("priors"));
                }
                if (rows.empty()) continue;
                for (auto row:rows) recent.append(row);
                while (recent.size()>128) recent.removeFirst();
                if (!shadow::write("fits",recent)) qWarning()<<"Cannot write human shadow snapshot";
            } catch (const std::exception &e) { qWarning()<<"Human shadow skipped"<<e.what(); }
        }
    }

    void poll(DSR::DSRGraph &graph,qint64 now)
    {
        if (auto camera=graph.get_node("zed")) {
            depth_fx.store(graph.get_attrib_by_name<cam_depth_focalx_att>(*camera).value_or(0),std::memory_order_relaxed);
            depth_fy.store(graph.get_attrib_by_name<cam_depth_focaly_att>(*camera).value_or(0),std::memory_order_relaxed);
        }
        bool need_sub=false;
        {
            std::lock_guard lock(depth_mutex);
            need_sub=!subscriber;
        }
        if (need_sub && now>=retry) {
            retry=now+5000;
            if (media::descriptor_from_graph(graph,"zed")) {
                auto sub=media::make_image_subscriber_from_graph(graph,"zed","depth");
                std::lock_guard lock(depth_mutex);
                subscriber=std::move(sub);
            }
        }
        poll_subscriber();
    }

    void step(const HumanFitter &f,qint64 stamp)
    {
        const auto now=QDateTime::currentMSecsSinceEpoch();
        poll(*f.graph(),now);
        if (stamp>0 && stamp!=last && !f.frame().empty()) {
            last=stamp;
            shadow::Frame frame;
            frame.id=f.frame().front().frame_id;
            frame.stamp=stamp;
            frame.room=f.frame().front().room;
            {
                std::lock_guard lock(depth_mutex);
                qint64 best_dt=101;
                for (const auto &d:images)
                    if (frame.id>=0) {
                        const qint64 dt=std::abs(d->stamp-stamp);
                        if (dt<best_dt) { best_dt=dt; frame.depth=d; }
                    }
            }
            for (const auto &b:f.frame()) {
                if (std::ranges::count(f.frame(),b.id,&SkeletonBody::id)!=1) continue;
                for (const auto &[id,inst]:f.instances()) {
                    if (inst.track_id!=b.id || !inst.has_result || inst.frames_since_detection) continue;
                    shadow::Person p;
                    p.node=QString::number(id); p.tracker=b.id;
                    p.camera=(frame.room.inverse()*b.kp.transpose()).transpose();
                    p.baseline=inst.last_result.kp_pred_aligned;
                    p.transformed=b.room_coordinates;
                    p.confidence.fill(100);
                    if (b.conf) p.confidence=*b.conf;
                    p.descriptor=b.descriptor;
                    frame.people.push_back(std::move(p));
                }
            }
            std::lock_guard lock(mutex);
            if (pending.size()>=3) pending.pop_front();
            pending.push_back(std::move(frame));
            wake.notify_one();
        }
    }
};
ShadowWorker::ShadowWorker(const HumanFitter &f) : impl(std::make_unique<Impl>(f)) {}
ShadowWorker::~ShadowWorker()=default;
void ShadowWorker::step(const HumanFitter &f,unsigned long long stamp)
{
    try { impl->step(f,stamp); }
    catch (const std::exception &e) { qWarning()<<"Human shadow skipped"<<e.what(); }
}
}
