#include "posture_shadow.h"
#include "posture_rules.h"
#include "human_fitter.h"
#include "../../common/human_shadow.h"
#include <QDebug>
#include <thread>
#include <condition_variable>
#include <mutex>
#include <map>

namespace rc {
struct PostureShadow::Impl {
    struct Sample {
        QString node;
        int tracker, frame;
        qint64 stamp;
        double time;
        float threshold;
        bool room;
        human::KpArray pose;
        human::PostureRules::Confidence confidence;
        std::string current;
        std::array<float,7> scores;
        std::array<float,human::NUM_KP> positionStd;
        bool rejected;
    };
    QString path;
    std::mutex mutex;
    std::condition_variable_any wake;
    std::deque<Sample> queue;
    int dropped=0;
    std::jthread worker;

    explicit Impl(const std::string &file):path(QString::fromStdString(file)),
        worker([this](std::stop_token stop){ run(stop); }) {}

    void run(std::stop_token stop)
    {
        human::PostureRules rules;
        const QString target=qEnvironmentVariable("CORTEX_POSTURE_TARGET");
        QFile archive(qEnvironmentVariable("CORTEX_POSTURE_RECORD"));
        if (!archive.fileName().isEmpty() &&
            !archive.open(QIODevice::WriteOnly | QIODevice::NewOnly, QFile::ReadOwner|QFile::WriteOwner))
            qWarning()<<"Posture recording disabled"<<archive.errorString();
        std::map<std::pair<QString,int>,human::PostureRules::State> states;
        QJsonArray rows;
        QString error;
        auto next=std::chrono::steady_clock::time_point{};
        for (;;) {
            std::deque<Sample> batch;
            int lost;
            {
                std::unique_lock lock(mutex);
                wake.wait(lock,stop,[&]{return !queue.empty();});
                if (stop.stop_requested() && queue.empty()) return;
                batch.swap(queue);
                lost=dropped;
            }
            const auto now=std::chrono::steady_clock::now();
            if (now>=next) {
                next=now+std::chrono::seconds(1);
                QFile file(path);
                QString issue;
                if (!file.open(QIODevice::ReadOnly)) issue=file.errorString();
                else if (file.size()>65536) issue="File exceeds 64 KiB";
                else rules.load(file.readAll(),issue);
                if (issue!=error) qWarning()<<"Posture repertoire"<<path<<(issue.isEmpty()?"recovered":issue);
                error=issue;
            }
            for (const auto &v : batch) {
                auto key=std::make_pair(v.node,v.tracker);
                std::erase_if(states,[&](const auto &it){return v.time-it.second.last>.75;});
                QJsonObject row;
                if (v.room) row=rules.update(states[key],v.time,v.pose,v.confidence,v.threshold,target);
                else states.erase(key);
                if (!error.isEmpty()) row["load_error"]=error;
                row["room_coordinates"]=v.room;
                row["fit_rejected"]=v.rejected;
                row["node"]=v.node;
                row["tracker"]=v.tracker;
                row["frame"]=v.frame;
                row["stamp"]=v.stamp;
                row["dropped"]=lost;
                const auto label=QString::fromStdString(v.current);
                row["current"]=label;
                if (row.contains("label")) row["agree"]=label==row["label"].toString();
                QJsonArray baseline;
                for (auto score : v.scores) baseline.append(score);
                row["current_scores"]=baseline;
                if ((!v.room || v.rejected || !row.contains("label")) && !target.isEmpty()) {
                    row["target"]=target;
                    row["status"]="undetermined";
                    row["reason"]=!v.room?"no_room_fit":v.rejected?"held_fit":"no_rules";
                }
                if (archive.isOpen()) {
                    // Exactly the masked fitted points and confidence supplied to Recognition.
                    // Keep the steady-clock time for filtering and capture stamp for annotation.
                    QJsonObject sample=row;
                    sample["schema"]=1;
                    sample["seconds"]=v.time;
                    sample["threshold"]=v.threshold;
                    QJsonArray pose, confidence, stdMm;
                    for (int k=0;k<human::NUM_KP;++k) {
                        for (int j=0;j<3;++j) pose.append(v.pose(k,j));
                        stdMm.append(v.positionStd[k]);
                        if (v.confidence) confidence.append((*v.confidence)[k]);
                    }
                    sample["pose"]=pose;
                    sample["joint_std_mm"]=stdMm;
                    if (v.confidence) sample["confidence"]=confidence;
                    auto bytes=QJsonDocument(sample).toJson(QJsonDocument::Compact)+'\n';
                    if (archive.write(bytes)!=bytes.size() || !archive.flush()) {
                        qWarning()<<"Posture recording stopped"<<archive.errorString();
                        archive.close();
                    }
                }
                rows.append(row);
                while (rows.size()>128) rows.removeFirst();
            }
            if (!shadow::write("posture_comparisons",rows)) qWarning()<<"Cannot write posture comparison";
        }
    }
};
PostureShadow::PostureShadow(const std::string &path):impl(std::make_unique<Impl>(path)) {}
PostureShadow::~PostureShadow()=default;

void PostureShadow::step(const HumanFitter &f,unsigned long long stamp,float threshold)
{
    if (!stamp || f.frame().empty()) return;
    for (const auto &[node,inst]: f.instances()) {
        if (inst.frames_since_detection || !inst.has_result || !inst.last_fit_time) continue;
        auto it=std::ranges::find(f.frame(),inst.track_id,&SkeletonBody::id);
        if (it==f.frame().end()) continue;
        auto pose=inst.last_result.kp_pred_aligned;
        bool room=it->room_coordinates && pose.allFinite();
        for (int k=0;k<human::NUM_KP;++k)
            if (!it->kp.row(k).allFinite()) pose.row(k).setConstant(NAN);
        auto time=std::chrono::duration<double>(inst.last_fit_time->time_since_epoch()).count();
        std::lock_guard lock(impl->mutex);
        if (impl->queue.size()>=128) { impl->queue.pop_front(); ++impl->dropped; }
        impl->queue.push_back({QString::number(node),inst.track_id,it->frame_id,qint64(stamp),
                               time,threshold,room,pose,it->conf,inst.recognition.posture,inst.recognition.scores,
                               inst.last_result.pos_std_milli,inst.last_result.rejected});
        impl->wake.notify_one();
    }
}
}
