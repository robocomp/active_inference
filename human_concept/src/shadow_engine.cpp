#include "shadow_geometry.h"
#include "orientation_weights.h"
#include <algorithm>
#include <cmath>
#include <set>

namespace rc::shadow {
namespace {
constexpr int swapIndex(int k) { return k<2 || k>=14 ? k : ((k-2)%6<3 ? k+3 : k-3); }
QString key(const Person &p) { return p.node+"/"+QString::number(p.tracker); }
using Costs=Eigen::Vector2f;
using Matrix=Eigen::Matrix2f;

template<size_t N, class Values>
float predict(const double (&weights)[N],const Values &v)
{
    if (v.size()+1!=N) return NAN;
    double sum=weights[0];
    for (size_t k=1;k<N;++k) sum+=weights[k]*v[k-1];
    return std::clamp(sum,-1.,1.);
}

float floorHeight(const Frame &f)
{
    if (!f.depth || std::abs(f.room.linear()(2,2)-1)>.015f) return NAN;
    const auto &d=*f.depth;
    std::vector<float> heights;
    for (int y=d.h*89/100;y<d.h;y+=2) for (int x=0;x<d.w;x+=4) {
        float z=d.at(x,y);
        if (std::isfinite(z)) heights.push_back((f.room*(z*d.ray(x,y))).z());
    }
    if (heights.size()<100) return NAN;
    float m=median(heights);
    for(auto &z:heights) z=std::abs(z-m);
    return std::abs(m)<.15f && median(heights)<.025f ? m : NAN;
}

float footCue(const Frame &f,const Person &p,float floor)
{
    if (!p.transformed || !std::isfinite(floor) || p.confidence[10]<30 || p.confidence[13]<30) return NAN;
    const Depth &d=*f.depth;
    Vec hip=.5f*(p.camera.row(8)+p.camera.row(11));
    if (!hip.allFinite() || hip.y()<.6f) return NAN;
    for (const auto &other:f.people) if (&other!=&p) {
        Vec q=.5f*(other.camera.row(8)+other.camera.row(11));
        if (q.allFinite() && std::abs(q.y()-hip.y())<1 && std::abs(q.x()-hip.x())<1) return NAN;
    }
    int u=std::lround(d.w*.5f+d.fx*hip.x()/hip.y()),r=int(.7f*d.fx/hip.y());
    std::array<std::vector<float>,4> bands;
    for(int y=d.h/2;y<d.h;++y) for(int x=std::max(0,u-r);x<std::min(d.w,u+r);++x) {
        float z=d.at(x,y);
        if (!std::isfinite(z) || std::abs(z-hip.y())>.82f) continue;
        float h=(f.room*(z*d.ray(x,y))).z()-floor;
        if (h>.012f && h<=.32f) bands[h<=.065f?0:h<=.13f?1:h<=.21f?2:3].push_back(z);
    }
    std::vector<float> features;
    for(auto &a:bands) {
        if (a.size()<9) return NAN;
        std::sort(a.begin(),a.end());
        for(float fraction:{.1f,.3f,.5f,.7f,.9f}) {
            float k=fraction*(a.size()-1);
            features.push_back(std::lerp(a[size_t(k)],a[size_t(k)+1],k-std::floor(k)));
        }
    }
    const float ref=features[17];
    for(auto &z:features) z-=ref;
    return predict(weights::feet,features);
}

struct Decision {
    Costs total=Costs::Zero(),unary=Costs::Zero();
    Matrix transition=Matrix::Zero();
    float foot=NAN, face=NAN, dino=NAN, span=NAN;
    bool reset=false;
    int side=0;
    float margin=0;
};
struct Orientation {
    Costs prior=Costs::Zero();
    Pose previous;
    Confidence confidence{};
    qint64 stamp=0;
    Decision step(const Frame &f,const Person &p,float floor)
    {
        Decision d;
        d.reset=!stamp || f.stamp-stamp>600;
        if (d.reset) prior.setZero();
        float dt=(f.stamp-stamp)*.001f;
        const auto &c=p.confidence;
        std::array<float,7> face{c[0],std::min(c[14],c[15]),std::max(c[14],c[15]),
            std::min(c[16],c[17]),std::max(c[16],c[17]),std::abs(c[14]-c[15]),std::abs(c[16]-c[17])};
        for(auto &a:face) a/=100;
        if (*std::max_element(face.begin(),face.end())>0) d.face=predict(weights::face,face);
        d.dino=predict(weights::dino,p.descriptor);
        d.foot=footCue(f,p,floor);
        float evidence=0,weight=0;
        for(auto [cue,w]:{std::pair{d.face,.25f},std::pair{d.dino,1.f},std::pair{d.foot,1.f}}) {
            if (std::isfinite(cue)) { evidence+=w*cue; weight+=w; }
        }
        Pose image=p.camera;
        Vec hip=.5f*(p.camera.row(8)+p.camera.row(11));
        if (!hip.allFinite() || hip.y()<.2f || f.id<0) image.setConstant(NAN);
        else for(int k=0;k<18;++k) {
            Vec a=p.camera.row(k);
            if (a.y()>.15f) image.row(k)=hip.y()*a/a.y()-hip;
            else image.row(k).setConstant(NAN);
        }
        if (image.row(2).allFinite() && image.row(5).allFinite()) {
            d.span=(image(5,0)-image(2,0))/std::max(.08f,std::abs(.5f*(image(2,2)+image(5,2))));
            d.unary[1]=(std::abs(d.span)<.18f?.75f:.025f)
                +2*std::clamp(2*d.span,-1.f,1.f)*evidence/std::max(1.f,weight);
        }
        for(int s=0;s<2;s++) {
            for(int r=0;r<2;r++) {
                float sum=0,w=0;
                if (!d.reset) for(int k=2;k<14;++k) {
                    int a=s?swapIndex(k):k,b=r?swapIndex(k):k;
                    if (!image.row(a).allFinite() || !previous.row(b).allFinite()) continue;
                    float wt=std::min(c[a],confidence[b]);
                    float v=(image.row(a)-previous.row(b)).norm()/(.055f+.55f*dt);
                    sum+=wt*std::min(12.f,v*v); w+=wt;
                }
                d.transition(r,s)=w>0?sum/w:0;
            }
            d.total[s]=d.unary[s]+(.92f*prior+d.transition.col(s)).minCoeff();
        }
        prior=(d.total.array()-d.total.minCoeff()).min(6.f);
        previous=image; confidence=c; stamp=f.stamp;
        return d;
    }
};

// One median per two-second block. Widths remain diagnostic and are never transferred.
struct Calibration {
    struct Block { std::vector<float> values; std::array<int,3> views{}; };
    std::array<std::map<qint64,Block>,7> history;
    QJsonArray lengths;
    void update(const Pose &p,const Confidence &conf,float span,qint64 stamp)
    {
        if (!std::isfinite(span)) return;
        int view=std::abs(span)<.22f ? 0 : std::abs(span)<.60f ? 1 : 2;
        auto good=[&](int k) {return conf[k]>=65 && p.row(k).allFinite();};
        auto add=[&](int k,float v) {
            if (!(v>.08f && v<.95f)) return;
            auto &blocks=history[k];
            auto &b=blocks[stamp/2000];
            if (b.values.size()<100) { b.values.push_back(v); ++b.views[view]; }
            while (blocks.size()>10) blocks.erase(blocks.begin());
        };
        int index=0;
        for(int a:{2,3,8,9}) {
            if (good(a) && good(a+1) && good(a+3) && good(a+4)) {
                Vec l=p.row(a)-p.row(a+1),r=p.row(a+3)-p.row(a+4);
                float m=.5f*(l.norm()+r.norm());
                if (std::abs(l.norm()-r.norm())<.2f*m &&
                    std::abs(l.y())<.55f*l.norm() && std::abs(r.y())<.55f*r.norm()) add(index,m);
            }
            ++index;
        }
        if (good(2)&&good(5)&&good(8)&&good(11)) {
            Vec torso=.5f*(p.row(2)+p.row(5)-p.row(8)-p.row(11));
            if (std::abs(torso.y())<.15f) add(6,torso.norm());
            if (view==2) for(int a:{2,8}) if (std::abs(p(a,1)-p(a+3,1))<.12f)
                add(a==2?4:5,(p.row(a)-p.row(a+3)).norm());
        }
        lengths={};
        for(int k=0;k<7;++k) {
            std::vector<float> means;
            std::set<int> views;
            for (const auto &[id,b]:history[k]) if (b.values.size()>=4 && id>stamp/2000-10) {
                means.push_back(median(b.values));
                views.insert(std::max_element(b.views.begin(),b.views.end())-b.views.begin());
            }
            float m=median(means);
            for (auto &x:means) x=std::abs(x-m);
            bool width=k==4 || k==5;
            bool ready=means.size()>=(width?2u:3u) && (width || views.size()>=2) && median(means)<=.08f*m;
            lengths.append(ready?QJsonValue(m):QJsonValue(QJsonValue::Null));
        }
    }
};
}

struct Engine::Track {
    Orientation orientation;
    Calibration calibration;
    human::HumanKinematicModel model;
    human::AInfLaplacePoseEstimator fit;
    qint64 stamp=0;
    Vec root=Vec::Zero(), velocity=Vec::Zero();
    bool transformed=false;
    explicit Track(const human::InferenceConfig &cfg):fit(model,cfg) {}
};
struct Engine::Pending {
    Frame frame;
    std::map<QString,Decision> decisions;
    QJsonArray priors;
};
Engine::Engine(const human::InferenceConfig &cfg):config(cfg) {}
Engine::~Engine()=default;

QJsonArray Engine::push(Frame frame,const QJsonArray &priors)
{
    if (frame.stamp<=0 || frame.stamp==last) return {};
    if (frame.stamp<last || frame.stamp-last>2000) { tracks.clear(); queue.clear(); }
    last=frame.stamp;
    if (frame.depth && (frame.depth->stamp!=last || !frame.depth->valid())) frame.depth.reset();
    auto entry=std::make_unique<Pending>();
    float floor=floorHeight(frame);
    for (auto &p:frame.people) {
        auto &t=tracks[key(p)];
        if (!t) t=std::make_unique<Track>(config);
        for (auto &c:p.confidence) c=std::isfinite(c)?std::clamp(c,0.f,100.f):0.f;
        entry->decisions[key(p)]=t->orientation.step(frame,p,floor);
    }
    entry->frame=std::move(frame);
    entry->priors=priors;
    queue.push_back(std::move(entry));
    auto rows=resolve(last,false);
    std::erase_if(tracks,[&](const auto &item){return last-item.second->orientation.stamp>2000;});
    return rows;
}
QJsonArray Engine::flush(qint64 stamp) { return resolve(stamp,true); }

QJsonArray Engine::resolve(qint64 stamp,bool force)
{
    QJsonArray rows;
    while (!queue.empty()) {
        auto &batch=*queue.front();
        auto &f=batch.frame;
        bool wait=false;
        for (auto &[id,d]:batch.decisions) {
            Matrix path=Matrix::Constant(1e6f);
            path.diagonal()=d.total;
            Costs cost=d.total;
            for (size_t j=1;j<queue.size() && std::abs(cost[1]-cost[0])<1.8f;++j) {
                if (queue[j]->frame.stamp-f.stamp>300) break;
                auto it=queue[j]->decisions.find(id);
                if (it==queue[j]->decisions.end()) continue;
                const auto &next=it->second;
                if (next.reset) break;
                Matrix update;
                for (int a=0;a<2;a++) for (int b=0;b<2;b++)
                    update(a,b)=next.unary[b]+(path.row(a).transpose()+next.transition.col(b)).minCoeff();
                path=update;
                cost=path.rowwise().minCoeff();
            }
            d.side=cost[1]<cost[0];
            d.margin=std::abs(cost[1]-cost[0]);
            wait|=d.margin<1.8f;
        }
        if (!force && wait && stamp-f.stamp<300 && queue.size()<12) break;

        std::vector<std::vector<Candidate>> options;
        std::vector<float> scales;
        std::vector<int> restored;
        for (const auto &p:f.people) {
            auto &state=tracks.at(key(p));
            if (state->stamp && (f.stamp-state->stamp>1000 || state->transformed!=p.transformed)) {
                auto fresh=std::make_unique<Track>(config);
                fresh->orientation=state->orientation;
                state=std::move(fresh);
            }
            auto &t=*state;
            // Rebuild from defaults so an expired or withdrawn profile cannot persist.
            static const auto defaults=human::HumanKinematicModel{}.lengths();
            auto lengths=defaults;
            auto local=t.calibration.lengths;
            int transferred=0;
            for(auto row:batch.priors) {
                auto prior=row.toObject();
                auto age=f.stamp-prior["stamp"].toInteger();
                if (prior["node"].toString()!=p.node || prior["tracker"].toInt()!=p.tracker ||
                    age<0 || age>1500 || f.id<0 || !p.transformed) continue;
                auto saved=prior["bones"].toArray();
                if (saved.size()!=7) continue;
                if (local.empty()) local=QJsonArray{0,0,0,0,0,0,0};
                for(int k=0;k<4;++k) if (local[k].toDouble()<=0 && saved[k].toDouble()>.1 && saved[k].toDouble()<.8) {
                    local[k]=saved[k]; ++transferred;
                }
                break;
            }
            float *parts[]={&lengths.upper_arm,&lengths.lower_arm,&lengths.thigh,&lengths.calf};
            for(int k=0;k<4 && k<local.size();++k) if (local[k].toDouble()>0) *parts[k]=local[k].toDouble();
            if (local.size()==7 && local[6].toDouble()>.25 && local[6].toDouble()<.8)
                lengths.torso=local[6].toDouble();
            t.model.set_lengths(lengths);
            scales.push_back(std::clamp(lengths.torso/.5f,.8f,1.2f));
            restored.push_back(transferred);
            float prediction=NAN;
            if (t.stamp && f.stamp-t.stamp<=500 && p.transformed)
                prediction=(f.room.inverse()*(t.root+t.velocity*((f.stamp-t.stamp)*.001f))).y()-.12f;
            options.push_back(alternatives(p,f.depth.get(),prediction,scales.back()));
        }
        const auto choice=selectScene(options);
        std::vector<Pose> poses;
        std::vector<float> residuals;
        for(size_t n=0;n<f.people.size();++n) {
            const auto &p=f.people[n];
            auto &t=*tracks.at(key(p));
            auto &dec=batch.decisions.at(key(p));
            Pose obs=options[n][choice[n]].points;
            auto c=p.confidence;
            if (dec.side) for (int a:{2,3,4,8,9,10}) {
                obs.row(a).swap(obs.row(a+3));
                std::swap(c[a],c[a+3]);
            }
            int valid=0;
            for(int k=0;k<18;++k) {
                if (!obs.row(k).allFinite()) c[k]=0;
                if (c[k]>=config.min_kp_conf && c[k]>0) ++valid;
            }
            Pose camera=Pose::Constant(NAN);
            float residual=NAN;
            if (valid>=3) {
                Pose room=(f.room*obs.transpose()).transpose();
                float dt=t.stamp?std::clamp(.001f*(f.stamp-t.stamp),.001f,.5f):config.dt;
                auto r=t.fit.infer(room,c,dt);
                if (!r.rejected && r.kp_pred_aligned.allFinite()) {
                    camera=(f.room.inverse()*r.kp_pred_aligned.transpose()).transpose();
                    residual=r.rmse;
                    if (p.transformed && dec.margin>=1.8f &&
                        room(8,2)>room(9,2) && room(11,2)>room(12,2))
                        t.calibration.update(obs,c,dec.span,f.stamp);
                }
            }
            poses.push_back(camera);
            residuals.push_back(residual);
        }
        std::vector<Correction> corrections(poses.size());
        if (f.depth) corrections=refine(poses,scales,*f.depth);
        for(size_t n=0;n<f.people.size();++n) {
            const auto &p=f.people[n];
            auto &t=*tracks.at(key(p));
            const auto &dec=batch.decisions.at(key(p));
            const auto &s=corrections[n];
            QJsonObject row{{"node",p.node},{"tracker",p.tracker},{"frame",f.id},{"stamp",f.stamp},
                {"room_coordinates",p.transformed},{"depth",bool(f.depth)},{"layers",int(options[n].size())},
                {"choice",choice[n]},{"depth_m",options[n][choice[n]].depth},{"shift_m",s.shift},
                {"support",s.support},{"occluded",s.blocked},{"swap",bool(dec.side)},
                {"margin",dec.margin},{"resolved",dec.margin>=1.8f},{"delay_ms",stamp-f.stamp},
                {"foot",dec.foot},{"face",dec.face},{"dino",dec.dino},{"transferred",restored[n]},
                {"bones",t.calibration.lengths},{"rmse",residuals[n]},{"valid",poses[n].allFinite()}};
            if (poses[n].allFinite()) {
                Pose room=(f.room*poses[n].transpose()).transpose();
                Vec root=.5f*(room.row(8)+room.row(11));
                if (t.stamp && f.stamp>t.stamp) {
                    Vec speed=(root-t.root)/(.001f*(f.stamp-t.stamp));
                    t.velocity=.6f*t.velocity+.4f*speed.cwiseMax(-2.f).cwiseMin(2.f);
                }
                t.root=root; t.stamp=f.stamp; t.transformed=p.transformed;
                row["pelvis"]=QJsonArray{root.x(),root.y(),root.z()};
                if (p.baseline.allFinite()) {
                    row["joint_delta_m"]=(room-p.baseline).middleRows<12>(2).rowwise().norm().mean();
                    row["pelvis_delta_m"]=(root.transpose()-.5f*(p.baseline.row(8)+p.baseline.row(11))).norm();
                }
                QJsonArray joints;
                for (int k=0;k<18;++k) for (int j=0;j<3;++j) joints.append(room(k,j));
                row["pose"]=joints;
            }
            rows.append(row);
        }
        queue.pop_front();
    }
    return rows;
}
}
