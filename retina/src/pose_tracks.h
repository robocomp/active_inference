#pragma once
#include "yolo_human.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace rc::human_pose {
// Pixel motion predicts association only. Never return an extrapolated observation.
class PoseTracks {
    struct Track {
        int id;
        cv::Rect box;
        std::uint64_t stamp;
        cv::Point2f velocity{};
        int misses=0;
        cv::Rect predict(std::uint64_t now) const {
            auto d=velocity*float(std::min<std::uint64_t>(150,now-stamp));
            return box+cv::Point(cvRound(d.x),cvRound(d.y));
        }
    };
    std::vector<Track> tracks;
    int next=0;
    std::uint64_t last=0;
    struct Split {
        cv::Rect feet, head;
        PoseDetection whole;
        std::uint64_t stamp;
    };
    std::vector<Split> splits;

    // Upright YOLO can detect each half of a horizontal person separately.
    // Require a stronger, simultaneous rotated observation spanning both
    // boxes, with its ankles and shoulders independently corroborated.
    static bool confirms(const PoseDetection &whole, const PoseDetection &feet,
                         const PoseDetection &head) {
        const auto w=whole.bbox, a=feet.bbox, b=head.bbox;
        const float covered=(a&w).area()+(b&w).area()-(a&b&w).area();
        if (!horizontal(w) || !horizontal(a) || !horizontal(b) ||
            whole.confidence<=std::max(feet.confidence,head.confidence) ||
            std::max(a.width,b.width)>.75*w.width || std::min(a.width,b.width)<.4*w.width ||
            (a&b).area()<=0 || overlap(a,b)>.35f || overlap(a|b,w)<.80f || covered<.80f*w.area() ||
            (a&w).area()<.80*a.area() || (b&w).area()<.80*b.area()) return false;
        // A visible second face contradicts the fragment interpretation.
        for(int k=0;k<5;++k) if(feet.kp[k].conf>=.5f) return false;
        auto agrees=[&](const PoseDetection &part,int k) {
            const auto &p=part.kp[k], &q=whole.kp[k];
            return p.conf>=.5f && q.conf>=.5f &&
                   std::hypot(p.x-q.x,p.y-q.y)<.10f*w.width;
        };
        return agrees(feet,15) && agrees(feet,16) && agrees(head,5) && agrees(head,6);
    }

    void rejectFragments(std::vector<PoseDetection>& obs, std::size_t upright, std::uint64_t now) {
        // Match track expiry (400 ms); abstains between rotated confirmations and never replays s.whole.
        std::erase_if(splits,[&](auto &s){return now-s.stamp>400;});
        // Only resolve an isolated pair. Any additional upright candidate
        // or competing full-body detection makes the grouping uncertain.
        if (upright!=2 || obs.size()<2 || obs.size()>3) return;
        for(int i:{0,1}) {
            const auto &feet=obs[i], &head=obs[1-i];
            if (obs.size()==3) {
                if (!confirms(obs[2],feet,head)) continue;
                splits={{feet.bbox,head.bbox,obs[2],now}};
                obs.erase(obs.begin(),obs.begin()+2);
                return;
            }
            if (std::ranges::any_of(splits,[&](const Split &s){
                return overlap(feet.bbox,s.feet)>.90f && overlap(head.bbox,s.head)>.90f &&
                       confirms(s.whole,feet,head);
            })) {
                obs.clear(); // abstain between measurements, never replay the whole pose
                return;
            }
        }
    }

    // An upright skeleton that a stronger rotated one contradicted in the same capture.
    struct Conflict {
        cv::Rect box;
        PoseDetection whole;
        std::uint64_t stamp;
    };
    std::vector<Conflict> conflicts;

    // Same horizontal body (nearly equal boxes), weaker score, and a torso joint elsewhere.
    // The limits are those confirms() uses for the same comparisons.
    static bool contradicted(const PoseDetection &weak, const PoseDetection &whole) {
        const auto w=whole.bbox;
        if (!horizontal(weak.bbox) || !horizontal(w) || whole.confidence<=weak.confidence ||
            overlap(weak.bbox,w)<.80f) return false;
        return std::ranges::any_of(std::array{5,6,11,12},[&](int k) {
            const auto &p=weak.kp[k], &q=whole.kp[k];
            return p.conf>=.5f && q.conf>=.5f &&
                   std::hypot(p.x-q.x,p.y-q.y)>=.10f*w.width;
        });
    }

    // The rotated pass runs on some captures only. In between, an upright skeleton it has just
    // contradicted would be published on the same track and move the person. Withhold that reading
    // while it keeps repeating. The stored pose is compared, never published. A changed box, joints
    // that now agree, a second lying person or 400 ms without a new contradiction ends the rule.
    // Returns the withheld boxes, which still show that the body is there.
    std::vector<cv::Rect> rejectContradicted(std::vector<PoseDetection>& obs, std::size_t upright, std::uint64_t now) {
        std::erase_if(conflicts,[&](auto &c){return now-c.stamp>400;});
        if (!upright || upright>obs.size()) return {};
        const auto middle=obs.begin()+upright;
        auto touching=[](auto from,auto to,cv::Rect box) {
            return std::count_if(from,to,[&](auto &q){return horizontal(q.bbox) && (q.bbox&box).area()>0;});
        };
        std::vector<std::size_t> withheld;
        for (std::size_t i=0;i<upright;++i) {
            const auto &p=obs[i];
            if (!horizontal(p.bbox) || touching(obs.begin(),middle,p.bbox)!=1) continue;
            const auto partners=touching(middle,obs.end(),p.bbox);
            if (partners>1) continue;
            if (partners==1) {
                const auto &whole=*std::find_if(middle,obs.end(),[&](auto &q){
                    return horizontal(q.bbox) && (q.bbox&p.bbox).area()>0;});
                if (touching(obs.begin(),middle,whole.bbox)!=1) continue;
                std::erase_if(conflicts,[&](auto &c){return overlap(c.box,p.bbox)>.90f;});
                if (contradicted(p,whole)) conflicts.push_back({p.bbox,whole,now});
            } else if (std::ranges::any_of(conflicts,[&](auto &c){
                return overlap(c.box,p.bbox)>.90f && contradicted(p,c.whole);
            })) withheld.push_back(i);
        }
        std::vector<cv::Rect> boxes;
        for (auto i=withheld.rbegin();i!=withheld.rend();++i) {
            boxes.push_back(obs[*i].bbox);
            obs.erase(obs.begin()+*i);
        }
        return boxes;
    }
public:
    static bool horizontal(cv::Rect b) { return b.width>1.35*b.height; }
    static float overlap(cv::Rect a,cv::Rect b) {
        float intersection=(a&b).area();
        return intersection/std::max(1.f,a.area()+b.area()-intersection);
    }
    static void restore(PoseDetection &p,cv::Size size,bool clockwise) {
        auto b=p.bbox;
        p.bbox=clockwise ? cv::Rect(b.y,size.height-b.x-b.width,b.height,b.width)
                         : cv::Rect(size.width-b.y-b.height,b.x,b.height,b.width);
        for (auto &k:p.kp) {
            float x=k.x,y=k.y;
            k.x=clockwise ? y : size.width-1-y;
            k.y=clockwise ? size.height-1-x : x;
        }
    }
    void merge(std::vector<PoseDetection>& observations,std::uint64_t now,bool rotated,float threshold,std::size_t upright=0,std::size_t checked=0) {
        // `upright` and `checked` both count the leading upright observations. Each enables one rule,
        // fragments and contradictions respectively, and zero turns it off.
        if (now<=last) {tracks.clear(); splits.clear(); conflicts.clear();}
        const auto withheld=rejectContradicted(observations,checked,now);
        upright-=std::min(upright,withheld.size());
        rejectFragments(observations,upright,now);
        last=now;
        std::erase_if(tracks,[&](auto &t){return now-t.stamp>400;});
        // Keep the identity of a body whose reading was withheld. Nothing is published for it.
        for (auto &box:withheld) {
            auto t=std::ranges::max_element(tracks,{},[&](auto &t){return overlap(t.box,box);});
            if (t!=tracks.end() && overlap(t->box,box)>.25f) { t->box=box; t->stamp=now; t->misses=0; }
        }
        std::stable_sort(observations.begin(),observations.end(),[](auto &a,auto &b){return a.confidence>b.confidence;});
        std::vector<PoseDetection> kept;
        for (auto &p:observations) {
            if (std::ranges::any_of(kept,[&](auto &q){return overlap(q.bbox,p.bbox)>threshold;})) continue;
            Track *best=nullptr;
            float quality=.25f;
            for (auto &t:tracks) {
                if (t.stamp==now) continue;
                float score=overlap(t.predict(now),p.bbox);
                if (score>quality) {quality=score;best=&t;}
            }
            if (!best) {
                tracks.push_back({next++,p.bbox,now});
                best=&tracks.back();
            } else {
                auto centre=[](cv::Rect r){return cv::Point2f(r.x+r.width*.5f,r.y+r.height*.5f);};
                auto v=(centre(p.bbox)-centre(best->box))*(1.f/float(now-best->stamp));
                v.x=std::clamp(v.x,-.28f,.28f);
                v.y=std::clamp(v.y,-.28f,.28f);
                best->velocity=best->velocity*.55f+v*.45f;
                best->box=p.bbox;
                best->stamp=now;
                best->misses=0;
            }
            p.track_id=best->id;
            kept.push_back(std::move(p));
        }
        for (auto &t:tracks) {
            if (t.stamp==now) continue;
            if (horizontal(t.box) && (!rotated || std::ranges::any_of(kept,[&](auto &p){
                return !horizontal(p.bbox) && overlap(t.predict(now),p.bbox)>.03f;
            }))) continue;
            ++t.misses;
        }
        std::erase_if(tracks,[](auto &t){return t.misses>=2;});
        observations=std::move(kept);
    }
};
}
