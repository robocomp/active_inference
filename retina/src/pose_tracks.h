#pragma once
#include "yolo_human.h"
#include <algorithm>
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
    void merge(std::vector<PoseDetection>& observations,std::uint64_t now,bool rotated,float threshold) {
        if (now<=last) tracks.clear();
        last=now;
        std::erase_if(tracks,[&](auto &t){return now-t.stamp>400;});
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
