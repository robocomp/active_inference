#include "pose_tracks.h"
#include <cassert>
using namespace rc::human_pose;

int main()
{
    PoseDetection p;
    p.bbox={10,20,40,120};
    p.kp[0]={29,55,.8f};
    auto q=p;
    PoseTracks::restore(p,{640,384},true);
    assert(p.bbox==cv::Rect(20,334,120,40));
    assert(p.kp[0].x==55 && p.kp[0].y==354);
    PoseTracks::restore(q,{640,384},false);
    assert(q.bbox==cv::Rect(500,10,120,40));
    assert(q.kp[0].x==584 && q.kp[0].y==29);

    PoseTracks tracks;
    std::vector<PoseDetection> frame;
    auto step=[&](int ms,bool auxiliary,std::vector<PoseDetection> observations) {
        frame=std::move(observations);
        tracks.merge(frame,ms,auxiliary,.45f);
    };
    p.confidence=.8;
    q.confidence=.9;
    step(100,true,{p,q,p});
    assert(frame.size()==2 && frame[0].track_id!=frame[1].track_id);
    int id=frame[1].track_id;
    for(int t=125;t<200;t+=25) {
        step(t,false,{});
        assert(frame.empty()); // No prediction enters WM.
    }
    p.bbox.x+=4;
    step(200,true,{p});
    assert(frame[0].track_id==id);
    step(300,true,{});
    step(400,true,{});
    step(500,true,{p});
    assert(frame[0].track_id!=id);
    id=frame[0].track_id;
    step(1000,true,{p});
    assert(frame[0].track_id!=id);
}
