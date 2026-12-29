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

    // Selectable config defaults: upright-only until orientation_hz>0, split suppression toggleable.
    YoloHumanProcessor::Config cfg;
    assert(cfg.orientation_hz==0 && cfg.suppress_split_fragments);

    // Build a realistic supine fragment pair + stronger rotated whole (modeled on apartment floor1).
    auto make_supine_split=[&]() {
        PoseDetection feet, head, whole;
        feet.confidence=.60f; feet.bbox={378,457,188,72};
        feet.kp[5]={546,488,.79f}; feet.kp[6]={541,481,.75f};
        feet.kp[11]={496,498,.95f}; feet.kp[12]={492,487,.94f};
        feet.kp[15]={401,512,.93f}; feet.kp[16]={410,496,.93f};

        head.confidence=.36f; head.bbox={500,465,198,61};
        head.kp[4]={678,484,.43f};
        head.kp[5]={651,486,.88f}; head.kp[6]={661,495,.96f};
        head.kp[11]={580,483,.86f}; head.kp[12]={585,484,.91f};
        head.kp[15]={533,507,.76f}; head.kp[16]={527,511,.90f};

        whole.confidence=.85f; whole.bbox={381,460,320,68};
        whole.kp[3]={678,477,.80f};
        whole.kp[5]={643,499,.99f}; whole.kp[6]={642,486,.97f};
        whole.kp[11]={546,505,.99f}; whole.kp[12]={548,491,.99f};
        whole.kp[15]={401,514,.99f}; whole.kp[16]={424,494,.99f};
        return std::tuple{feet, head, whole};
    };

    // 1. Confirmed split suppresses fragments, abstains within 400 ms (never replaying whole),
    // keeps track continuity, and falls back after expiry.
    {
        auto [feet, head, whole]=make_supine_split();
        PoseTracks pt;
        auto run=[&](std::uint64_t ms, bool rot, std::vector<PoseDetection> obs, std::size_t upright) {
            pt.merge(obs,ms,rot,.45f,upright);
            return obs;
        };

        // Before confirmation, upright-only pair is kept conservatively.
        auto out=run(1000,false,{feet,head},2);
        assert(out.size()==2);

        // Selectable opt-out (upright=0): normal NMS runs, but split memory is NOT populated,
        // so the following upright-only pair is not suppressed.
        out=run(1050,true,{feet,head,whole},0);
        assert(out.size()==1 && out[0].bbox==whole.bbox);
        out=run(1075,false,{feet,head},0);
        assert(out.size()==2);

        // Order-independent confirmation: [head, feet, whole] resolves to whole only.
        out=run(1100,true,{head,feet,whole},2);
        assert(out.size()==1 && out[0].bbox==whole.bbox);
        const int whole_id=out[0].track_id;

        // Between rotated measurements (<= 400 ms): abstain (empty), never resurrect cached whole!
        out=run(1200,false,{feet,head},2);
        assert(out.empty());
        out=run(1450,false,{feet,head},2);
        assert(out.empty());
        out=run(1500,false,{feet,head},2);
        assert(out.empty());

        // Non-monotonic timestamp resets tracks & splits; next confirmation starts a fresh track.
        out=run(1500,false,{feet,head},2);
        assert(out.size()==2);
        out=run(1600,true,{feet,head,whole},2);
        assert(out.size()==1 && out[0].bbox==whole.bbox);
        const int fresh_id=out[0].track_id;
        out=run(1850,false,{feet,head},2);
        assert(out.empty());
        out=run(1950,true,{feet,head,whole},2);
        assert(out.size()==1 && out[0].track_id==fresh_id && whole_id>=0);

        // After 400 ms without rotated confirmation, split memory expires -> both fragments returned.
        out=run(2351,false,{feet,head},2);
        assert(out.size()==2);

        // Shifted boxes after confirmation (>10% box change) are not suppressed.
        out=run(2400,true,{feet,head,whole},2);
        assert(out.size()==1);
        auto shifted_feet=feet; shifted_feet.bbox.x-=40;
        out=run(2500,false,{shifted_feet,head},2);
        assert(out.size()==2);
    }

    // 2. Genuine two-person controls (including overlapping people) must never be merged or suppressed.
    {
        auto [feet, head, whole]=make_supine_split();
        // Verify neither immediate fragment removal (with NMS threshold high enough to keep both)
        // nor cached split abstention on the subsequent upright-only frame occurs.
        auto check_not_split=[&](std::vector<PoseDetection> obs, std::size_t upright, float nms_thresh=.45f) {
            PoseTracks pt;
            auto next=obs;
            if (next.size()>upright) next.resize(upright);
            pt.merge(obs,1000,obs.size()>upright,nms_thresh,upright);
            assert(obs.size()>=upright);
            pt.merge(next,1100,false,nms_thresh,upright);
            assert(next.size()==upright);
        };

        // Two standing people (separated and overlapping).
        PoseDetection s1, s2;
        s1.confidence=.90f; s1.bbox={100,150,120,340};
        s2.confidence=.85f; s2.bbox={180,160,120,330}; // overlapping standing people
        check_not_split({s1,s2},2);

        // One standing + one lying (overlapping).
        PoseDetection l1=whole; l1.bbox={120,440,300,70};
        check_not_split({s1,l1},2);

        // Two overlapping horizontal lying people (head-to-feet) where left person has a visible face/ear.
        for (int face_kp=0; face_kp<5; ++face_kp) {
            auto left_person=feet;
            left_person.kp[face_kp]={540,475,.65f};
            check_not_split({left_person,head,whole},2,.65f);
        }

        // Two disjoint lying people separated by a horizontal gap, even with a stronger spanning box.
        {
            auto p1=feet, p2=head, span=whole;
            p1.bbox={200,460,160,65}; p1.kp[15]={220,510,.95f}; p1.kp[16]={230,495,.95f};
            p2.bbox={440,460,160,65}; p2.kp[5]={560,485,.95f};  p2.kp[6]={570,495,.95f};
            span.bbox={200,460,400,65}; // 80 px gap => covered < 80% of span.area()
            span.kp[15]={220,510,.99f}; span.kp[16]={230,495,.99f};
            span.kp[5]={560,485,.99f};  span.kp[6]={570,495,.99f};
            check_not_split({p1,p2,span},2);
        }

        // Two overlapping parallel/stacked lying people (high overlap & wide boxes).
        {
            auto a=whole, b=whole;
            a.confidence=.70f; a.bbox={380,440,300,68};
            b.confidence=.68f; b.bbox={390,475,300,68};
            check_not_split({a,b,whole},2,.85f);
        }

        // Weaker rotated whole must not merge fragments.
        {
            auto weak=whole; weak.confidence=feet.confidence;
            check_not_split({feet,head,weak},2,.65f);
        }

        // Mismatched ankle/shoulder keypoints must not merge.
        {
            auto bad_feet=feet; bad_feet.kp[15].x+=60;
            check_not_split({bad_feet,head,whole},2,.65f);
            auto bad_head=head; bad_head.kp[5].x-=60;
            check_not_split({feet,bad_head,whole},2,.65f);
        }

        // Isolated-pair guard: third upright person prevents grouping guess.
        check_not_split({s1,feet,head,whole},3,.65f);
    }

    // 3. A weak upright skeleton contradicted by a stronger rotated one. Joints from the recorded
    // rigid side pose (cortex-pilot c1/side1, native frame 1798552026419).
    {
        PoseDetection weak, strong;
        weak.confidence=.343f; weak.bbox={366,426,343,104};
        weak.kp[5]={666,477,.74f}; weak.kp[6]={669,463,.65f};
        weak.kp[11]={587,478,.92f}; weak.kp[12]={592,463,.93f};
        strong.confidence=.850f; strong.bbox={378,424,337,107};
        strong.kp[5]={653,444,.99f}; strong.kp[6]={651,511,.99f};
        strong.kp[11]={568,455,.99f}; strong.kp[12]={567,496,.99f};
        PoseDetection standing; standing.confidence=.90f; standing.bbox={100,150,120,340};

        PoseTracks pt;
        auto run=[&](std::uint64_t ms, std::vector<PoseDetection> obs, std::size_t upright, bool on=true) {
            pt.merge(obs,ms,obs.size()>upright,.45f,upright,on?upright:0);
            return obs;
        };
        auto same=[](const PoseDetection &a,const PoseDetection &b) {
            if (a.bbox!=b.bbox || a.confidence!=b.confidence) return false;
            for (int k=0;k<17;++k) if (a.kp[k].x!=b.kp[k].x || a.kp[k].y!=b.kp[k].y || a.kp[k].conf!=b.kp[k].conf) return false;
            return true;
        };

        // Nothing is withheld before a contradiction has been measured.
        assert(run(1000,{weak},1).size()==1);
        auto out=run(1040,{weak,strong},1);
        assert(out.size()==1 && same(out[0],strong));
        const int id=out[0].track_id;
        for (int t=1080;t<=1440;t+=40) assert(run(t,{weak},1).empty());     // abstains, no replay
        assert(run(1480,{weak},1).size()==1);                               // expires after 400 ms
        out=run(1500,{weak,strong},1);
        assert(out.size()==1 && same(out[0],strong) && out[0].track_id==id);
        assert(run(1500,{weak},1).size()==1);                               // clock restart forgets

        // Off: the old alternation on one track.
        pt=PoseTracks{};
        out=run(2000,{weak,strong},1,false);
        const int legacy=out[0].track_id;
        out=run(2040,{weak},1,false);
        assert(out.size()==1 && same(out[0],weak) && out[0].track_id==legacy);

        // A fresh upright skeleton that agrees with the rotated one is published unchanged.
        auto good=strong; good.confidence=.60f;
        for (auto &k:good.kp) k.x+=8;
        pt=PoseTracks{};
        run(3000,{weak,strong},1);
        out=run(3040,{good},1);
        assert(out.size()==1 && same(out[0],good));
        // Measured agreement also clears the earlier contradiction.
        run(3080,{weak,strong},1);
        run(3120,{good,strong},1);
        assert(run(3160,{weak},1).size()==1);

        // A moved person, a stronger upright reading and joints without confidence are kept.
        auto check_kept=[&](PoseDetection first, PoseDetection rotated, PoseDetection next) {
            pt=PoseTracks{};
            run(4000,{first,rotated},1);
            assert(run(4040,{next},1).size()==1);
        };
        auto moved=weak; moved.bbox.x+=30;
        check_kept(weak,strong,moved);
        auto sure=weak; sure.confidence=.90f;
        check_kept(weak,strong,sure);
        check_kept(sure,strong,sure);
        auto vague=weak; for (int k:{5,6,11,12}) vague.kp[k].conf=.4f;
        check_kept(vague,strong,vague);
        auto elsewhere=strong; elsewhere.bbox.y-=60;                         // another lying body
        check_kept(weak,elsewhere,weak);

        // Two people. A standing companion is never touched, before or after the contradiction.
        pt=PoseTracks{};
        out=run(5000,{standing,weak,strong},2);
        assert(out.size()==2);
        out=run(5040,{standing,weak},2);
        assert(out.size()==1 && same(out[0],standing));
        // Two lying people whose boxes touch are ambiguous, so both stay.
        auto second=weak; second.bbox.y+=60; second.confidence=.5f;
        pt=PoseTracks{};
        run(6000,{weak,second,strong},2);
        assert(run(6040,{weak,second},2).size()==2);
        pt=PoseTracks{};
        run(6100,{weak,strong},1);
        assert(run(6140,{weak,second},2).size()==2);                         // second person arrives
        // Two separate lying people: only the contradicted reading is withheld.
        auto apart=weak; apart.bbox={366,600,343,104}; apart.confidence=.5f;
        pt=PoseTracks{};
        run(7000,{weak,apart,strong},2);
        out=run(7040,{weak,apart},2);
        assert(out.size()==1 && same(out[0],apart));

        // Both rules together: the fragment rule still sees the right count.
        auto [feet, head, whole]=make_supine_split();
        for (auto *q:{&feet,&head,&whole}) { q->bbox.y-=300; for (auto &k:q->kp) k.y-=300; }
        pt=PoseTracks{};
        auto both=[&](std::uint64_t ms,std::vector<PoseDetection> obs,std::size_t n) {
            pt.merge(obs,ms,obs.size()>n,.45f,n,n); return obs; };
        assert(both(8000,{feet,head,whole},2).size()==1);
        assert(both(8040,{feet,head},2).empty());

        YoloHumanProcessor::Config on;
        assert(on.reject_contradicted);
    }
}
