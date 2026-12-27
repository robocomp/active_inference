#include "vfe_inference.h"
#include "human_controller.h"
#include "recognition.h"
#include <cassert>
#include <numeric>
#include <iostream>
using namespace rc::human;
using namespace rc::human::KP;

KpArray pose(float hip, float knee, float forward, float foot)
{
    KpArray p = KpArray::Zero();
    p.row(NECK) << 0,0,hip+.55;
    for (int i : {R_HIP,L_HIP})
    {
        p.row(i) << 0,0,hip;
        p.row(i+1) << forward,0,knee;
        p.row(i+2) << foot,0,0;
    }
    return p;
}

int main()
{
    auto check = [](const KpArray& p, std::string expected) {
        Recognition r;
        r.update(0,p,{},15);
        std::cout << expected << " -> " << r.posture << std::endl;
        assert(r.posture == expected);
        assert(std::abs(std::accumulate(r.scores.begin(),r.scores.end(),0.f)-1)<1e-5);
    };
    auto standing = pose(1,.5,0,0);
    check(standing,"standing");
    check(pose(.5,.5,.5,.5),"sitting");
    check(pose(.5,0,0,-.5),"kneeling");
    check(pose(.35,.25,.45,0),"crouching");
    auto bent = standing;
    bent.row(NECK) << .5,0,1.2;
    check(bent,"bending");
    auto lying = pose(0,0,.5,1);
    lying.row(NECK) << -.5,0,0;
    check(lying,"lying");
    check(KpArray::Zero(),"unknown");
    Recognition r;
    for (int i=0; i<=10; ++i)
        r.update(i*.1,standing,{},15);
    assert(r.motion=="stationary");
    r.update(1.1,pose(.5,.5,.5,.5),{},15);
    assert(r.motion=="lowering");
    assert(r.posture=="standing");
    r.update(3,standing,{},15);
    assert(r.motion=="unknown");
    for (int i=0; i<10; ++i)
    {
        auto p = standing;
        p.col(0).array() += i*.08f;
        p(R_ANKLE,0) += i<6 ? .18f : -.18f;
        r.update(3.1+i*.1,p,{},15);
        if (i==5) assert(r.motion=="moving");
    }
    assert(r.motion=="walking");
    std::array<float,18> low{};
    r.update(4.2,standing,low,15);
    assert(r.motion=="unknown" && r.posture=="unknown");
    for (int i=0; i<=6; ++i)
        r.update(5+i*.1,pose(.5,.5,.5,.5),{},15);
    r.update(5.7,standing,{},15);
    assert(r.motion=="rising");

    HumanKinematicModel model;
    auto lengths = model.lengths();
    BoneCalibration flags{};
    auto measured = standing;
    measured(R_KNEE,2) = .6;
    measured.row(R_ANKLE).setConstant(NAN);
    measured.row(L_ANKLE).setConstant(NAN);
    calibrate_lengths(lengths,measured,{},15,.05,flags);
    assert(std::abs(lengths.thigh-.45f)<1e-5 && !flags.count[3]);
    calibrate_lengths(lengths,standing,{},15,.05,flags);
    assert(flags.count[3] && std::abs(lengths.calf-.5f)<1e-5);

    for (int i=0; i<20; ++i)
        calibrate_lengths(lengths,standing,{},15,.05,flags);
    assert(flags.ready(2) && flags.ready(3));
    const auto biased = pose(.45,.45,.32,.32);
    for (int i=0; i<500; ++i)
        calibrate_lengths(lengths,biased,{},15,.05,flags);
    assert(std::abs(lengths.thigh-.5f)<1e-5 && std::abs(lengths.calf-.5f)<1e-5);

    // A repeatable side-view collapse must not lock shoulder width.
    auto side = standing;
    side(R_SHOULDER,0) = .08;
    side(L_SHOULDER,0) = -.08;
    for (int i=0; i<20; ++i)
        calibrate_lengths(lengths,side,{},15,.05,flags);
    assert(!flags.count[4]);
    side(R_SHOULDER,0) = .2;
    side(L_SHOULDER,0) = -.2;
    for (int i=0; i<20; ++i)
        calibrate_lengths(lengths,side,{},15,.05,flags);
    assert(flags.ready(4) && std::abs(lengths.shoulder_offset_x-.2f)<1e-5);

    InferenceConfig cfg;
    cfg.omega_max = 3;
    cfg.w_neutral = 1;
    cfg.gn_steps = 2;
    cfg.max_innovation = 1;
    AInfLaplacePoseEstimator estimator(model,cfg);
    PoseVector angles = PoseVector::Zero();
    const auto world = [&](const PoseVector& x) -> KpArray {
        KpArray out = model.forward(x)*Rx(1.5707963f).transpose();
        out.col(2).array() += 1;
        return out;
    };
    std::array<float,18> conf;
    conf.fill(100);
    auto result = estimator.infer(world(angles),conf,.05);
    angles(LEG_R) = angles(LEG_L) = 1.57;
    angles(LEG_R+2) = angles(LEG_L+2) = 1.57;
    const auto seated = world(angles);
    Recognition fitted;
    for (int i=0;i<60;++i)
    {
        const auto previous = result.mu;
        result = estimator.infer(seated,conf,.05);
        for (int j=0;j<DOF;++j)
            assert(std::abs(result.mu(j)-previous(j)) <= .05*(j==8||j==9 ? cfg.vlin_max : cfg.omega_max)+1e-5);
        fitted.update(i*.05,result.kp_pred_aligned,conf,15);
    }
    std::cout << "seated " << result.mean_l2 << " " << result.mu.tail<6>().transpose()
              << " " << fitted.posture << std::endl;
    assert(fitted.posture=="sitting" && result.mean_l2<.04);
    angles.segment<3>(LEG_L).setZero();
    for (int i=0;i<50;++i) result=estimator.infer(world(angles),conf,.05);
    assert(result.mu(LEG_L+2)<.3 && result.mu(LEG_R+2)>1.2);

    // Independent person with long limbs, observed in a bent pose.
    auto person = model.lengths();
    person.thigh *= 1.25;
    person.calf *= 1.2;
    const auto target = HumanKinematicModel(person).forward(angles);
    auto estimated = model.lengths();
    BoneCalibration seen{};
    calibrate_lengths(estimated,target,conf,15,.05,seen);
    HumanKinematicModel personalized(estimated);
    auto error = [&](const HumanKinematicModel& m) {
        AInfLaplacePoseEstimator fit(m,cfg);
        for (int i=0;i<60;++i) fit.infer(target,conf,.05);
        return fit.infer(target,conf,.05).mean_l2;
    };
    const float before=error(model), after=error(personalized);
    std::cout << "Personalized mean joint error (m) " << before << " -> " << after << std::endl;
    assert(after<before);

    AInfLaplacePoseEstimator gait(model,cfg);
    Recognition walker;
    for (int i=0;i<60;++i)
    {
        angles.setZero();
        angles(LEG_R) = .32*std::sin(.25*i);
        angles(LEG_L) = -angles(LEG_R);
        auto moving = world(angles);
        moving.col(1).array() += .035*i;
        const auto frame = gait.infer(moving,conf,.05);
        walker.update(i*.05,frame.kp_pred_aligned,conf,15);
    }
    std::cout << "Fitted gait: " << walker.motion << " " << walker.speed << " m/s" << std::endl;
    assert(walker.motion=="walking");

    PoseVector cmd=PoseVector::Zero(), velocity=PoseVector::Zero();
    for (int i=0;i<20;++i)
    {
        const auto previous = cmd;
        track_angles(cmd,velocity,PoseVector::Constant(2),.05,{3,12,1,10});
        for (int k=0;k<DOF;++k)
            assert(std::abs(cmd(k)-previous(k))<=.05*(k==8||k==9 ? 1 : 3)+1e-5);
    }
}
