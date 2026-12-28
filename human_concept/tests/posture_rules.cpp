#include "posture_rules.h"
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <iostream>
#include <random>
#include <cassert>

using namespace rc::human;
using namespace rc::human::KP;

KpArray pose(float hip,float knee,float forward,float foot)
{
    KpArray p=KpArray::Zero();
    p.row(NECK)<<0,0,hip+.55f;
    for (int i:{R_HIP,L_HIP}) {
        p.row(i)<<0,0,hip;
        p.row(i+1)<<forward,0,knee;
        p.row(i+2)<<foot,0,0;
    }
    return p;
}

int main()
{
    QFile file("human_concept/etc/postures.json");
    assert(file.open(QIODevice::ReadOnly));
    auto data=file.readAll();
    PostureRules rules;
    QString error;
    assert(rules.load(data,error));
    Recognition baseline;
    PostureRules::State state;
    QStringList labels{"standing","sitting","lying","crouching","bending","kneeling","unknown"};
    double worst=0;
    int total=0;
    auto compare=[&](double t,const KpArray &p,const PostureRules::Confidence &c={}) {
        baseline.update(t,p,c,15);
        auto out=rules.update(state,t,p,c,15);
        assert(out["label"].toString().toStdString()==baseline.posture);
        for (int i=0;i<7;++i) {
            double diff=std::abs(out["scores"].toObject()[labels[i]].toDouble()-baseline.scores[i]);
            worst=std::max(worst,diff);
            assert(diff<1e-5);
        }
        ++total;
        return out;
    };
    auto lying=pose(0,0,.5,1);
    lying.row(NECK)<<-.5,0,0;
    auto bending=pose(1,.5,0,0);
    bending.row(NECK)<<.5,0,1.2;
    std::array<KpArray,7> cases{pose(1,.5,0,0),pose(.5,.5,.5,.5),lying,
        pose(.35,.25,.45,0),bending,pose(.5,0,0,-.5),KpArray::Zero()};
    for (int i=0;i<7;++i) assert(compare(i,cases[i])["label"]==labels[i]);
    std::mt19937 rng(914);
    std::normal_distribution<float> noise(0,.035f);
    double t=10;
    for (int n=0;n<10000;++n) {
        auto p=cases[(n/21)%7];
        std::array<float,18> conf;
        conf.fill(90);
        for (auto &v:p.reshaped()) v+=noise(rng);
        if (n%4==0) conf[rng()%18]=0;
        if (n%9==0) p.row(rng()%18).setConstant(NAN);
        t+=n%101==0 ? 1 : .05;
        compare(t,p,conf);
    }
    std::cout<<total<<" comparisons, max score difference "<<worst<<"\n";
    for (int variant=0;variant<3;variant++) {
        auto p=lying;
        p.col(2).array()+=.15f;
        Eigen::Vector3f right(0,variant==0?1:variant==1?-1:0,variant==2?1:0);
        for (int h:{R_HIP,L_HIP}) {
            float sign=h==R_HIP?1:-1;
            for (int k=h;k<h+3;++k) p.row(k)+=(sign*.12f*right).transpose();
            p.row(h-6)=p.row(NECK)+(sign*.18f*right).transpose();
        }
        PostureRules::State s;
        auto tags=[&](double t){
            return rules.update(s,t,p,{},15)["candidates"].toArray();
        };
        assert(tags(0).empty() && tags(.4).empty());
        QStringList expected{"prone_near_floor","supine_near_floor","lateral_near_floor"};
        assert(tags(.5)==QJsonArray{expected[variant]});
        p.row(R_SHOULDER).setConstant(NAN);
        assert(tags(.6).empty());
        p.col(2).array()+=.6f;
        p.row(R_SHOULDER)=p.row(NECK)+(.18f*right).transpose();
        assert(tags(2).empty() && tags(2.6).empty());
    }
    assert(!rules.load("{}",error));
    assert(!rules.load(QByteArray(data).replace("tilt_deg","magic"),error));
    assert(!rules.load(QByteArray(data).replace("0,25","0,0"),error));
    assert(!rules.load(QByteArray(data).replace("standing","sitting"),error));
    assert(compare(t+2,cases[0])["generation"].toInt()==1);

    // Optional single-avatar native replay reports, separated by avatar and capture time.
    int n=0;
    QString previous;
    std::string input;
    while (std::getline(std::cin,input)) {
        auto row=QJsonDocument::fromJson(QByteArray::fromStdString(input)).object();
        auto coords=row["pose"].toArray();
        if (coords.size()!=54 || !row["room_coordinates"].toBool()) continue;
        KpArray p;
        for (int i=0;i<54;++i) p(i/3,i%3)=coords[i].toDouble(NAN);
        if (previous!=row["node"].toString()) { baseline={}; state={}; }
        previous=row["node"].toString();
        compare(row["stamp"].toDouble()*.001,p);
        ++n;
    }
    std::cout<<n<<" replay fits, overall max score difference "<<worst<<"\n";
}
