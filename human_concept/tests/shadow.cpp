#include "shadow_geometry.h"
#include "../../common/human_shadow.h"
#include "../../lthm_agent/src/memory.h"
#include <QCoreApplication>
#include <QTemporaryDir>
#include <cassert>

using namespace rc::shadow;

int main(int argc,char **argv)
{
    QCoreApplication app(argc,argv);
    QTemporaryDir tmp;
    assert(tmp.isValid());
    qputenv("CORTEX_HUMAN_SHADOW_DIR",tmp.path().toUtf8());
    Capsule cylinder{{0,3,-1},{0,3,1},.1f};
    assert(std::abs(cylinder.hit(Vec::UnitY())-2.9f)<.001f);
    assert(!std::isfinite(cylinder.hit({1,1,0})));

    Frame f;
    f.room.translation().z()=1;
    f.stamp=1000;
    f.id=10;
    auto d=std::make_shared<Depth>(Depth{320,240,220,220,1000,std::vector<float>(320*240,2.9f)});
    f.depth=d;
    Person p;
    p.node="7"; p.tracker=2; p.transformed=true;
    p.confidence.fill(100);
    auto rest=rc::human::standard_template();
    p.camera.col(0)=rest.col(0);
    p.camera.col(1).setConstant(3);
    p.camera.col(2)=rest.col(1).array()-1;
    p.baseline=(f.room*p.camera.transpose()).transpose();
    f.people.push_back(p);
    auto far=p.camera;
    far.col(1).array()+=1;
    std::vector<Pose> bodies{p.camera,far};
    auto stats=refine(bodies,{1,1},*d);
    assert(stats[0].support>12 && stats[1].blocked>0);
    // A background range at every joint should lose to the nearer surface.
    auto background=p;
    background.camera*=2;
    auto options=alternatives(background,d.get(),NAN,1);
    assert(options.size()>1 && selectScene({options}).front()!=0);
    Engine engine({});
    auto fit=[&](QJsonArray priors={}) {
        auto rows=engine.push(f,priors);
        if (rows.empty()) rows=engine.flush(f.stamp+300);
        assert(rows.size()==1);
        return rows.first().toObject();
    };
    auto row=fit();
    assert(row["valid"].toBool() && row["depth"].toBool() && row["pose"].toArray().size()==54);
    assert(engine.push(f).empty());

    lthm::Memory memory(tmp.filePath("test.sqlite"),2000,3000);
    auto observe=[&] {
        memory.observe(f.stamp,{{f.people[0].node,"2","room",{{"frame",f.id},{"capture_ms",f.stamp}}}});
    };
    observe();
    row["bones"]=QJsonArray{.30,.27,.39,.42,.4,.3,.55};
    row["resolved"]=true;
    auto stale=row;
    stale["stamp"]=999;
    memory.ingestShadow({stale});
    assert(memory.shadowSamples(1).empty());
    assert(write("fits",{row}));
    memory.ingestShadow(read("fits"));
    memory.ingestShadow(read("fits"));
    auto samples=memory.shadowSamples(1);
    assert(samples.size()==1 && !samples.front().contains("pose"));
    memory.edit({"create","test"});
    memory.edit({"link","1","1"});
    f.people[0].node="8"; f.id++; f.stamp=5000;
    observe();
    assert(memory.shadowPriors(5000).empty());
    memory.edit({"link","2","1"});
    auto priors=memory.shadowPriors(5000);
    assert(priors.size()==1 && memory.bones(1).empty());
    assert(priors.first().toObject()["bones"].toArray()[6].toDouble()==0);
    auto seeded=fit(priors);
    assert(!seeded["depth"].toBool() && seeded["transferred"].toInt()==4);
    memory.edit({"unlink","2"});
    f.id++; f.stamp+=100;
    observe();
    assert(memory.shadowPriors(f.stamp).empty());
    assert(fit()["transferred"].toInt()==0);
}
