// Consume the single-avatar stream produced by replay_shadow.py on stdin.
#include "shadow_engine.h"
#include <QJsonDocument>
#include <cstdio>

using namespace rc::shadow;

int main()
{
    Engine engine({});
    auto print = [](const QJsonArray &rows) {
        for (auto r : rows) puts(QJsonDocument(r.toObject()).toJson(QJsonDocument::Compact));
    };
    qint64 last = 0;
    int id[2];
    while (fread(id, sizeof(int), 2, stdin) == 2) {
        Frame f;
        f.stamp = 1000 + id[0]*100000 + 100*id[1];
        if (last && f.stamp-last > 2000) print(engine.flush(last+300));
        last = f.stamp;
        f.id = id[0]*400 + id[1];
        f.room.translation().z() = 1;
        Person p;
        p.node = QString::number(id[0]);
        p.transformed = true;
        p.descriptor.resize(384);
        auto readFloats = [](float *dst, size_t count) {
            return fread(dst, sizeof(float), count, stdin) == count;
        };
        if (!readFloats(p.camera.data(),54) || !readFloats(p.confidence.data(),18) ||
            !readFloats(p.descriptor.data(),384)) return 1;
        p.baseline.setConstant(NAN);
        auto d = std::make_shared<Depth>(Depth{640,384,438.9f,438.9f,f.stamp,std::vector<float>(640*384)});
        if (!readFloats(d->z.data(),d->z.size())) return 1;
        f.depth = d;
        f.people.push_back(std::move(p));
        print(engine.push(std::move(f)));
    }
    print(engine.flush(last+300));
}
