// The box of the unexplained object: the detector's mask around the cluster, not the few cells the wall model left over.
#include "../src/concept_box.h"
#include <cstdio>
#include <cstdlib>
using namespace rc::chat;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

static bool near(float a, float b, float tol) { return std::abs(a - b) <= tol; }

int main()
{
    // live 12-29: a plant in a corner, 0.5 m across and 1 m high; its two cells nearest the room are what is left unexplained
    const float cell = 0.05f;
    const std::vector<std::array<float, 3>> cells{{3.04f, 3.09f, 0.975f}, {3.09f, 3.09f, 1.0f}};
    ResidualObs o; o.id = 5; o.name = "residual_5"; o.room_name = "room_3"; o.x = 3.065f; o.y = 3.09f; o.w = 0.10f; o.d = 0.05f; o.h = 1.0f; o.z = 0.5f;
    std::vector<Eigen::Vector3f> plant, wall, chair;
    for (float x = 2.82f; x <= 3.31f; x += 0.02f)
        for (float y = 3.08f; y <= 3.40f; y += 0.02f)
            for (float z = 0.02f; z <= 1.0f; z += 0.07f) plant.push_back({x, y, z});
    for (float x = 2.8f; x <= 3.3f; x += 0.02f) wall.push_back({x, 4.6f, 0.9f});       // the mask's rim, on what lies far behind
    for (float x = 1.5f; x <= 2.0f; x += 0.02f) chair.push_back({x, 3.0f, 0.4f});
    std::vector<Eigen::Vector3f> rim = plant; rim.insert(rim.end(), wall.begin(), wall.end());
    rim.push_back(Eigen::Vector3f::Constant(std::numeric_limits<float>::quiet_NaN()));

    const auto b = object_box(o, cells, cell, std::vector<LabelledPoints>{{"chair", 0.9f, chair}, {"Potted Plant", 0.9f, rim}}, "potted plant");
    CHECK(b.has_value());
    CHECK(near(b->x, 3.065f, 0.05f) and near(b->y, 3.24f, 0.05f) and near(b->z, 0.5f, 0.05f));
    CHECK(near(std::max(b->w, b->d), 0.5f, 0.1f) and near(std::min(b->w, b->d), 0.34f, 0.1f) and near(b->h, 0.97f, 0.05f));   // the wall behind is not in it
    CHECK(b->id == 5 and b->name == "residual_5" and b->room_name == "room_3");

    // more of the mask on the background than on the thing: what is joined to the cluster counts, not what is bigger
    std::vector<Eigen::Vector3f> thin(plant.begin(), plant.begin() + 60);
    for (int k = 0; k < 20; ++k) thin.insert(thin.end(), wall.begin(), wall.end());
    const auto n = object_box(o, cells, cell, std::vector<LabelledPoints>{{"potted plant", 0.9f, thin}}, "potted plant");
    CHECK(not n or n->y < 4.0f);
    // the same with the cluster's cells inside the thing
    std::vector<Eigen::Vector3f> both = plant;
    for (int k = 0; k < 400; ++k) both.insert(both.end(), wall.begin(), wall.end());
    const auto g = object_box(o, cells, cell, std::vector<LabelledPoints>{{"potted plant", 0.9f, both}}, "potted plant");
    CHECK(g.has_value() and near(g->y, 3.24f, 0.05f));

    // no mask of that name on the cluster: the caller keeps the cluster's own box
    CHECK(not object_box(o, cells, cell, std::vector<LabelledPoints>{{"potted plant", 0.9f, chair}}, "potted plant"));
    CHECK(not object_box(o, cells, cell, std::vector<LabelledPoints>{{"chair", 0.9f, plant}}, "potted plant"));
    CHECK(not object_box(o, {}, cell, std::vector<LabelledPoints>{{"potted plant", 0.9f, plant}}, "potted plant"));
    CHECK(not object_box(o, cells, cell, {}, "potted plant"));

    // two plants: the one on the cluster, though the other is surer
    std::vector<Eigen::Vector3f> other = plant; for (auto& p : other) p.x() -= 2.0f;
    const auto t = object_box(o, cells, cell, std::vector<LabelledPoints>{{"potted plant", 0.99f, other}, {"potted plant", 0.5f, plant}}, "potted plant");
    CHECK(t.has_value() and near(t->x, 3.065f, 0.05f));
    // a mirror flat on its wall, named by the developer: no cluster, and a box that hangs
    std::vector<Eigen::Vector3f> mirror;
    for (float x = 1.0f; x <= 1.8f; x += 0.01f) for (float z = 1.05f; z <= 1.95f; z += 0.05f) mirror.push_back({x, 3.02f, z});
    const auto m = seen_box(std::vector<LabelledPoints>{{"towel", 0.9f, plant}, {"mirror", 0.57f, mirror}}, "mirror", cell);
    CHECK(m.has_value() and near(m->x, 1.4f, 0.05f) and near(m->w, 0.85f, 0.06f) and near(m->d, 0.05f, 0.01f) and near(m->z, 1.5f, 0.05f) and near(m->h, 0.9f, 0.06f));
    CHECK(m->id == 0);
    CHECK(not seen_box(std::vector<LabelledPoints>{{"towel", 0.9f, plant}}, "mirror", cell));
    CHECK(not seen_box(std::vector<LabelledPoints>{{"mirror", 0.9f, mirror}}, "mirror", 0.f));   // no grid read yet
    std::printf("test_concept_box: all passed\n");
}
