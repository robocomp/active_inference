// wall_birth_support_test — the room's say in a birth (rc::wall_birth_support). A detection at the outline is explained by the room, except
// for a class that hangs flush on a wall: the wall is where that object belongs. Found live 12-29 (ncMirror2): a mirror's centroid 0.011 m
// inside the wall line had its evidence multiplied by 0.001; 4700 looks, no birth. Run: LANG=es_ES.UTF-8 ./wall_birth_support_test
#include <clocale>
#include <cmath>
#include <cstdio>
#include <vector>
#include "countable_wall_mount.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

int main()
{
    std::setlocale(LC_ALL, "");
    // the L-shaped room, counter-clockwise; the walls of interest: y = 3.5 (top) and the notch edge y = 0 for x in [1, 3]
    const std::vector<Eigen::Vector2f> room{{-3, 0}, {1, 0}, {1, -2}, {3, -2}, {3, 3.5f}, {-3, 3.5f}};
    const float reach = 0.25f;
    const auto old = [&](float d) { return d > 0.0f ? 1.0f - std::exp(-d * d / (2.0f * reach * reach)) : 0.0f; };
    const rc::WallMount none, mirror{0.92f, 0.03f, 0.02f, 0.0f, 0.03f, 0.02f}, hood{0.98f, 0.50f, 0.05f, 0.0f, 0.03f, 0.02f};
    const auto at = [&](float d, const rc::WallMount& m) { return rc::wall_birth_support(room, {0.9f, 3.5f - d}, reach, m); };

    for (const float d : {-0.10f, 0.011f, 0.10f, 0.30f, 1.5f}) CHECK(std::abs(at(d, none) - old(d)) < 1e-5f);   // not mounted: as before
    CHECK(rc::wall_birth_support({}, {0, 0}, reach, mirror) == 1.0f);                                            // no room model: it says nothing

    std::printf("mirror at the wall: %.3f (was %.4f)\n", at(0.011f, mirror), old(0.011f));
    CHECK(at(0.011f, mirror) > 0.5f);                  // it is where a mirror hangs
    CHECK(at(-0.011f, mirror) > 0.5f);                 // the same a centimetre behind the line: the line and the look have centimetres of error
    CHECK(at(-0.30f, mirror) < 1e-3f);                 // seen through the wall, in the next room
    for (const float d : {0.0f, 0.05f, 0.2f, 0.5f, 2.0f}) { CHECK(at(d, mirror) >= old(d) - 1e-6f); CHECK(at(d, mirror) <= 1.0f); }   // never less than an unmounted class
    CHECK(at(0.0f, hood) < 0.05f);                     // half a metre deep: its points stand off the wall, a detection ON the wall is the wall
    CHECK(rc::wall_birth_support(room, {0.99f, -0.5f}, reach, mirror) < 1.0f and rc::wall_birth_support(room, {0.99f, -0.5f}, reach, mirror) > 0.5f);   // the notch wall x = 1, just outside
    CHECK(rc::wall_birth_support(room, {0.0f, -1.0f}, reach, mirror) < 1e-6f);   // in the notch: outside the room, though inside its bounding box
    // the keep decision: P(occupied) x in-room >= 1/2. The mirror's centre 5 mm behind the line: its mass inside is the outer node's, 1/6
    const Eigen::Matrix2f P = 0.01f * 0.01f * Eigen::Matrix2f::Identity();
    const auto keep = [&](float in, float d, const rc::WallMount& m) { return rc::mounted_in_room(in, room, {0.9f, 3.5f - d}, P, m); };
    std::printf("mirror 5 mm behind the wall line: in room %.3f (was 0.167)\n", keep(1.0f / 6.0f, -0.005f, mirror));
    CHECK(keep(1.0f / 6.0f, -0.005f, mirror) > 0.5f);
    CHECK(keep(0.0f, -0.30f, mirror) < 1e-3f);                                             // in the next room: gone, as before
    CHECK(keep(1.0f / 6.0f, -0.005f, none) == 1.0f / 6.0f and keep(1.0f, 1.0f, none) == 1.0f);   // not mounted: exactly as before
    CHECK(keep(0.0f, -0.10f, hood) < 0.05f);                                               // a deep body centred behind the wall is not on it
    std::printf(bad ? "FAILED\n" : "PASS\n");
    return bad ? 1 : 0;
}
