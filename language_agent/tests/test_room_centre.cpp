// room_centre.h: the centre of a room from its outline, and the STATE line the planner reads it from.
// Build+run: tests/run_tests.sh
#include "../src/room_centre.h"
#include <cassert>
#include <cmath>
#include <print>
#include <vector>

using namespace rc::chat;

static bool near(float a, float b) { return std::abs(a - b) < 1e-3f; }

int main()
{
    int checks = 0;

    // A 4 x 6 rectangle whose frame origin is NOT its centre: the centre is the middle, not (0, 0).
    const std::vector<P2> rect{{1.f, -1.f}, {5.f, -1.f}, {5.f, 5.f}, {1.f, 5.f}};
    const auto c = room_centre(rect);
    assert(c.has_value()); ++checks;
    assert(near(c->x, 3.f) and near(c->y, 2.f)); ++checks;
    assert(near(c->size_x, 4.f) and near(c->size_y, 6.f)); ++checks;

    // Vertex order does not matter (clockwise gives the same centre).
    const std::vector<P2> cw{{1.f, 5.f}, {5.f, 5.f}, {5.f, -1.f}, {1.f, -1.f}};
    const auto c2 = room_centre(cw);
    assert(c2.has_value() and near(c2->x, 3.f) and near(c2->y, 2.f)); ++checks;

    // Extra vertices along one wall (a box cover's seams) do not pull the centre: the vertex mean would.
    const std::vector<P2> seams{{0.f, 0.f}, {1.f, 0.f}, {2.f, 0.f}, {3.f, 0.f}, {4.f, 0.f}, {4.f, 2.f}, {0.f, 2.f}};
    const auto c3 = room_centre(seams);
    assert(c3.has_value() and near(c3->x, 2.f) and near(c3->y, 1.f)); ++checks;

    // An L-shaped room: its area centroid (9.5/7, 9.5/7) ~ (1.36, 1.36) lies outside it, in the missing corner. The centre must be a
    // place the robot can stand, so it moves into the room along the row y = 9.5/7: the inside span there is x in [0, 1].
    const std::vector<P2> ell{{0.f, 0.f}, {4.f, 0.f}, {4.f, 1.f}, {1.f, 1.f}, {1.f, 4.f}, {0.f, 4.f}};
    const auto c4 = room_centre(ell);
    assert(c4.has_value()); ++checks;
    assert(point_in_polygon({c4->x, c4->y}, ell)); ++checks;
    assert(near(c4->x, 0.5f) and near(c4->y, 9.5f / 7.f)); ++checks;

    // No outline, or one with no area: no centre to offer.
    assert(not room_centre(std::vector<P2>{}).has_value()); ++checks;
    assert(not room_centre(std::vector<P2>{{0.f, 0.f}, {1.f, 1.f}}).has_value()); ++checks;
    assert(not room_centre(std::vector<P2>{{0.f, 0.f}, {1.f, 0.f}, {2.f, 0.f}}).has_value()); ++checks;

    // The STATE line: a pose the planner can copy into `go_to pose:...` as it stands.
    assert(room_centre_line("room_1", *c) == "centre of room_1: pose:room_1(3.00, 2.00), the room is about 4.0 x 6.0 m");
    ++checks;

    std::println("room_centre: {} checks passed", checks);
}
