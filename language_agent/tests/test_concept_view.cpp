#include <limits>
#include "../src/concept_view.h"

#include <cstdio>
#include <cstdlib>

using namespace rc::chat::concept_view;

static int fails = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void test_classify_view()
{
    CHECK(classify_view(2.0, 2.0, 2.05) == CellView::seen);
    CHECK(classify_view(1.2, 4.9, 5.0) == CellView::hidden);     // the sofa back in front of a cell 5 m away
    CHECK(classify_view(7.0, 4.9, 5.0) == CellView::through);    // the kitchen seen past it
    CHECK(classify_view(5.12, 4.9, 5.0) == CellView::seen);      // within 2 sigma at 5 m (0.165 m)
    CHECK(classify_view(0.0, 1.0, 1.1) == CellView::unknown);
    CHECK(classify_view(std::numeric_limits<double>::quiet_NaN(), 1.0, 1.1) == CellView::unknown);
}

int main()
{
    test_classify_view();
    const PinholeCamera cam{1280, 720, 640.0, 640.0};
    // A 1 m cube centred 4 m ahead: x,z in +-0.5, y 3.5..4.5 -> in front, centred.
    std::vector<std::array<double, 3>> box;
    for (double x : {-0.5, 0.5}) for (double y : {3.5, 4.5}) for (double z : {-0.5, 0.5}) box.push_back({x, y, z});
    const auto r = crop_of_corners(box, cam);
    CHECK(r.has_value());
    if (r)
    {
        CHECK(r->x > 0 and r->y > 0 and r->x + r->w < cam.w and r->y + r->h < cam.h);
        // centred horizontally and vertically (within a pixel of rounding)
        CHECK(std::abs((r->x + r->w / 2.0) - 640.0) <= 1.5);
        CHECK(std::abs((r->y + r->h / 2.0) - 360.0) <= 1.5);
        // the unclipped box spans 640*(0.5/3.5)*2 .. 640*(0.5/4.5)*2 ; grown 20 % each side the crop is wider than 1.4x it
        const double near_w = 2 * 640.0 * 0.5 / 3.5;
        CHECK(r->w > 1.3 * near_w and r->w < 1.5 * near_w + 4);
    }
    // behind the lens: nothing projects
    std::vector<std::array<double, 3>> behind{{0, -2, 0}, {0.5, -3, 0.2}};
    CHECK(not crop_of_corners(behind, cam).has_value());
    // far to the side: the grown rectangle misses the image
    std::vector<std::array<double, 3>> side{{20, 2, 0}, {21, 2, 0.5}};
    CHECK(not crop_of_corners(side, cam).has_value());
    // straddling the left edge: clipped to x=0
    std::vector<std::array<double, 3>> edge{{-5, 4, 0}, {-2, 4, 0.3}};
    const auto e = crop_of_corners(edge, cam);
    CHECK(e.has_value() and e->x == 0);
    // a corner behind the lens is ignored, the others still crop
    auto mixed = box; mixed.push_back({0, -1, 0});
    CHECK(crop_of_corners(mixed, cam) == r);
    CHECK(not crop_of_corners(box, PinholeCamera{0, 0, 1, 1}).has_value());

    // Regression (live 2026-12-19, sofa read as "bathtub"): a box close to the lens, one face a few cm in front of it. The old
    // code projected that face (u = fx*x/0.02, thousands of px) and the rect became the full frame. Clipped at the near plane it
    // is the visible part only, and still a proper sub-rectangle.
    const auto boxy = [](double y0, double y1, double hx = 0.6, double hz = 0.4) {
        std::vector<std::array<double, 3>> b;
        for (double x : {-hx, hx}) for (double y : {y0, y1}) for (double z : {-hz, hz}) b.push_back({x, y, z});
        return b;
    };
    const auto close = crop_of_corners(boxy(0.02, 1.5, 0.1, 0.1), cam);
    CHECK(close.has_value());
    if (close) CHECK(close->w < cam.w and close->h < cam.h);
    // partly behind the camera: only the visible part counts. Same rect as a box that starts exactly at the near plane.
    const auto part = crop_of_corners(boxy(-1.0, 2.0), cam);
    const auto atnear = crop_of_corners(boxy(kNearPlane, 2.0), cam);
    CHECK(part.has_value() and atnear.has_value() and *part == *atnear);
    // the far face (y=2) is the narrowest: the visible part is bounded by the near-plane cut, not by the behind-camera corners
    // (those would otherwise flip sign and span the frame)
    // entirely behind the camera: no rect
    CHECK(not crop_of_corners(boxy(-3.0, -1.0), cam).has_value());
    // entirely in front, centred straight ahead: centred rect, not the full frame
    const auto ahead = crop_of_corners(boxy(3.0, 4.0), cam);
    CHECK(ahead.has_value() and ahead->w < cam.w / 2 and std::abs((ahead->x + ahead->w / 2.0) - 640.0) <= 1.5);
    // clip_at_near keeps in-front corners and adds the 4 edge crossings of a straddling box
    CHECK(clip_at_near(boxy(-1.0, 2.0)).size() == 8);   // 4 far corners + 4 crossings


    CHECK(normalize_label("TV") == "monitor");
    CHECK(normalize_label(" Dining Table ") == "table");
    CHECK(normalize_label("range hood") == "hood");
    CHECK(normalize_label("Sofa") == "sofa");

    const std::string toml =
        "[Other]\naccepted_labels = [\"nope\"]\n[Yolo]\nmodel = \"m\"\n"
        "accepted_labels = [\"table\", \"tv\", \"sofa\", \"cube shelf\", \"monitor\"]   # \"ignored\"\n[Semantic]\naccepted_labels = [\"mirror\"]\n";
    const auto labels = parse_accepted_labels(toml);
    CHECK((labels == std::vector<std::string>{"cube shelf", "monitor", "sofa", "table"}));
    CHECK(parse_accepted_labels("[Yolo]\nmodel = 1\n").empty());

    const auto p = vlm_prompt({"sofa", "chair"}, true);
    CHECK(p.contains("sofa, chair") and p.contains("fills most of the image") and p.contains("\"label\""));
    CHECK(not vlm_prompt({"sofa"}, false).contains("fills most of the image"));

    CHECK(p.contains("\"none\"") and p.contains("no single object"));

    {   // the validation drawing: the box's 12 edges, cut at the near plane
        const PinholeCamera cam{640, 480, 500.0, 500.0};
        std::vector<std::array<double, 3>> box;
        for (const double x : {-0.5, 0.5}) for (const double y : {2.0, 3.0}) for (const double z : {-0.5, 0.5}) box.push_back({x, y, z});
        const auto e = box_edges(box, cam);
        CHECK(e.size() == 12);
        double u0 = 1e9, u1 = -1e9;
        for (const auto& s : e) for (const auto& q : s) { u0 = std::min(u0, q[0]); u1 = std::max(u1, q[0]); }
        CHECK(std::abs(u0 - (320 - 125)) < 1e-9 and std::abs(u1 - (320 + 125)) < 1e-9);   // the near face is the widest
        for (auto& c : box) c[1] -= 2.5;                       // the camera is inside: the 4 back edges and 4 cut ones are left
        CHECK(box_edges(box, cam).size() == 8);
        for (const auto& s : box_edges(box, cam)) for (const auto& q : s) CHECK(std::isfinite(q[0]) and std::isfinite(q[1]));
        for (auto& c : box) c[1] -= 2.0;
        CHECK(box_edges(box, cam).empty() and box_edges({}, cam).empty());
    }

    CHECK(slug("Potted  Plant") == "potted_plant" and slug("sofa") == "sofa" and slug("tv2") == "tv");
    const std::vector<std::string> vocab{"cube shelf", "monitor", "potted plant", "sofa", "table", "Chair"};
    CHECK((usable_labels(vocab, {"table"}) == std::vector<std::string>{"cube shelf", "monitor", "potted plant", "sofa"}));
    CHECK((usable_labels(vocab, {"table", "cube_shelf"}) == std::vector<std::string>{"monitor", "potted plant", "sofa"}));   // manifests are named by the slug
    CHECK(usable_labels({"tv2", "a  b", " a", "t-shirt"}, {}).empty());   // the label must be readable back from the slug
    CHECK(usable_labels({"table"}, {"table"}).empty());
    CHECK(usable_labels({}, {}).empty());

    CHECK(extract_json_object("Sure:\n```json\n{\"label\": \"sofa\"}\n```") == "{\"label\": \"sofa\"}");
    CHECK(extract_json_object("no json").empty());
    CHECK(last_line("log line\n{\"status\":\"ok\"}\n\n") == "{\"status\":\"ok\"}");
    CHECK(last_line("").empty());

    if (fails == 0) std::puts("test_concept_view: all ok");
    return fails == 0 ? 0 : 1;
}
