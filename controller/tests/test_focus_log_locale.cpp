// Standalone: the focus log's writer survives LANG=es_ES.UTF-8 + setlocale(LC_ALL,"") (what Qt does at startup) and reads back with from_chars.
// Build + run (from the repo root):
//   g++ -std=c++23 -O2 -I/usr/include/eigen3 controller/tests/test_focus_log_locale.cpp -o /tmp/test_focus_log_locale
//   LANG=es_ES.UTF-8 LC_ALL=es_ES.UTF-8 /tmp/test_focus_log_locale
#include "../src/focus_log.h"
#include <charconv>
#include <clocale>
#include <cstdio>
#include <sstream>

static int fails = 0;
#define CHECK(c, ...) do { if (not (c)) { ++fails; std::printf("FAIL %s:%d %s  ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static double num(std::string_view s)
{
    double v = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    CHECK(r.ec == std::errc{} and r.ptr == s.data() + s.size(), "from_chars failed on '%.*s'", int(s.size()), s.data());
    return v;
}

int main()
{
    const char* loc = std::setlocale(LC_ALL, "");   // as Qt does; the harness must see the comma locale or it tests nothing
    std::printf("locale = %s, strtod(\"0.25\") = %g (comma locale => 0)\n", loc ? loc : "(null)", std::strtod("0.25", nullptr));
    using namespace rc::focus;
    const std::vector<ObjectOut> rows = {
        {101, "chair_1", 0.9375, 0.0123456789, 0.260417, 0.35, 1.5, -2.25, 0.8125, 0.4, true, false},
        {102, "sofa_2", 1.0, 9.2e-05, std::nan(""), 0.0, 0.125, 3.0e-3, std::nan(""), 1.0e-4, false, true},
        {103, "table_3", 0.5, 1e-9, 0.8125, 1.25, -0.5, 7.75, 0.0625, 2.5, false, false}};
    std::ostringstream os;
    os.imbue(std::locale::classic());
    write_header(os);
    write_rows(os, 1234567890123ULL, 4242, 1.234567, -2.5, 3.125e-3, -1.5707963267948966, rows, "2:go, now", "chair_1", 101);
    std::istringstream is(os.str());
    std::string line;
    std::getline(is, line);
    CHECK(line + "\n" == kLogHeader, "header");
    for (const auto& o : rows)
    {
        std::getline(is, line);
        std::vector<std::string_view> f;
        std::string_view sv = line;
        for (size_t p; (p = sv.find(',')) != std::string_view::npos; sv.remove_prefix(p + 1)) f.push_back(sv.substr(0, p));
        f.push_back(sv);
        CHECK(f.size() == 21, "fields %zu", f.size());
        if (f.size() != 21) continue;
        CHECK(num(f[0]) == 1234567890123.0 and num(f[1]) == 4242.0, "stamp,cycle");
        CHECK(num(f[2]) == 1.234567 and num(f[3]) == -2.5 and num(f[4]) == 3.125e-3 and num(f[5]) == -1.5707963267948966, "pose");
        CHECK(num(f[6]) == double(o.node_id) and f[7] == o.name, "id/name");
        CHECK(num(f[8]) == o.p_exist and num(f[9]) == o.pos_var_m2 and num(f[11]) == o.s_peak_m, "values");
        if (std::isnan(o.r_touch)) CHECK(std::isnan(num(f[10])), "nan r"); else CHECK(num(f[10]) == o.r_touch, "r");
        CHECK(num(f[12]) == (o.path_focus ? 1 : 0) and num(f[13]) == (o.target_focus ? 1 : 0), "flags");
        auto eq = [](double a, double b) { return (std::isnan(a) and std::isnan(b)) or a == b; };
        CHECK(eq(num(f[14]), o.q_zone) and eq(num(f[15]), o.s_enter_m) and eq(num(f[16]), o.cx) and eq(num(f[17]), o.cy), "zone/centre");
        CHECK(f[18] == "2:go_ now" and f[19] == "chair_1" and num(f[20]) == 101.0, "plan fields");
        CHECK(line.find("1,2") == std::string::npos, "no comma decimals");
    }
    std::printf("%s\n", fails ? "FAILED" : "OK: 3 rows round-trip under the comma locale (incl. 9.2e-05 and nan)");
    return fails != 0;
}
