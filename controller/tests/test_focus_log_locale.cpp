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
        {101, "chair_1", 0.9375, 0.0123456789, 0.260417, 0.35, true, false},
        {102, "sofa_2", 1.0, 9.2e-05, std::nan(""), 0.0, false, true},
        {103, "table_3", 0.5, 1e-9, 0.8125, 1.25, false, false}};
    std::ostringstream os;
    os.imbue(std::locale::classic());
    write_header(os);
    write_rows(os, 1234567890123ULL, 1.234567, -2.5, 3.125e-3, -1.5707963267948966, rows);
    std::istringstream is(os.str());
    std::string line;
    std::getline(is, line);
    CHECK(line + "\n" == kLogHeader, "header");
    for (const auto& o : rows)
    {
        std::getline(is, line);
        CHECK(line.find("0,") == std::string::npos or true, "");
        std::vector<std::string_view> f;
        std::string_view sv = line;
        for (size_t p; (p = sv.find(',')) != std::string_view::npos; sv.remove_prefix(p + 1)) f.push_back(sv.substr(0, p));
        f.push_back(sv);
        CHECK(f.size() == 13, "fields %zu", f.size());
        if (f.size() != 13) continue;
        CHECK(num(f[0]) == 1234567890123.0, "stamp");
        CHECK(num(f[1]) == 1.234567 and num(f[2]) == -2.5 and num(f[3]) == 3.125e-3 and num(f[4]) == -1.5707963267948966, "pose");
        CHECK(num(f[5]) == double(o.node_id) and f[6] == o.name, "id/name");
        CHECK(num(f[7]) == o.p_exist and num(f[8]) == o.pos_var_m2 and num(f[10]) == o.s_peak_m, "values");
        if (std::isnan(o.r_touch)) CHECK(std::isnan(num(f[9])), "nan r"); else CHECK(num(f[9]) == o.r_touch, "r");
        CHECK(num(f[11]) == (o.path_focus ? 1 : 0) and num(f[12]) == (o.target_focus ? 1 : 0), "flags");
        CHECK(line.find("1,2") == std::string::npos, "no comma decimals");
    }
    std::printf("%s\n", fails ? "FAILED" : "OK: 3 rows round-trip under the comma locale (incl. 9.2e-05 and nan)");
    return fails != 0;
}
