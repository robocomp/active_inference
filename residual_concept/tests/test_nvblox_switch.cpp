// The switch ResidualConcept.UseNvblox: which program runs as residual_concept. Built and run by run_tests.sh.
#include "nvblox_switch.h"

#include <fstream>
#include <print>

namespace fs = std::filesystem;

int main(int, char** argv)
{
    const fs::path root = argv[1];
    fs::create_directories(root / "residual_concept/bin");
    fs::create_directories(root / "residual_nvblox/bin");
    fs::create_directories(root / "residual_nvblox/as_residual");
    fs::create_directories(root / "residual_nvblox/etc");
    std::ofstream(root / "residual_nvblox/etc/config_webots.toml") << "\n";
    fs::create_symlink("../bin/residual_nvblox", root / "residual_nvblox/as_residual/residual_concept");
    const fs::path exe = root / "residual_concept/bin/residual_concept", config = "etc/config_webots.toml";
    int failures = 0;
    const auto check = [&](bool ok, const char* what) { std::println("  {} {}", ok ? "ok  " : "FAIL", what); failures += not ok; };

    check(not rc::residual::nvblox_program(exe, config).has_value(), "nvblox not built: no program, so residual_concept goes on itself");
    std::ofstream(root / "residual_nvblox/bin/residual_nvblox") << "#!/bin/sh\n";
    check(not rc::residual::nvblox_program(exe, config).has_value(), "nvblox file not executable: no program");
    fs::permissions(root / "residual_nvblox/bin/residual_nvblox", fs::perms::owner_all);
    const auto p = rc::residual::nvblox_program(exe, config);
    check(p.has_value() and p->program.filename() == "residual_concept", "nvblox built: it runs under the name residual_concept");
    check(p.has_value() and p->config == root / "residual_nvblox/etc/config_webots.toml", "with its own settings file");
    check(not rc::residual::nvblox_program(exe, "etc/none.toml").has_value(), "settings file missing: no program");
    check(rc::residual::loads("/bin/true"), "a program whose libraries are all there loads");
    check(not rc::residual::loads(root / "residual_nvblox/bin/residual_nvblox"), "a file that is no program does not load");
    return failures;
}
