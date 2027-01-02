// ResidualConcept.UseNvblox: residual_concept hands over to residual_nvblox at start. Every launcher starts
// residual_concept/bin/residual_concept, so this one setting decides for all of them. The process keeps its pid and its name.
#pragma once

#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <print>
#include <string>

#include <ConfigLoader/ConfigLoader.h>

namespace rc::residual
{

struct NvbloxProgram { std::filesystem::path program, config; };

/// residual_nvblox beside the folder of `exe` (<root>/residual_concept/bin/residual_concept), started through a link named
/// residual_concept so that the process has that name; nullopt when it is not built or has no settings file.
[[nodiscard]] inline std::optional<NvbloxProgram> nvblox_program(const std::filesystem::path& exe, const std::filesystem::path& config)
{
    const auto folder = exe.parent_path().parent_path().parent_path() / "residual_nvblox";
    const NvbloxProgram p{folder / "as_residual" / "residual_concept", folder / config};
    std::error_code ec;
    if (not std::filesystem::is_regular_file(p.program, ec) or ::access(p.program.c_str(), X_OK) != 0 or
        not std::filesystem::is_regular_file(p.config, ec))
        return std::nullopt;
    return p;
}

/// Every library and symbol the program needs is found. Once it replaced this process there is no way back.
[[nodiscard]] inline bool loads(const std::filesystem::path& program)
{
    return std::system(("out=$(ldd -r '" + program.string() + "' 2>&1) && ! echo \"$out\" | grep -E 'not found|undefined symbol' >&2").c_str()) == 0;
}

/// Called once, before Qt, Ice and the graph. Returns only when residual_concept itself must run.
inline void hand_over_to_nvblox(const std::string& config_file)
{
    ConfigLoader config;
    config.load(config_file);
    bool use_nvblox = true;                                // the settings file may be an older one without these two keys
    std::string nvblox_config = "etc/config_webots.toml";
    rc::ConfigLoaderUtils::load_optional(config, "ResidualConcept.UseNvblox", use_nvblox);
    rc::ConfigLoaderUtils::load_optional(config, "ResidualConcept.NvbloxConfig", nvblox_config);
    if (not use_nvblox)
    {
        std::println("residual_concept: UseNvblox = false, this program makes the map");
        return;
    }
    std::error_code ec;
    const auto exe = std::filesystem::canonical("/proc/self/exe", ec);
    const auto p = nvblox_program(exe, nvblox_config);
    if (not p.has_value())
    {
        std::println(stderr, "★★ residual_concept: UseNvblox = true but residual_nvblox is not built beside {} — this program makes the map", exe.string());
        return;
    }
    if (not loads(p->program))
    {
        std::println(stderr, "★★ residual_concept: UseNvblox = true but {} does not load (above: what it misses) — build it again; this program makes the map", p->program.string());
        return;
    }
    std::println("residual_concept: UseNvblox = true, handing over to residual_nvblox with {}", p->config.string());
    std::fflush(nullptr);
    std::string program = p->program.string(), file = p->config.string();
    char* const argv[] = {program.data(), file.data(), nullptr};
    ::execv(program.c_str(), argv);
    std::println(stderr, "★★ residual_concept: residual_nvblox could not be started ({}) — this program makes the map", std::strerror(errno));
}

}   // namespace rc::residual
