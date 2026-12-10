/*
 * cardinality.h — the [prior.cardinality] block of a <concept>.concept.toml (VO1; review 2026-12-10 item 6).
 *
 *   [prior.cardinality]
 *   rate   = 4.0    # λ: the class's per-room count N is zero-truncated Poisson(λ), P(N = k | N >= 1) ∝ λ^k / k!
 *   source = "…"    # MANDATORY: where the number comes from, or "uncited convention: …"
 *
 * CLASS knowledge, never a Webots world. It replaces the old SingletonInhibition weight (a constant nat penalty per stronger
 * sibling, at any distance). Given m other, distinct objects of the class already in the room, the odds that this one is a
 * further one are P(N = m+1) / P(N = m) = λ / (m+1): a hood (λ << 1) is strongly one per kitchen, a chair (λ ~ 4) is not
 * penalised until the count passes λ. toml++ parses numbers locale-independently.
 */
#pragma once

#include <cmath>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>

#include "manifest_toml.h"

namespace rc::manifest {

struct Cardinality
{
    float rate = 0.0f;
    std::string source;
};

// Absent block ⇒ nullopt (the class declares no cardinality prior: no term). Malformed ⇒ throws, naming the file and the fault.
inline std::optional<Cardinality> cardinality(const std::string& path)
{
    const toml::table m = parse_manifest(path);
    if (not m.at_path("prior.cardinality")) return std::nullopt;
    const auto v = m.at_path("prior.cardinality.rate").value<double>();
    if (not v or not std::isfinite(*v) or not (*v > 0.0))
        throw std::runtime_error(std::format("{}: [prior.cardinality].rate is missing or not a finite positive number", path));
    Cardinality c{static_cast<float>(*v), {}};
    const auto src = m.at_path("prior.cardinality.source").value<std::string>();
    if (not src or src->find_first_not_of(" \t") == std::string::npos)
        throw std::runtime_error(std::format("{}: [prior.cardinality] needs its source (a non-blank string, or \"uncited convention: …\")", path));
    c.source = *src;
    return c;
}

}  // namespace rc::manifest
