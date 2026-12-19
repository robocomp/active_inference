#pragma once
// Graph -> ResidualObs: the clusters of residual_concept's `residual` grid node (residual_grid.h builds them). Main thread only.
#include <dsr/api/dsr_api.h>
#include <dsr/api/dsr_inner_eigen_api.h>

#include <optional>
#include <vector>

#include "residual_grid.h"
#include "residual_watch.h"

namespace rc::chat
{
/// The reader owns what a read must remember: the id tracker, the last grid stamp and the current components. It lives in
/// ChatSession (one per agent), so ids persist across ticks.
class ResidualReader
{
public:
    /// One ResidualObs per component of the grid read now. nullopt when the grid's attribute stamp has not changed since the
    /// last read: nothing new to learn, and ResidualWatch's "two consecutive updates" must be two distinct grid stamps.
    [[nodiscard]] std::optional<std::vector<ResidualObs>> read_residuals(DSR::DSRGraph& G, DSR::InnerEigenAPI& inner);
    /// Components of the last read (room frame): "residual gone" asks these.
    [[nodiscard]] const std::vector<residual_grid::Component>& components() const { return components_; }

private:
    residual_grid::Tracker tracker_;
    std::vector<residual_grid::Component> components_;
    std::vector<ResidualObs> obs_;
    std::uint64_t stamp_ = 0;
};
}
