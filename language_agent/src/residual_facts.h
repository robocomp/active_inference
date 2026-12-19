#pragma once
// Graph -> ResidualObs: the "residual_*" obstacle nodes residual_concept publishes. Main thread only.
#include <dsr/api/dsr_api.h>
#include <dsr/api/dsr_inner_eigen_api.h>

#include <vector>

#include "residual_watch.h"

namespace rc::chat
{
[[nodiscard]] std::vector<ResidualObs> read_residuals(DSR::DSRGraph& G, DSR::InnerEigenAPI& inner);
}
