/*
 * rt_write.h — the ONE shared, commented way to discard a timed RT write's result.
 *
 * Since cortex feat/rt-write-result, every timed RT write — insert_or_assign_edge_RT,
 * rewrite_edge_RT_since and insert_or_assign_edge_RT_identity(Node&, …) — returns
 * [[nodiscard]] WriteResult: Stored, StoredAsFixed, or TooOld (NOT stored: the history ring
 * is full of newer poses). A call site that ignores the value is a compiler warning, and a
 * call site that keeps going after TooOld acts as if a pose it never stored were in the
 * graph. Where the result genuinely cannot matter — the first write on a fresh edge (empty
 * ring, all timestamps 0), an untimestamped write on a single-host sole-writer edge whose
 * wall clock moves forward, or a best-effort secondary edge — consume it HERE, so the
 * discard is loud, documented, and spelled the same way in every agent instead of thirty
 * uncommented (void) casts. Say why next to the call.
 */

#pragma once

#include <dsr/api/dsr_rt_api.h>

namespace rc::rt
{

// Discard a timed RT write's result at a call site that has decided the outcome is
// uninteresting (the comment next to the call says why). Nothing else happens.
inline void discard(DSR::RT_API::WriteResult) {}

}  // namespace rc::rt
