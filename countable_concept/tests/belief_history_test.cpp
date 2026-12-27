// belief_history_test - common/ask/belief_history.h: history counted per VIEW, not per frame. Run: ./belief_history_test
#include <cmath>
#include <cstdio>
#include "../../common/ask/belief_history.h"

using rc::ask::BeliefHistory, rc::ask::Estimate;
static int fails = 0;
#define CHECK(n, c) do { const bool ok = (c); std::printf("%s %s\n", ok ? "PASS" : "FAIL", n); if (not ok) ++fails; } while (0)
static Estimate est(float w, float yaw = 0.f) { return {w, 0.9f, 0.85f, 1.f, 2.f, yaw}; }
static bool near(float a, float b) { return std::abs(a - b) < 1e-4f; }

int main()
{
    { BeliefHistory h;
      CHECK("never seen: no views, rate 1/2", h.views() == 0.f and near(h.unexplained_rate(), 0.5f));
      h.look(1.f, est(1.f));
      CHECK("one view: wandering unknown, not zero", near(h.views(), 1.f) and std::isnan(h.wander_sd()[rc::ask::kW])); }
    { BeliefHistory h; h.look(1.f, est(1.f));
      for (int i = 0; i < 40; ++i) { h.merged_birth(); h.look(0.f, est(1.f)); }
      CHECK("parked: 40 births from one view count once", near(h.unexplained(), 1.f) and near(h.views(), 1.f));
      h.look(1.f, est(1.f));
      CHECK("... and the next view starts explained", near(h.unexplained(), 1.f) and near(h.views(), 2.f));
      h.merged_birth();
      CHECK("... until a birth from there", near(h.unexplained(), 2.f)); }
    { BeliefHistory h; h.look(1.f, est(1.f)); h.look(1.f, est(1.6f));
      CHECK("widths 1.0 and 1.6 from two views: sd 0.3", near(h.wander_sd()[rc::ask::kW], 0.3f)); }
    { BeliefHistory h; h.look(1.f, est(3.f));                       // converging while parked: only what the view ended with counts
      for (float w : {2.f, 1.5f, 1.f}) h.look(0.f, est(w));
      h.look(1.f, est(1.f));
      CHECK("convergence within one view is not wandering", near(h.wander_sd()[rc::ask::kW], 0.f)); }
    { BeliefHistory a, b; a.look(1.f, est(1.f)); b.look(1.f, est(1.f));
      a.look(1.f, est(1.f)); for (int i = 0; i < 10; ++i) b.look(0.1f, est(1.f));
      CHECK("ten tenths of a view are one view", near(a.views(), b.views())); }
    { BeliefHistory h; h.look(1.f, est(1.f)); h.look(1.f, est(1.6f)); h.merged_birth(); h.moved(); h.look(1.f, est(1.6f));
      CHECK("moved: wandering restarts, counts stay", std::isnan(h.wander_sd()[rc::ask::kW]) and near(h.unexplained(), 1.f) and h.views() >= 2.f); }
    { BeliefHistory a, b, c;
      a.look(1.f, est(1.f)); a.merged_birth(); a.look(1.f, est(1.f)); a.merged_birth(); a.look(1.f, est(1.f));
      b.look(1.f, est(1.1f)); c.look(1.f, est(1.2f));
      b.absorb(a); c.absorb(b);
      CHECK("two merges in a row: the history is inherited", near(c.views(), a.views()) and near(c.unexplained(), 2.f));
      BeliefHistory d = a; d.absorb(a);
      CHECK("the same views are not counted twice", near(d.views(), a.views()) and near(d.unexplained(), a.unexplained())); }
    { const float pi = 3.14159265f; BeliefHistory h; h.look(1.f, est(1.f, pi - 0.01f)); h.look(1.f, est(1.f, -pi + 0.01f));
      CHECK("yaw across +-pi: sd 0.01", near(h.wander_sd()[rc::ask::kYaw], 0.01f)); }
    std::printf(fails ? "FAILURES (%d failing)\n" : "ALL PASS\n", fails);
    return fails ? 1 : 0;
}
