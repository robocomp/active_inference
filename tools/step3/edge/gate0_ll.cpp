// gate0_ll.cpp — the log likelihood of gate0.py (loglik), same formula, compiled for speed. gate0_rerun.py --check compares the two particle by particle.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
namespace { inline double ndtr(double z) { return 0.5 * std::erfc(-z * M_SQRT1_2); } }
extern "C" void loglik(int N, const double* X, double ox0, double oy0, int K, const double* el, const double* T0, double ZO, double SR,
                       int G, const int* gstart, const int* gring, const double* pj, const double* po, const double* spo, const double* cpo,
                       const double* ro, const double* wt, const int* fstart, const double* fs, const double* fc, const double* fr, double* out)
{
    const double inf = std::numeric_limits<double>::infinity(), S2 = SR * std::sqrt(2.0);
    std::vector<double> lo(K), hi(K), sH(K);
    for (int i = 0; i < N; ++i)
    {
        const double* x = X + 9 * i;
        const double c = std::cos(x[4]), s = std::sin(x[4]), dx = ox0 - x[0], dy = oy0 - x[1];
        const double ox = c * dx + s * dy, oy = -s * dx + c * dy, hw = x[2] / 2, hd = x[3] / 2, ref = std::atan2(-ox, -oy);
        auto slab = [&](double sp, double cp, double& en, double& ex)
        {
            double ux = sp * c + cp * s, uy = cp * c - sp * s;
            if (std::abs(ux) < 1e-9) ux = 1e-9;
            if (std::abs(uy) < 1e-9) uy = 1e-9;
            const double ax = (-hw - ox) / ux, bx = (hw - ox) / ux, ay = (-hd - oy) / uy, by = (hd - oy) / uy;
            en = std::max(std::min(ax, bx), std::min(ay, by)); ex = std::min(std::max(ax, bx), std::max(ay, by));
        };
        double ll = 0;
        for (int k = 0; k < K; ++k)
        {
            sH[k] = (x[5] - ZO) / std::tan(el[k]);
            double bl = inf, bh = -inf, rl = 1, rh = 1;
            auto cand = [&](double px, double py)
            {
                double b = std::fmod(std::atan2(px, py) - ref + M_PI, 2 * M_PI); if (b < 0) b += 2 * M_PI; b -= M_PI;
                const double r = std::hypot(px, py);
                if (b < bl) { bl = b; rl = r; }
                if (b > bh) { bh = b; rh = r; }
            };
            for (int sx = -1; sx < 2; sx += 2) for (int sy = -1; sy < 2; sy += 2)
            { const double px = sx * hw - ox, py = sy * hd - oy, q = std::hypot(px, py); if (q >= sH[k] and q <= T0[k]) cand(px, py); }
            for (double R : {sH[k], T0[k]}) for (int sg = -1; sg < 2; sg += 2) for (int r2 = -1; r2 < 2; r2 += 2)
            {
                double px = sg * hw - ox, t = R * R - px * px;
                if (t >= 0) { const double py = r2 * std::sqrt(t); if (std::abs(py + oy) <= hd) cand(px, py); }
                double py = sg * hd - oy; t = R * R - py * py;
                if (t >= 0) { px = r2 * std::sqrt(t); if (std::abs(px + ox) <= hw) cand(px, py); }
            }
            lo[k] = bl + (ref - x[4]) - x[6] / rl; hi[k] = bh + (ref - x[4]) + x[7] / rh;
        }
        for (int g = 0; g < G; ++g)
        {
            const int k = gring[g]; const double A = lo[k], B = hi[k], is = 1.0 / (S2 * std::cos(el[k])); double L = 0;
            for (int j = gstart[g]; j < gstart[g + 1]; ++j)
            {
                if (not (pj[j] >= A and pj[j] <= B)) continue;
                double t = 0;
                if (po[j] >= A and po[j] <= B)
                {
                    double en, ex; slab(spo[j], cpo[j], en, ex); ex = std::min(ex, T0[k]);
                    if (ex > std::max(en, sH[k])) { const double z = (ro[j] - ex) * is; t = z > 9 ? 1.0 : z < -9 ? 0.0 : ndtr(z); }
                }
                L += wt[j] * (1 - t);
            }
            ll += std::log(std::max(L, 1e-300));
        }
        for (int k = 0; k < K; ++k)
        {
            double sr = 0, sc = 0; int n = 0;
            for (int j = fstart[k]; j < fstart[k + 1]; ++j)
            { double a, b; slab(fs[j], fc[j], a, b); a = std::max(a, sH[k]); b = std::min(b, T0[k]); if (b > a) { sr += fr[j] - a; sc += b - a; ++n; } }
            if (n == 0) { ll += -690.; continue; }
            const double res = sr / n - x[8], ch = std::max(sc / n, 1e-3), sg = SR * std::cos(el[k]) / std::sqrt(double(n));
            const double f = .5 * std::exp(-.5 * (res / sg) * (res / sg)) / (sg * std::sqrt(2 * M_PI)) + .5 * (ndtr(res / sg) - ndtr((res - ch) / sg)) / ch;
            ll += std::log(std::max(f, 1e-300));
        }
        out[i] = ll;
    }
}
