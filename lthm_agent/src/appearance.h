#pragma once
#include <QJsonArray>
#include <QJsonObject>
#include <array>
#include <cmath>
#include <numeric>
#include <optional>

namespace lthm
{
using Descriptor = std::array<float,384>;
using Regions = std::array<std::array<float,64>,3>;
inline int coverage(const Regions& regions)
{
    int mask=0;
    for (int i=0;i<3;++i)
    {
        const auto& h=regions[i];
        if (std::abs(std::inner_product(h.begin(),h.end(),h.begin(),0.)-1)<.01)
            mask |= 1<<i;
    }
    return mask;
}

struct View
{
    qint64 id, stamp;
    double quality;
    Descriptor embedding;
    Regions regions{};
};

inline double cosine(const Descriptor& a, const Descriptor& b)
{
    return std::inner_product(a.begin(),a.end(),b.begin(),0.);
}

inline std::optional<View> viewFromObservation(qint64 ms, const QJsonObject& metrics)
{
    const auto values = metrics["dinov3"].toArray();
    View v{0,ms,metrics["view_quality"].toDouble(),{}};
    if (values.size()!=384 || !(v.quality>=.45 && v.quality<=1)) return {};
    for (int i=0;i<384;++i)
    {
        if (!values[i].isDouble()) return {};
        v.embedding[i] = values[i].toDouble();
    }
    const double norm = std::sqrt(cosine(v.embedding,v.embedding));
    if (!(norm>.99 && norm<1.01)) return {};
    for (auto& f : v.embedding) f /= norm;
    const auto bins=metrics["region_hs"].toArray();
    if (bins.size()==192)
        for (int r=0;r<3;++r)
        {
            auto& h=v.regions[r];
            for (int k=0;k<64;++k)
            {
                const double x=bins[64*r+k].toDouble(-1);
                if (!(x>=0 && x<=1.00001)) { h.fill(0); break; }
                h[k]=x;
            }
            if (!(coverage(v.regions)&(1<<r))) h.fill(0);
        }
    return v;
}
}
