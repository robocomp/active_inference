#include "posture_rules.h"
#include <QJsonArray>
#include <QJsonDocument>
#include <QRegularExpression>
#include <QSet>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>

namespace rc::human {
namespace {
const QStringList names{"tilt_deg","knee_deg","hip_ankle_ratio","thigh_z_ratio",
                        "knee_floor_ratio","pelvis_z_m","shoulders_z_m","chest_z"};
bool only(const QJsonObject &o, const QStringList &allowed)
{
    for (auto k : o.keys()) if (!allowed.contains(k)) return false;
    return true;
}
}

bool PostureRules::load(const QByteArray &json, QString &error)
{
    error.clear();
    if (generation && active == json) return true;
    auto fail = [&](QString why) { error=why; return false; };
    auto root = QJsonDocument::fromJson(json).object();
    if (root["version"].toInt()!=1 || !only(root,{"version","classes","tags"}) ||
        !root["classes"].isArray() || !root["tags"].isArray() ||
        root["classes"].toArray().isEmpty() || root["classes"].toArray().size()>32 ||
        root["tags"].toArray().size()>64) return fail("Expected v1 classes and tags");
    std::vector<Rule> base, extra;
    QSet<QString> seen{"unknown"};
    static const QRegularExpression slug("^[a-z][a-z0-9_]{0,47}$");
    for (bool child : {false,true}) {
        for (auto entry : root[child?"tags":"classes"].toArray()) {
            auto o=entry.toObject();
            Rule rule;
            rule.name=o["name"].toString();
            if (!slug.match(rule.name).hasMatch() || seen.contains(rule.name))
                return fail("Invalid or repeated name "+rule.name);
            seen.insert(rule.name);
            if (!only(o,child ? QStringList{"name","features","parent","hold_ms"}
                              : QStringList{"name","features"})) return fail("Unknown key in "+rule.name);
            if (child) {
                rule.parent=o["parent"].toString();
                rule.hold=o["hold_ms"].toInt(-1);
                if (rule.hold<0 || rule.hold>60000 ||
                    std::ranges::find(base,rule.parent,&Rule::name)==base.end())
                    return fail("Invalid parent or duration in "+rule.name);
            }
            const auto features=o["features"].toObject();
            if (features.empty()) return fail("No features in "+rule.name);
            for (auto it=features.begin(); it!=features.end(); ++it) {
                int index=names.indexOf(it.key());
                auto v=it.value().toArray();
                if (index<0 || v.size()!=2 || !v[0].isDouble() || !v[1].isDouble() ||
                    std::abs(v[0].toDouble())>1000 || v[1].toDouble()<1e-5 || v[1].toDouble()>1000)
                    return fail("Invalid feature "+it.key()+" in "+rule.name);
                rule.terms.push_back({index,float(v[0].toDouble()),float(v[1].toDouble())});
            }
            (child ? extra : base).push_back(std::move(rule));
        }
    }
    classes=std::move(base);
    tags=std::move(extra);
    active=json;
    ++generation;
    return true;
}

bool PostureRules::contains(const QString &target) const
{
    return std::ranges::find(classes,target,&Rule::name)!=classes.end() ||
           std::ranges::find(tags,target,&Rule::name)!=tags.end();
}

QJsonObject PostureRules::update(State &s, double t, const KpArray &p,
                                const Confidence &c, float threshold, const QString &target) const
{
    using namespace KP;
    using Vec=Eigen::Vector3f;
    if (!generation) return {};
    auto valid=[&](int i) {
        return p.row(i).allFinite() && (!c || (std::isfinite((*c)[i]) && (*c)[i]>=threshold));
    };
    auto joint=[&](int i)->Vec { return p.row(i).transpose(); };
    bool hips=valid(R_HIP) && valid(L_HIP);
    Vec hip=.5f*(joint(R_HIP)+joint(L_HIP));
    if (s.generation!=generation || !hips || t<=s.last || t-s.last>.75 ||
        (hip-s.hip).norm()>.25+3*(t-s.last)) {
        s={};
        s.generation=generation;
        s.scores.resize(classes.size()+1);
        s.since.assign(tags.size(),-1);
    }
    double dt=s.last<0 ? 0 : t-s.last;
    if (hips) { s.hip=hip; s.last=t; }
    Vec torso=joint(NECK)-hip;
    float shoulders=NAN, chest=NAN;
    if (hips && valid(NECK) && valid(R_SHOULDER) && valid(L_SHOULDER)) {
        shoulders=.5f*(p(R_SHOULDER,2)+p(L_SHOULDER,2));
        Vec across=joint(R_SHOULDER)-joint(L_SHOULDER);
        Vec normal=torso.cross(across);
        if (normal.norm()>.025f && across.dot(joint(R_HIP)-joint(L_HIP))>0)
            chest=normal.normalized().z();
    }
    // Per-leg support matches the original detector. Unknown features abstain.
    std::vector<float> evidence(classes.size()+1), match(tags.size());
    std::vector<int> count(tags.size());
    QJsonObject terms;
    const auto tag=std::ranges::find(tags,target,&Rule::name);
    const bool child=tag!=tags.end();
    const QString base=child ? tag->parent : target;
    int support=0;
    bool missingBase=false;
    float reversedSum=0;
    bool directional=false;
    if (hips && valid(NECK) && torso.norm()>.15f) {
        float tilt=std::atan2(torso.head<2>().norm(),torso.z())*180/std::numbers::pi_v<float>;
        for (int h : {R_HIP,L_HIP}) {
            if (!valid(h+1) || !valid(h+2)) continue;
            Vec thigh=joint(h)-joint(h+1), shin=joint(h+2)-joint(h+1);
            float len=thigh.norm()+shin.norm();
            if (thigh.norm()<.1 || shin.norm()<.1 || len>1.6) continue;
            float knee=std::acos(std::clamp(thigh.normalized().dot(shin.normalized()),-1.f,1.f))
                        *180/std::numbers::pi_v<float>;
            float x[]={tilt,knee,(hip.z()-p(h+2,2))/len,thigh.z()/len,p(h+1,2)/len,
                       hip.z(),shoulders,chest};
            auto score=[&](const Rule &r) {
                const bool explain=r.name==target || r.name==base;
                float value=1, reversed=1;
                QJsonObject facts;
                for (auto feature : r.terms) {
                    const float observed=x[feature.index];
                    const float energy=.5f*std::pow((observed-feature.mean)/feature.sigma,2.f);
                    const float compatibility=std::exp(-energy);
                    value*=compatibility;
                    if (explain && r.name==target) {
                        if (feature.index==7) {
                            directional=true;
                            reversed*=std::exp(-.5f*std::pow((-observed-feature.mean)/feature.sigma,2.f));
                        } else reversed*=compatibility;
                    }
                    if (explain) facts[names[feature.index]]=QJsonObject{
                        {"observed",observed},{"mean",feature.mean},{"sigma",feature.sigma},
                        {"energy",energy},{"compatibility",compatibility}};
                }
                if (explain) {
                    if (r.name==base && !std::isfinite(value)) missingBase=true;
                    if (r.name==target) reversedSum+=reversed;
                    auto sides=terms[r.name].toObject();
                    sides[h==R_HIP?"right":"left"]=facts;
                    terms[r.name]=sides;
                }
                return value;
            };
            ++support;
            for (size_t i=0;i<classes.size();++i) {
                float v=score(classes[i]);
                if (std::isfinite(v)) evidence[i]+=v;
            }
            for (size_t i=0;i<tags.size();++i) {
                float v=score(tags[i]);
                if (std::isfinite(v)) { match[i]+=v; ++count[i]; }
            }
        }
    }
    evidence.back()=support ? .12f*support : 1.f;
    float sum=std::accumulate(evidence.begin(),evidence.end(),0.f);
    float gain=dt==0 ? 1.f : 1.f-std::exp(-dt/.22);
    QJsonObject scores, tagScores;
    for (size_t i=0;i<evidence.size();++i) {
        s.scores[i]+=gain*(evidence[i]/sum-s.scores[i]);
        scores[i<classes.size()?classes[i].name:"unknown"]=s.scores[i];
    }
    size_t best=std::max_element(s.scores.begin(),s.scores.end())-s.scores.begin();
    QString label=best<classes.size() && s.scores[best]>=.5f ? classes[best].name : "unknown";
    QJsonArray candidates;
    for (size_t i=0;i<tags.size();++i) {
        auto &r=tags[i];
        float v=count[i] ? match[i]/count[i] : NAN;
        tagScores[r.name]=std::isfinite(v)?QJsonValue(v):QJsonValue(QJsonValue::Null);
        if (label!=r.parent || !(v>=.5f)) { s.since[i]=-1; continue; }
        if (s.since[i]<0) s.since[i]=t;
        if ((t-s.since[i])*1000+1e-6>=r.hold) candidates.append(r.name);
    }
    QJsonObject result{{"generation",generation},{"label",label},{"scores",scores},{"support",support},
            {"tag_scores",tagScores},{"candidates",candidates},{"chest_z",chest}};
    if (!target.isEmpty()) {
        result["target"]=target;
        result["terms"]=terms;
        if (child) result["parent"]=base;
        // Flip only the signed chest normal. This measures sensitivity of the
        // tag gate, without treating either anatomical ordering as ground truth.
        if (child && directional && support && std::isfinite(reversedSum)) {
            const float reversed=reversedSum/support;
            result["reversed_tag_score"]=reversed;
            result["orientation_sensitive"]=(reversed>=.5f)!=(tagScores[target].toDouble()>=.5);
        }
        QString status="undetermined", reason;
        if (!contains(target)) reason="unknown_rule";
        else if (!support) reason="no_supported_leg_or_torso";
        else if (missingBase || (child && tagScores[target].isNull())) reason="missing_feature";
        else if (label=="unknown") reason="ambiguous_class";
        else if (label!=base) { status="incompatible"; reason="other_class"; }
        else if (child && tagScores[target].toDouble()<.5) {
            status="incompatible"; reason="low_compatibility";
        } else if (child && !candidates.contains(target)) {
            status="pending"; reason="hold";
        } else { status="compatible"; reason="matched"; }
        result["status"]=status;
        result["reason"]=reason;
    }
    return result;
}
}
