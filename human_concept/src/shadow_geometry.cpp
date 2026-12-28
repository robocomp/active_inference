#include "shadow_geometry.h"
#include <algorithm>
#include <cmath>
#include <set>
#include <numeric>

namespace rc::shadow {
bool Depth::valid() const
{
    return w>0 && h>0 && w<=4096 && h<=4096 && z.size()==size_t(w*h) &&
           fx>0 && fy>0 && std::isfinite(fx+fy);
}
float Depth::at(int x,int y) const
{
    if (x<0 || y<0 || x>=w || y>=h) return NAN;
    float a=z[y*w+x];
    return a>.15f && a<20 ? a : NAN;
}
Vec Depth::ray(int x,int y) const { return {(x-w*.5f)/fx,1,(h*.5f-y)/fy}; }
float median(std::vector<float> v)
{
    if (v.empty()) return NAN;
    auto m=v.begin()+v.size()/2;
    std::nth_element(v.begin(),m,v.end());
    return *m;
}

// The unnormalised ray has forward coordinate one. Its parameter is optical depth.
float Capsule::hit(const Vec &ray) const
{
    Vec axis=b-a;
    float len=axis.squaredNorm(), rr=radius*radius, best=INFINITY;
    auto solve=[&](float A,float B,float C) {
        float disc=B*B-A*C;
        return A>1e-8f && disc>=0 ? (B-std::sqrt(disc))/A : INFINITY;
    };
    if (len>1e-8f) {
        float u=axis.dot(ray)/len,v=axis.dot(a)/len;
        Vec d=ray-u*axis,p=a-v*axis;
        float t=solve(d.squaredNorm(),d.dot(p),p.squaredNorm()-rr);
        if (t>0 && t*u>=v && t*u<=v+1) best=t;
    }
    for (auto &p:{a,b}) {
        float t=solve(ray.squaredNorm(),ray.dot(p),p.squaredNorm()-rr);
        if (t>0) best=std::min(t,best);
    }
    return best;
}
Volume::Volume(const Pose &p,float scale)
{
    auto add=[&](Vec a,Vec b,float radius) {
        if (a.allFinite() && b.allFinite() && a.y()>.2f && b.y()>.2f)
            parts.push_back({a,b,radius*scale});
    };
    for (int k:{2,5,8,11}) {
        add(p.row(k),p.row(k+1),k<8?.064f:.093f);
        add(p.row(k+1),p.row(k+2),k<8?.049f:.062f);
    }
    for (int k=0;k<5;k++) {
        float u=.13f+.21f*k;
        Vec l=(1-u)*p.row(2)+u*p.row(8),r=(1-u)*p.row(5)+u*p.row(11);
        add(.77f*l+.23f*r,.23f*l+.77f*r,.116f+.014f*std::abs(2*u-1));
    }
}
float Volume::first(const Vec &ray) const
{
    float d=INFINITY;
    for (auto &c:parts) d=std::min(d,c.hit(ray));
    return d;
}
static std::vector<std::pair<Vec,float>> samples(const Volume &body,const Depth &image)
{
    std::vector<std::pair<Vec,float>> rays;
    std::set<int> used;
    for (auto &c:body.parts) {
        Vec tangent=(c.b-c.a).cross(Vec::UnitY()).normalized();
        for (float u:{.08f,.29f,.5f,.71f,.92f})
            for (float f:{-.52f,0.f,.52f}) {
                Vec p=(1-u)*c.a+u*c.b+c.radius*f*tangent;
                int x=std::lround(image.w*.5f+image.fx*p.x()/p.y());
                int y=std::lround(image.h*.5f-image.fy*p.z()/p.y());
                float obs=image.at(x,y);
                if (std::isfinite(obs) && used.insert(y*image.w+x).second)
                    rays.emplace_back(image.ray(x,y),obs);
            }
    }
    return rays;
}

std::vector<Candidate> alternatives(const Person &p,const Depth *image,float predicted,float scale)
{
    std::vector<float> torso,all;
    std::array<std::vector<float>,18> patches;
    for (int k=0;k<18;k++) {
        Vec point=p.camera.row(k);
        if (!point.allFinite() || point.y()<=.15f) continue;
        if (k==2 || k==5 || k==8 || k==11) torso.push_back(point.y());
        if (!image || k<2 || k>13) continue;
        int x=std::lround(image->w*.5f+image->fx*point.x()/point.y());
        int y=std::lround(image->h*.5f-image->fy*point.z()/point.y());
        for(int v=y-7;v<=y+7;v++) for(int u=x-7;u<=x+7;u++) {
            float z=image->at(u,v);
            if (std::isfinite(z)) patches[k].push_back(z);
        }
        auto &a=patches[k];
        std::sort(a.begin(),a.end());
        for (size_t s=0,e;s<a.size();s=e) {
            e=s+1;
            while(e<a.size() && a[e]-a[e-1]<.075f) ++e;
            if (e-s>=5) all.push_back(a[(e+s)/2]);
        }
    }
    float center=median(torso);
    std::vector<float> ds{center};
    if (image && std::isfinite(center)) {
        auto propose=[&](float d) {
            if (d>.2f && d<15 && ds.size()<6 &&
                std::ranges::none_of(ds,[&](float s){return std::abs(d-s)<.38f;})) ds.push_back(d);
        };
        propose(predicted);
        for (float d:all) {
            std::vector<float> nearby;
            for (float z:all) if (std::abs(z-d)<.25f) nearby.push_back(z);
            if (nearby.size()>=3) propose(median(nearby));
        }
    }
    std::vector<Candidate> out;
    for (float d:ds) {
        Pose points=p.camera;
        if (image && std::isfinite(d)) {
            for (int k=0;k<18;++k) {
                Vec q=p.camera.row(k);
                if (!q.allFinite() || q.y()<=.15f || std::abs(q.y()-d)<.45f) continue;
                std::vector<float> hits;
                for (float z:patches[k]) if (std::abs(z-d)<.32f) hits.push_back(z);
                if (hits.size()>=5) points.row(k)=q*(median(hits)/q.y());
                else points.row(k).setConstant(NAN);
            }
            points.row(1)=.5f*(points.row(2)+points.row(5));
        }
        if (!out.empty() && (!points.row(1).allFinite() ||
            !points.row(8).allFinite() || !points.row(11).allFinite())) continue;
        Volume vol(points,scale);
        float score=out.empty()?.65f:0;
        if (image && std::isfinite(d)) {
            for (auto &[ray,z]:samples(vol,*image)) {
                float e=(z-vol.first(ray))/.17f;
                score+=4.f/195*std::exp(-.5f*e*e);
            }
            for (int k:{8,11,10,13}) {
                if (!points.row(k).allFinite() || !points.row(1).allFinite()) continue;
                float residual=(points(1,2)-points(k,2)-(k==8||k==11?.50f:1.33f));
                score-=std::min(3.f,residual*residual/(k==8||k==11?.0324f:.1024f));
            }
            if (predicted>0) score-=std::min(2.f,4.f*(d-predicted)*(d-predicted));
        }
        out.push_back({d,score,points,std::move(vol)});
    }
    return out;
}

// Bounded coordinate ascent avoids exponential combinations in crowded scenes.
std::vector<int> selectScene(const std::vector<std::vector<Candidate>> &options)
{
    std::vector<int> selected(options.size());
    for (int pass=0;pass<3;++pass) for (size_t i=0;i<options.size();++i) {
        float best=-INFINITY;
        for (size_t k=0;k<options[i].size();++k) {
            const auto &c=options[i][k];
            float score=c.score;
            for (size_t j=0;j<options.size();++j) if (j!=i) {
                const auto &other=options[j][selected[j]];
                if (std::abs(other.depth-c.depth)>.65f) continue;
                for (const auto &part:c.volume.parts) {
                    Vec ray=(part.a+part.b)/(part.a.y()+part.b.y());
                    if (std::abs(other.volume.first(ray)-c.volume.first(ray))<.4f) score-=.45f;
                }
            }
            if (score>best) { best=score; selected[i]=k; }
        }
    }
    return selected;
}

std::vector<Correction> refine(std::vector<Pose> &poses,const std::vector<float> &scales,const Depth &d)
{
    std::vector<Correction> stats(poses.size());
    for (int iteration=0;iteration<3;++iteration) {
        std::vector<Volume> scene;
        for(size_t i=0;i<poses.size();++i) scene.emplace_back(poses[i],scales[i]);
        for(size_t i=0;i<poses.size();++i) {
            Vec pelvis=.5f*(poses[i].row(8)+poses[i].row(11));
            if (!pelvis.allFinite() || pelvis.y()<.5f) continue;
            std::vector<float> errors;
            auto rays=samples(scene[i],d);
            auto &s=stats[i]; s.blocked=0;
            for (auto &[ray,z]:rays) {
                float depth=scene[i].first(ray),other=INFINITY;
                for(size_t j=0;j<scene.size();++j) if(j!=i) other=std::min(other,scene[j].first(ray));
                if (other<depth && std::abs(z-other)<std::min(.2f,std::abs(z-depth))) {++s.blocked;continue;}
                if (z-depth>=-.24f && z-depth<=.55f) errors.push_back(z-depth);
            }
            s.support=errors.size();
            if (s.support<12 || errors.size()*5<rays.size()) continue;
            float m=median(errors),sum=0,n=0;
            for(float e:errors) {
                float w=1/(1+100*(e-m)*(e-m)); sum+=e*w; n+=w;
            }
            float next=std::clamp(s.shift+sum/n,-.5f,.5f);
            poses[i].rowwise()+=((next-s.shift)*pelvis/pelvis.y()).transpose();
            s.shift=next;
        }
    }
    return stats;
}
}
