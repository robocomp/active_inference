#pragma once
#include "seg_detection.h"
#include "yolo_human.h"
#include "../../common/view_atlas/view_crop.h"
#include "../../common/view_atlas/view_encoder.h"

namespace rc::human_pose
{
// COCO-17 segments in image coordinates. Follow bent legs instead of
// dividing the bounding box into fixed horizontal bands.
inline std::vector<float> regional_colour(const cv::Mat& bgr, const cv::Mat& silhouette,
                                           cv::Rect box, const PoseDetection& pose)
{
    std::vector<float> result(3*64,0.f);
    if (box.empty()) return result;
    cv::Mat upper=cv::Mat::zeros(box.size(),CV_8U);
    cv::Mat lower=upper.clone(), shoes=upper.clone();
    const auto valid=[&](int i) {
        const auto& k=pose.kp[i];
        return k.conf>=.4f && k.x>=box.x && k.x<box.br().x && k.y>=box.y && k.y<box.br().y;
    };
    const auto point=[&](int i) {
        return cv::Point(int(pose.kp[i].x),int(pose.kp[i].y))-box.tl();
    };
    if (valid(5) && valid(6) && valid(11) && valid(12))
    {
        const cv::Point torso[]{point(5),point(6),point(12),point(11)};
        cv::fillConvexPoly(upper,torso,4,255);
        cv::erode(upper,upper,cv::Mat(),cv::Point(-1,-1),std::max(1,box.height/100));
    }
    const int width=std::max(4,box.height/12);
    for (int hip : {11,12})
    {
        const int knee=hip+2, ankle=hip+4;
        if (valid(hip) && valid(knee))
            cv::line(lower,point(hip)*.8+point(knee)*.2,point(knee),255,width);
        if (!valid(knee) || !valid(ankle)) continue;
        const auto end=point(ankle);
        const auto leg=end-point(knee);
        if (cv::norm(leg)<width) continue;
        cv::line(lower,point(knee),end-leg*(width*.65/cv::norm(leg)),255,width);
        // BODY_18 has no toe points. Sample the masked area just below the ankle.
        auto foot=point(ankle);
        foot.y+=width/3;
        if (foot.y+width/2 < box.height)
        {
            cv::Mat patch=cv::Mat::zeros(box.size(),CV_8U);
            cv::ellipse(patch,foot,{width,width/2},0,0,360,255,-1);
            patch.rowRange(0,point(ankle).y).setTo(0);
            cv::bitwise_or(shoes,patch,shoes);
        }
    }
    lower.setTo(0,upper);
    lower.setTo(0,shoes);
    shoes.setTo(0,upper);
    int offset=0;
    for (cv::Mat region : {upper,lower,shoes})
    {
        const int area=cv::countNonZero(region);
        region.setTo(0,silhouette(box)<=127);
        const int visible=cv::countNonZero(region);
        if (visible >= (offset==128 ? 32 : 100) && visible*2>=area)
        {
            const auto roi=cv::boundingRect(region);
            const auto hist=atlas::colour_hist(bgr(box)(roi),region(roi));
            std::copy_n(hist.data(),64,result.begin()+offset);
        }
        offset+=64;
    }
    return result;
}

// Work only on detections from the same ZED result. Reject crowded crops
// rather than assigning a shared silhouette to multiple people.
inline void encode_people(const cv::Mat& bgr, const std::vector<SegDetection>& masks,
                          std::vector<PoseDetection>& poses, const atlas::ViewEncoder& encoder)
{
    auto overlap = [](cv::Rect a, cv::Rect b) {
        const int intersection = (a & b).area();
        return float(intersection)/std::max(1,a.area()+b.area()-intersection);
    };
    for (auto& pose : poses)
    {
        pose.appearance.clear();
        if (pose.confidence < .45f || pose.bbox.height < 80) continue;
        const SegDetection* match = nullptr;
        float score = 0;
        for (const auto& mask : masks)
        {
            if (mask.label!="person" || mask.confidence<.45f || mask.mask.size()!=bgr.size()
                || mask.mask.type()!=CV_8U) continue;
            const float iou = overlap(pose.bbox,mask.bbox);
            if (iou < .35f) continue;
            if (match) { match=nullptr; break; }
            match=&mask;
            score=iou;
        }
        if (!match || score<.55f) continue;
        if (std::ranges::any_of(poses,[&](const auto& other){
            return &other!=&pose && overlap(other.bbox,match->bbox)>.35f;
        })) continue;

        int supported=0;
        for (const auto& k : pose.kp)
            if (k.conf>=.4f && k.x>=0 && k.x<bgr.cols && k.y>=0 && k.y<bgr.rows
                && match->mask.at<unsigned char>(int(k.y),int(k.x))>127) ++supported;
        if (supported<5) continue;
        std::vector<Eigen::Vector2f> pixels;
        const cv::Rect box = match->bbox & cv::Rect(0,0,bgr.cols,bgr.rows);
        for (int y=box.y;y<box.br().y;++y)
            for (int x=box.x;x<box.br().x;++x)
                if (match->mask.at<unsigned char>(y,x)>127) pixels.emplace_back(x,y);
        if (pixels.size()<1800) continue;
        const auto crop = atlas::make_crop(bgr,pixels);
        if (!crop || crop->trunc_frac>.02f) continue;
        if (auto v=encoder.encode(crop->rgb224); v && v->allFinite())
        {
            pose.appearance.push_back(std::min({pose.confidence,match->confidence,score}));
            pose.appearance.insert(pose.appearance.end(),v->data(),v->data()+v->size());
            const auto colour=regional_colour(bgr,match->mask,box,pose);
            pose.appearance.insert(pose.appearance.end(),colour.begin(),colour.end());
        }
    }
}
}
