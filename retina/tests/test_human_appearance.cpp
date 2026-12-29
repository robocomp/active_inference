#include "human_appearance.h"
#include <cassert>
#include <iostream>

int main()
{
    rc::atlas::ViewEncoder encoder({});
    assert(encoder.ok());
    cv::Mat image(300,300,CV_8UC3,cv::Scalar(10,30,40));
    SegDetection mask{};
    mask.label="person";
    mask.confidence=.95;
    mask.bbox={100,50,100,200};
    mask.mask=cv::Mat::zeros(image.size(),CV_8U);
    mask.mask(mask.bbox).setTo(255);
    image(mask.bbox).setTo(cv::Scalar(40,70,200));
    std::vector<rc::human_pose::PoseDetection> poses(1);
    poses[0].bbox=mask.bbox;
    poses[0].confidence=.9;
    for (auto& k:poses[0].kp) k={150,120,.95};
    for (int i=0;i<2;++i)
    {
        const float x=130+40*i;
        poses[0].kp[5+i]={x,65,.95};
        poses[0].kp[11+i]={x,140,.95};
        poses[0].kp[13+i]={x,180,.95};
        poses[0].kp[15+i]={x,225,.95};
    }
    const cv::Scalar red(0,0,255), blue(255,0,0);
    image.rowRange(50,140).setTo(red);
    image.rowRange(140,224).setTo(blue);
    image.rowRange(224,250).setTo(cv::Scalar(0,255,0));
    rc::human_pose::encode_people(image,{mask},poses,encoder);
    auto first=poses[0].appearance;
    assert(first.size()==385+192);
    image.setTo(cv::Scalar(255,255,255),mask.mask==0);
    rc::human_pose::encode_people(image,{mask},poses,encoder);
    assert(poses[0].appearance.size()==first.size());
    double similarity=0;
    for (size_t i=1;i<385;++i) similarity+=first[i]*poses[0].appearance[i];
    assert(std::abs(similarity-1)<.0001);
    assert(std::equal(first.begin()+385,first.end(),poses[0].appearance.begin()+385));
    image.rowRange(50,140).setTo(blue);
    image.rowRange(140,224).setTo(red);
    const auto swapped=rc::human_pose::regional_colour(image,mask.mask,mask.bbox,poses[0]);
    for (int r=0;r<3;++r)
    {
        auto a=first.begin()+385+64*r;
        double sim=std::inner_product(a,a+64,swapped.begin()+64*r,0.);
        std::cout << "Swapped colour similarity " << r << ": " << sim << std::endl;
        assert(r==2 ? sim>.99 : sim<.35);
    }
    poses[0].kp[15].conf=poses[0].kp[16].conf=0;
    const auto missing=rc::human_pose::regional_colour(image,mask.mask,mask.bbox,poses[0]);
    assert(std::all_of(missing.begin()+128,missing.end(),[](float v){return v==0;}));
    rc::human_pose::encode_people(image,{mask,mask},poses,encoder);
    assert(poses[0].appearance.empty());
    poses.push_back(poses.front());
    rc::human_pose::encode_people(image,{mask},poses,encoder);
    assert(poses[0].appearance.empty() && poses[1].appearance.empty());
    std::cout << "DINOv3 masked background cosine " << similarity << std::endl;
}
