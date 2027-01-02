/*
 *    hood_rgb_ingestor.cpp  —  see hood_rgb_ingestor.h
 */

#include "rgb_ingestor.h"

#include <cstring>
#include <utility>

#include <opencv2/imgproc.hpp>

#include "../../common/media_transport/media_transport.h"

namespace rc
{

RgbIngestor::RgbIngestor(std::shared_ptr<DSR::DSRGraph> graph, const bool* enabled, std::string camera_node)
    : G_(std::move(graph)), enabled_(enabled), camera_node_name_(std::move(camera_node))
{
    // Subscriber comes up lazily inside pump() once the "zed" node + descriptor exist AND the feature is on;
    // nothing touches DDS here (never from a ctor / free-running thread — media-plane consumer pattern).
}

RgbIngestor::~RgbIngestor()
{
    sub_.reset();
}

bool RgbIngestor::try_discover()
{
    if (sub_ or not G_ or not (enabled_ != nullptr and *enabled_))
        return false;
    // Self-throttle discovery attempts to ~1 Hz (pump() runs at the compute rate).
    const auto now = std::chrono::steady_clock::now();
    if (now - last_discovery_attempt_ < std::chrono::seconds(1))
        return false;
    last_discovery_attempt_ = now;

    // Shared descriptor-driven factory (identical init code to every other agent): verifies the "zed" node +
    // descriptor exist and reads the DDS domain/topic from the JSON (dedicated media domain, not the Agent domain).
    sub_ = rc::media::make_image_subscriber_from_graph(*G_, camera_node_name_, "rgb");
    return sub_ != nullptr;
}

bool RgbIngestor::pump()
{
    fresh_ = false;
    if (not (enabled_ != nullptr and *enabled_))
        return false;   // feature off ⇒ fully dormant (no DDS participant ever created)
    if (not sub_)
    {
        try_discover();
        return false;
    }

    // Newest frame only, converted straight from the shared memory into a NEW buffer: consumers keep handles of earlier frames
    // (view_atlas), and the frame counts only if the producer did not overwrite it meanwhile (take_image() decides that).
    cv::Mat next;
    const int delivered = sub_->take_image([&next](const rc::media::ImageView& v)
    {
        next = cv::Mat();
        const int w = static_cast<int>(v.width);
        const int h = static_cast<int>(v.height);
        const bool grey = v.format == rc::media::FORMAT_GRAY8;
        if (w <= 0 or h <= 0 or not (grey or v.format == rc::media::FORMAT_BGR8 or v.format == rc::media::FORMAT_RGB8))
            return;   // depth / unknown formats are not consumed here
        if (v.data.size() < static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * (grey ? 1u : 3u))
            return;
        // Every format becomes 3-channel BGR, so that the frame is directly usable by any later overlay.
        const cv::Mat view(h, w, grey ? CV_8UC1 : CV_8UC3, const_cast<uchar*>(v.data.data()));
        if (v.format == rc::media::FORMAT_BGR8)
            view.copyTo(next);
        else
            cv::cvtColor(view, next, grey ? cv::COLOR_GRAY2BGR : cv::COLOR_RGB2BGR);
    },
    [&](const rc::media::ImageHeader& header, std::int64_t)
    {
        if (next.empty())
            return;
        frame_    = std::move(next);
        stamp_ms_ = header.stamp_ms;
        fresh_    = true;
    });
    return delivered > 0 and fresh_;
}

}  // namespace rc
