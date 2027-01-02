// RoboComp active_inference - media transport plane (zero-copy DDS)
//
// MediaPublisher / MediaSubscriber wrap a dedicated FastDDS topic carrying raw
// image frames OUT of the DSR/CRDT graph. QoS is BEST_EFFORT + KEEP_LAST +
// VOLATILE + shared-memory data-sharing, and the bounded plain ImageFrame type
// (is_plain()==true) allows true zero-copy via writer loans and reader loans.
//
// On a single board the only per-frame cost is one memcpy into a preallocated
// SHM slot; readers map the same segment and read in place. This keeps 30 fps
// RGBD off the graph entirely, so liveness/heartbeat can never be starved.

#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sensor_model.h"
#include "generated/idl/image_framePubSubTypes.hpp"
#include "generated/idl/image360_framePubSubTypes.hpp"
#include "generated/idl/lidar_framePubSubTypes.hpp"
#include "generated/idl/imu_framePubSubTypes.hpp"
#include "generated/idl/odom_framePubSubTypes.hpp"

namespace eprosima::fastdds::dds {
class DomainParticipant;
class Publisher;
class Subscriber;
class Topic;
class DataWriter;
class DataReader;
}  // namespace eprosima::fastdds::dds

namespace rc::media
{

struct PublisherConfig
{
    std::uint32_t domain_id = 0;
    std::string   topic_name;           // e.g. "rc/zed/rgb"
    int           history_depth = 4;    // KEEP_LAST depth
    int           max_instances = 4;    // distinct stream_id keys
    bool          shared_memory_only = true;  // SHM transport for same-board
    // Zero-copy SHM data-sharing (writer/reader loans into a mapped fast_datasharing segment). Default ON.
    // History, because the old comment here argued the opposite and was never tested:
    //  - 2026-06-20 (0e8dfd4f, the Eigen-alignment fix) made it default OFF, blaming it for random SEGVs
    //    in cv::Mat/onnx/paint under concept-agent churn ("a consumer holding a mapped frame across a
    //    discovery event reads a remapped segment").
    //  - But data sharing was NEVER ACTUALLY ACTIVE then: every media IDL had `@key stream_id`, and FastDDS
    //    AUTOMATIC silently falls back to serialising for keyed types. So that diagnosis could not have
    //    been about data sharing. 48543c5 (2026-10-10) removed the @key; only from then on is it real.
    //  - Since 359eadb, readers copy the newest valid prefix out of the loan and drop torn samples, so no
    //    consumer holds a mapped frame beyond poll() — the hazard the old comment described.
    // The heap smashes of that period were cv::Mat buffers shared across threads (see CLAUDE.md).
    // data_sharing_active() reports what really happened (plain + unkeyed + requested), and each init
    // logs it once. Env MEDIA_NO_DATASHARING force-disables it on both ends.
    bool          data_sharing = true;
};

struct SubscriberConfig
{
    std::uint32_t domain_id = 0;
    std::string   topic_name;
    int           history_depth = 4;
    int           max_instances = 4;
    bool          shared_memory_only = true;
    bool          data_sharing = true;   // see PublisherConfig::data_sharing (default ON)
};

// ---------------------------------------------------------------------------
// Self-describing media plane (graph-based discovery)
// ---------------------------------------------------------------------------
// A publisher advertises HOW to attach to its media plane by writing a JSON
// MediaDescriptor into a DSR node attribute (the descriptor lives in the graph;
// the heavy frames stay out-of-band on the zero-copy DDS plane). Any agent reads
// that string and builds a matching Subscriber/Publisher config with no hardcoded
// topic/domain. Only the *configurable* QoS is carried — reliability/durability/
// history-kind are fixed in this lib, so both ends agree by construction.

// Default DSR attribute name that carries the descriptor JSON string.
inline constexpr const char* MEDIA_DESCRIPTOR_ATTR = "media_descriptor";

// Type-compatibility tags for the zero-copy bounded-plain frame types. Zero-copy
// maps the SHM segment byte-for-byte, so a subscriber MUST refuse a stream whose
// tag differs. BUMP THE RELEVANT TAG whenever the matching .idl changes.
inline constexpr const char* IMAGE_FRAME_TYPE_TAG    = "ImageFrame.v2";
inline constexpr const char* IMAGE360_FRAME_TYPE_TAG = "Image360Frame.v1";
inline constexpr const char* LIDAR_FRAME_TYPE_TAG    = "LidarFrame.v1";
inline constexpr const char* IMU_FRAME_TYPE_TAG      = "ImuFrame.v1";
inline constexpr const char* ODOM_FRAME_TYPE_TAG     = "OdomFrame.v1";


struct MediaDescriptor
{
    int           version = 1;
    std::uint32_t domain_id = 0;
    std::string   type_name = "ImageFrame";
    std::string   type_tag  = IMAGE_FRAME_TYPE_TAG;  // schema guard for zero-copy
    int           history_depth = 8;
    bool          shared_memory_only = true;
    bool          data_sharing = true;                // see PublisherConfig::data_sharing
    bool          ready = false;                      // lifecycle: false until the stream is live
    std::map<std::string, std::string> streams;       // stream key ("rgb","depth","lidar","imu") -> topic name
    // Per-stream IDL type name ("ImageFrame","LidarFrame","ImuFrame"). Lets a
    // consumer pick the right reader when a plane carries mixed payloads. Absent
    // entries default to `type_name` (back-compat: an all-image plane needs none).
    std::map<std::string, std::string> stream_types;

    // Sensor physics for the node this descriptor is advertised on. Default-empty
    // (version 0) emits NOTHING, so an existing producer's descriptor string stays
    // byte-identical -- which matters, because robot_concept re-relays only when
    // that string changes.
    SensorModel model;

    // Flat JSON ({"key": value}, streams emitted as "<key>_topic"). No external deps.
    [[nodiscard]] std::string to_json() const;
    [[nodiscard]] static std::optional<MediaDescriptor> from_json(const std::string& s);

    // Build a config for one advertised stream key. nullopt if the key is absent.
    [[nodiscard]] std::optional<SubscriberConfig> subscriber_config(const std::string& stream_key) const;
    [[nodiscard]] std::optional<PublisherConfig>  publisher_config(const std::string& stream_key) const;
};

// Split a ';'-separated list of floats, locale-independently (std::from_chars).
// Exposed because a PRODUCER has to build ring_elev_deg from its own config, and the
// obvious std::stof/strtof there would silently truncate at the '.' under es_ES.
[[nodiscard]] std::vector<float> parse_float_list(const std::string& s);

// Discovery convenience: read the descriptor JSON from a DSR node attribute and
// parse it. Templated on the graph type so this header stays DSR-free (the
// standalone media_bench never instantiates it, so it links no DSR). Graph must
// expose get_node(name)->optional<Node> and Node::attrs(); the attribute value is
// read as a string via Attribute::str().
template <class Graph>
[[nodiscard]] std::optional<MediaDescriptor>
descriptor_from_graph(Graph& graph, const std::string& node_name,
                      const char* attr_name = MEDIA_DESCRIPTOR_ATTR)
{
    auto node = graph.get_node(node_name);
    if (not node.has_value())
        return std::nullopt;
    const auto& attrs = node->attrs();
    auto it = attrs.find(attr_name);
    if (it == attrs.end())
        return std::nullopt;
    try { return MediaDescriptor::from_json(it->second.str()); }
    catch (...) { return std::nullopt; }   // attribute present but not a string / malformed
}

// ── SensorModel accessors ────────────────────────────────────────────────────
// Pure (no DSR, no DDS) so they are unit-testable; the graph reader below is a thin shell over the first.
// NO FALLBACK CONSTANTS in here: absent model => nullopt, and the CONSUMER decides what it falls back to
// (and says which source it used). A fallback hidden in the accessor would make a nominal number look measured.

// Descriptor JSON -> its model, only if it carries one (version > 0). Malformed JSON => nullopt.
[[nodiscard]] inline std::optional<SensorModel> sensor_model_from_json(const std::string& json)
{
    std::optional<MediaDescriptor> d;
    try { d = MediaDescriptor::from_json(json); }
    catch (...) { return std::nullopt; }
    if (not d.has_value() or d->model.empty()) return std::nullopt;
    return d->model;
}

namespace detail
{
// Type-agnostic writer plumbing shared by every typed publisher below. All the
// participant/QoS/loan logic lives here once; the typed wrappers only add the
// FrameKind selector (which PubSubType to register) and the loan/publish casts.
// Not thread-safe: drive from a single producer thread.
enum class FrameKind { Image, Image360, Lidar, Imu, Odom };

class WriterCore
{
public:
    WriterCore() = default;
    ~WriterCore();
    WriterCore(const WriterCore&) = delete;
    WriterCore& operator=(const WriterCore&) = delete;

    bool  init(const PublisherConfig& cfg, FrameKind kind);
    void  close();
    void* loan_raw();
    bool  publish_raw(void* loaned_sample);
    void  discard_raw(void* loaned_sample);
    bool  publish_copy_raw(const void* sample);

    [[nodiscard]] bool data_sharing_active() const { return data_sharing_active_; }

private:
    eprosima::fastdds::dds::DomainParticipant* participant_ = nullptr;
    eprosima::fastdds::dds::Publisher*         publisher_   = nullptr;
    eprosima::fastdds::dds::Topic*             topic_       = nullptr;
    eprosima::fastdds::dds::DataWriter*        writer_      = nullptr;
    std::uint32_t participant_domain_id_ = 0;
    bool participant_shm_only_ = true;
    bool has_participant_ = false;
    bool data_sharing_active_ = false;
};
}  // namespace detail

// One writer per topic, one class per payload type. The fill pattern is the same
// for all: loan() a SHM-resident sample, set its fields + memcpy the payload into
// the inline array, then publish(). loan() returns nullptr if the pool is
// exhausted -> the caller skips the frame. Not thread-safe per instance.
class MediaPublisher
{
public:
    MediaPublisher() = default;
    bool init(const PublisherConfig& cfg) { return core_.init(cfg, detail::FrameKind::Image); }
    void close() { core_.close(); }
    ImageFrame* loan() { return static_cast<ImageFrame*>(core_.loan_raw()); }
    bool        publish(ImageFrame* s) { return core_.publish_raw(s); }
    void        discard(ImageFrame* s) { core_.discard_raw(s); }
    // Fallback copy path (serializes/copies) when the source buffer is owned.
    bool        publish_copy(const ImageFrame& frame) { return core_.publish_copy_raw(&frame); }
    [[nodiscard]] bool data_sharing_active() const { return core_.data_sharing_active(); }
private:
    detail::WriterCore core_;
};

// Publisher for the wide 360 panorama (Image360Frame, ~5.5 MB inline buffer).
// Separate from MediaPublisher so the ZED ImageFrame buffer stays small.
class Image360Publisher
{
public:
    Image360Publisher() = default;
    bool init(const PublisherConfig& cfg) { return core_.init(cfg, detail::FrameKind::Image360); }
    void close() { core_.close(); }
    Image360Frame* loan() { return static_cast<Image360Frame*>(core_.loan_raw()); }
    bool           publish(Image360Frame* s) { return core_.publish_raw(s); }
    void           discard(Image360Frame* s) { core_.discard_raw(s); }
    bool           publish_copy(const Image360Frame& frame) { return core_.publish_copy_raw(&frame); }
    [[nodiscard]] bool data_sharing_active() const { return core_.data_sharing_active(); }
private:
    detail::WriterCore core_;
};

class LidarPublisher
{
public:
    LidarPublisher() = default;
    bool init(const PublisherConfig& cfg) { return core_.init(cfg, detail::FrameKind::Lidar); }
    void close() { core_.close(); }
    LidarFrame* loan() { return static_cast<LidarFrame*>(core_.loan_raw()); }
    bool        publish(LidarFrame* s) { return core_.publish_raw(s); }
    void        discard(LidarFrame* s) { core_.discard_raw(s); }
    [[nodiscard]] bool data_sharing_active() const { return core_.data_sharing_active(); }
private:
    detail::WriterCore core_;
};

class ImuPublisher
{
public:
    ImuPublisher() = default;
    bool init(const PublisherConfig& cfg) { return core_.init(cfg, detail::FrameKind::Imu); }
    void close() { core_.close(); }
    ImuFrame* loan() { return static_cast<ImuFrame*>(core_.loan_raw()); }
    bool      publish(ImuFrame* s) { return core_.publish_raw(s); }
    void      discard(ImuFrame* s) { core_.discard_raw(s); }
    [[nodiscard]] bool data_sharing_active() const { return core_.data_sharing_active(); }
private:
    detail::WriterCore core_;
};

// Wheel odometry of the mobile base (OdomFrame, ~60 bytes). See idl/odom_frame.idl.
class OdomPublisher
{
public:
    OdomPublisher() = default;
    bool init(const PublisherConfig& cfg) { return core_.init(cfg, detail::FrameKind::Odom); }
    void close() { core_.close(); }
    OdomFrame* loan() { return static_cast<OdomFrame*>(core_.loan_raw()); }
    bool       publish(OdomFrame* s) { return core_.publish_raw(s); }
    void       discard(OdomFrame* s) { core_.discard_raw(s); }
    [[nodiscard]] bool data_sharing_active() const { return core_.data_sharing_active(); }
private:
    detail::WriterCore core_;
};

// Header of an image, copied out of the frame once, and a view of its valid bytes. `data` is clipped to the buffer, whatever the
// frame says, because the producer may be overwriting it while it is read.
struct ImageHeader
{
    std::uint64_t frame_id = 0, stamp_ms = 0;
    std::uint32_t stream_id = 0, width = 0, height = 0, step = 0, format = 0;
};
struct ImageView : ImageHeader
{
    std::span<const std::uint8_t> data;
};
// take_image(): like poll(), but `read` gets the shared memory itself, so the consumer's own copy or conversion is the only one.
// The producer may overwrite the frame during `read`: put the result in a buffer nobody else sees and publish it in `commit`, which
// runs only if the frame was whole from beginning to end. `read` must be short (the loan is held) and may be called without commit.
using ImageRead   = std::function<void(const ImageView& view)>;
using ImageCommit = std::function<void(const ImageHeader& header, std::int64_t recv_ns)>;

// One reader per topic. The callback receives a const ImageFrame& that is valid
// ONLY for the duration of the call (it is a loaned view into the SHM segment).
class MediaSubscriber
{
public:
    using FrameCallback = std::function<void(const ImageFrame& frame, std::int64_t recv_ns)>;

    MediaSubscriber() = default;
    ~MediaSubscriber();
    MediaSubscriber(const MediaSubscriber&) = delete;
    MediaSubscriber& operator=(const MediaSubscriber&) = delete;

    bool init(const SubscriberConfig& cfg);
    void close();

    // Drain all currently-available samples, invoking cb for each (zero-copy).
    // Returns the number of frames delivered. Non-blocking.
    int poll(const FrameCallback& cb);

    // Block until at least one frame is available or the timeout elapses, then
    // drain. Returns the number of frames delivered.
    int wait_and_poll(const FrameCallback& cb, int timeout_ms);

    // One copy instead of two: see ImageRead / ImageCommit. Same return value as poll().
    int take_image(const ImageRead& read, const ImageCommit& commit);
    int wait_and_take_image(const ImageRead& read, const ImageCommit& commit, int timeout_ms);

    [[nodiscard]] bool data_sharing_active() const { return data_sharing_active_; }
    // DDS source_timestamp (system_clock epoch ns) of the last DELIVERED sample: when the producer's
    // write() ran. recv_ns − this = the transport hop; this − stamp_ms·1e6 = capture→publish upstream.
    [[nodiscard]] std::int64_t last_source_ns() const { return last_source_ns_; }

private:
    eprosima::fastdds::dds::DomainParticipant* participant_ = nullptr;
    eprosima::fastdds::dds::Subscriber*        subscriber_  = nullptr;
    eprosima::fastdds::dds::Topic*             topic_       = nullptr;
    eprosima::fastdds::dds::DataReader*        reader_      = nullptr;
    std::uint32_t participant_domain_id_ = 0;
    bool participant_shm_only_ = true;
    bool has_participant_ = false;
    bool data_sharing_active_ = false;
    std::int64_t last_source_ns_ = 0;
    std::unique_ptr<ImageFrame> scratch_;   // reused newest-frame copy (valid prefix only): heap, not stack
};

// One reader per 360 topic. The callback receives a const Image360Frame& valid
// only for the duration of the call (a loaned view into the SHM segment). Mirror
// of MediaSubscriber for the Image360Frame type.
class Image360Subscriber
{
public:
    using FrameCallback = std::function<void(const Image360Frame& frame, std::int64_t recv_ns)>;

    Image360Subscriber() = default;
    ~Image360Subscriber();
    Image360Subscriber(const Image360Subscriber&) = delete;
    Image360Subscriber& operator=(const Image360Subscriber&) = delete;

    bool init(const SubscriberConfig& cfg);
    void close();

    int poll(const FrameCallback& cb);                          // non-blocking drain
    int wait_and_poll(const FrameCallback& cb, int timeout_ms); // block-then-drain
    int take_image(const ImageRead& read, const ImageCommit& commit);   // one copy instead of two, as in MediaSubscriber
    int wait_and_take_image(const ImageRead& read, const ImageCommit& commit, int timeout_ms);

    [[nodiscard]] bool data_sharing_active() const { return data_sharing_active_; }
    // DDS source_timestamp (system_clock epoch ns) of the last DELIVERED sample: when the producer's
    // write() ran. recv_ns − this = the transport hop; this − stamp_ms·1e6 = capture→publish upstream.
    [[nodiscard]] std::int64_t last_source_ns() const { return last_source_ns_; }

private:
    eprosima::fastdds::dds::DomainParticipant* participant_ = nullptr;
    eprosima::fastdds::dds::Subscriber*        subscriber_  = nullptr;
    eprosima::fastdds::dds::Topic*             topic_       = nullptr;
    eprosima::fastdds::dds::DataReader*        reader_      = nullptr;
    std::uint32_t participant_domain_id_ = 0;
    bool participant_shm_only_ = true;
    bool has_participant_ = false;
    bool data_sharing_active_ = false;
    std::int64_t last_source_ns_ = 0;
    std::unique_ptr<Image360Frame> scratch_;   // reused newest-frame copy (valid prefix only): heap, not stack
};

// One reader per LiDAR topic. The callback receives a const LidarFrame& valid only
// for the duration of the call (a loaned view into the SHM segment). Mirror of
// MediaSubscriber for the LidarFrame type — kept a separate concrete class so the
// ImageFrame MediaSubscriber that other agents forward-declare stays unchanged.
class LidarSubscriber
{
public:
    using FrameCallback = std::function<void(const LidarFrame& frame, std::int64_t recv_ns)>;

    LidarSubscriber() = default;
    ~LidarSubscriber();
    LidarSubscriber(const LidarSubscriber&) = delete;
    LidarSubscriber& operator=(const LidarSubscriber&) = delete;

    bool init(const SubscriberConfig& cfg);
    void close();

    int poll(const FrameCallback& cb);                          // non-blocking drain
    int wait_and_poll(const FrameCallback& cb, int timeout_ms); // block-then-drain

    [[nodiscard]] bool data_sharing_active() const { return data_sharing_active_; }
    // DDS source_timestamp (system_clock epoch ns) of the last DELIVERED sample: when the producer's
    // write() ran. recv_ns − this = the transport hop; this − stamp_ms·1e6 = capture→publish upstream.
    [[nodiscard]] std::int64_t last_source_ns() const { return last_source_ns_; }

    // How many publishers this reader is currently matched with. A successful init() only means the
    // reader was CREATED — it says nothing about whether the producer was ever discovered, so a
    // wedged SHM discovery port reads exactly like a healthy-but-idle sensor. This is the number
    // that tells the two apart, so a consumer can say "no publisher matched" instead of going quiet.
    [[nodiscard]] int matched_writers() const;

private:
    eprosima::fastdds::dds::DomainParticipant* participant_ = nullptr;
    eprosima::fastdds::dds::Subscriber*        subscriber_  = nullptr;
    eprosima::fastdds::dds::Topic*             topic_       = nullptr;
    eprosima::fastdds::dds::DataReader*        reader_      = nullptr;
    std::uint32_t participant_domain_id_ = 0;
    bool participant_shm_only_ = true;
    bool has_participant_ = false;
    bool data_sharing_active_ = false;
    std::int64_t last_source_ns_ = 0;
    std::unique_ptr<LidarFrame> scratch_;   // reused newest-frame copy (valid prefix only): heap, not stack
};

// One reader per IMU topic. The callback receives a const ImuFrame& valid only for the
// duration of the call. Mirror of LidarSubscriber for the small ImuFrame type (acc/gyro/
// mag/rpy scalars) so agents can consume the IMU media stream the same uniform way.
class ImuSubscriber
{
public:
    using FrameCallback = std::function<void(const ImuFrame& frame, std::int64_t recv_ns)>;

    ImuSubscriber() = default;
    ~ImuSubscriber();
    ImuSubscriber(const ImuSubscriber&) = delete;
    ImuSubscriber& operator=(const ImuSubscriber&) = delete;

    bool init(const SubscriberConfig& cfg);
    void close();

    int poll(const FrameCallback& cb);                          // non-blocking drain
    int wait_and_poll(const FrameCallback& cb, int timeout_ms); // block-then-drain

    [[nodiscard]] bool data_sharing_active() const { return data_sharing_active_; }
    // DDS source_timestamp (system_clock epoch ns) of the last DELIVERED sample: when the producer's
    // write() ran. recv_ns − this = the transport hop; this − stamp_ms·1e6 = capture→publish upstream.
    [[nodiscard]] std::int64_t last_source_ns() const { return last_source_ns_; }

private:
    eprosima::fastdds::dds::DomainParticipant* participant_ = nullptr;
    eprosima::fastdds::dds::Subscriber*        subscriber_  = nullptr;
    eprosima::fastdds::dds::Topic*             topic_       = nullptr;
    eprosima::fastdds::dds::DataReader*        reader_      = nullptr;
    std::uint32_t participant_domain_id_ = 0;
    bool participant_shm_only_ = true;
    bool has_participant_ = false;
    bool data_sharing_active_ = false;
    std::int64_t last_source_ns_ = 0;
};

// One reader per odometry topic. Same shape as ImuSubscriber, for the OdomFrame type.
class OdomSubscriber
{
public:
    using FrameCallback = std::function<void(const OdomFrame& frame, std::int64_t recv_ns)>;

    OdomSubscriber() = default;
    ~OdomSubscriber();
    OdomSubscriber(const OdomSubscriber&) = delete;
    OdomSubscriber& operator=(const OdomSubscriber&) = delete;

    bool init(const SubscriberConfig& cfg);
    void close();

    int poll(const FrameCallback& cb);                          // non-blocking drain
    int wait_and_poll(const FrameCallback& cb, int timeout_ms); // block-then-drain

    [[nodiscard]] bool data_sharing_active() const { return data_sharing_active_; }
    // DDS source_timestamp (system_clock epoch ns) of the last DELIVERED sample: when the producer's
    // write() ran. recv_ns − this = the transport hop; this − stamp_ms·1e6 = capture→publish upstream.
    [[nodiscard]] std::int64_t last_source_ns() const { return last_source_ns_; }

private:
    eprosima::fastdds::dds::DomainParticipant* participant_ = nullptr;
    eprosima::fastdds::dds::Subscriber*        subscriber_  = nullptr;
    eprosima::fastdds::dds::Topic*             topic_       = nullptr;
    eprosima::fastdds::dds::DataReader*        reader_      = nullptr;
    std::uint32_t participant_domain_id_ = 0;
    bool participant_shm_only_ = true;
    bool has_participant_ = false;
    bool data_sharing_active_ = false;
    std::int64_t last_source_ns_ = 0;
};

// ── Descriptor-driven subscriber factories ───────────────────────────────────
// THE single, shared way every agent brings up a media-plane consumer, so the
// initialization code is identical everywhere (easier maintenance). Each factory:
//   1. reads the producer's descriptor on `node_name` (verifies the sensor node +
//      stream exist — returns nullptr if not, so callers can fall back / retry),
//   2. takes the DDS domain + topic STRAIGHT from that descriptor (never config —
//      always the producer's dedicated media domain),
//   3. creates the typed subscriber and init()s it,
//   4. logs a uniform one-line result.
// Call from the MAIN thread once the graph is loaded (never from a free-running
// worker thread during the DSR join). Returns the ready subscriber, or nullptr.
template <class Graph>
[[nodiscard]] std::unique_ptr<LidarSubscriber>
make_lidar_subscriber_from_graph(Graph& graph, const std::string& node_name,
                                 const std::string& stream_key = "lidar")
{
    // Two DIFFERENT failures, and only one of them is news.
    //   node ABSENT  → this robot does not carry that sensor (p3bot.json has helios but no bpearl,
    //                  shadow.json has both). A permanent, expected state that no amount of waiting
    //                  changes, so return nullptr SILENTLY and let the caller — which knows whether
    //                  it needed that plane — say so once if it cares. Callers retry on a loop, so
    //                  speaking here means speaking for ever: robot_concept's monitor thread paces on
    //                  helios's 100 ms wait_and_poll and so re-asked for bpearl ~10×/s, swamping the
    //                  log on P3Bot.
    //   node PRESENT but no descriptor → the producer has not advertised yet. Transient and worth
    //                  reporting, so this one still speaks.
    if (not graph.has_node(node_name))
        return nullptr;
    auto desc = descriptor_from_graph(graph, node_name);
    auto cfg  = desc.has_value() ? desc->subscriber_config(stream_key) : std::nullopt;
    if (not cfg.has_value())
    {
        std::print(stderr, "[media] no '{}' stream descriptor on node '{}' — LiDAR subscriber not created\n",
                   stream_key, node_name);
        return nullptr;
    }
    auto sub = std::make_unique<LidarSubscriber>();
    if (not sub->init(*cfg))
    {
        std::print(stderr, "[media] LiDAR subscriber init FAILED (node '{}' topic '{}')\n",
                   node_name, cfg->topic_name);
        return nullptr;
    }
    std::print("[media] LiDAR subscriber up from '{}' descriptor: domain={} topic='{}'\n",
               node_name, cfg->domain_id, cfg->topic_name);
    return sub;
}

// The sensor model the producer advertised on `node_name`'s media descriptor, or nullopt (no node, no
// attribute, unparsable, or no model / version 0).
template <class Graph>
[[nodiscard]] std::optional<SensorModel>
sensor_model_from_graph(Graph& graph, std::string_view node_name)
{
    auto node = graph.get_node(std::string(node_name));
    if (not node.has_value()) return std::nullopt;
    const auto& attrs = node->attrs();
    auto it = attrs.find(MEDIA_DESCRIPTOR_ATTR);
    if (it == attrs.end()) return std::nullopt;
    try { return sensor_model_from_json(it->second.str()); }
    catch (...) { return std::nullopt; }
}

template <class Graph>
[[nodiscard]] std::unique_ptr<MediaSubscriber>
make_image_subscriber_from_graph(Graph& graph, const std::string& node_name,
                                 const std::string& stream_key)
{
    auto desc = descriptor_from_graph(graph, node_name);
    auto cfg  = desc.has_value() ? desc->subscriber_config(stream_key) : std::nullopt;
    if (not cfg.has_value())
    {
        std::print(stderr, "[media] no '{}' stream descriptor on node '{}' — image subscriber not created\n",
                   stream_key, node_name);
        return nullptr;
    }
    auto sub = std::make_unique<MediaSubscriber>();
    if (not sub->init(*cfg))
    {
        std::print(stderr, "[media] image subscriber init FAILED (node '{}' topic '{}')\n",
                   node_name, cfg->topic_name);
        return nullptr;
    }
    std::print("[media] image subscriber up from '{}' descriptor ('{}'): domain={} topic='{}'\n",
               node_name, stream_key, cfg->domain_id, cfg->topic_name);
    return sub;
}

template <class Graph>
[[nodiscard]] std::unique_ptr<Image360Subscriber>
make_image360_subscriber_from_graph(Graph& graph, const std::string& node_name,
                                    const std::string& stream_key)
{
    auto desc = descriptor_from_graph(graph, node_name);
    auto cfg  = desc.has_value() ? desc->subscriber_config(stream_key) : std::nullopt;
    if (not cfg.has_value())
    {
        std::print(stderr, "[media] no '{}' stream descriptor on node '{}' — image360 subscriber not created\n",
                   stream_key, node_name);
        return nullptr;
    }
    auto sub = std::make_unique<Image360Subscriber>();
    if (not sub->init(*cfg))
    {
        std::print(stderr, "[media] image360 subscriber init FAILED (node '{}' topic '{}')\n",
                   node_name, cfg->topic_name);
        return nullptr;
    }
    std::print("[media] image360 subscriber up from '{}' descriptor ('{}'): domain={} topic='{}'\n",
               node_name, stream_key, cfg->domain_id, cfg->topic_name);
    return sub;
}

template <class Graph>
[[nodiscard]] std::unique_ptr<ImuSubscriber>
make_imu_subscriber_from_graph(Graph& graph, const std::string& node_name,
                               const std::string& stream_key = "imu")
{
    auto desc = descriptor_from_graph(graph, node_name);
    auto cfg  = desc.has_value() ? desc->subscriber_config(stream_key) : std::nullopt;
    if (not cfg.has_value())
    {
        std::print(stderr, "[media] no '{}' stream descriptor on node '{}' — IMU subscriber not created\n",
                   stream_key, node_name);
        return nullptr;
    }
    auto sub = std::make_unique<ImuSubscriber>();
    if (not sub->init(*cfg))
    {
        std::print(stderr, "[media] IMU subscriber init FAILED (node '{}' topic '{}')\n",
                   node_name, cfg->topic_name);
        return nullptr;
    }
    std::print("[media] IMU subscriber up from '{}' descriptor ('{}'): domain={} topic='{}'\n",
               node_name, stream_key, cfg->domain_id, cfg->topic_name);
    return sub;
}

template <class Graph>
[[nodiscard]] std::unique_ptr<OdomSubscriber>
make_odom_subscriber_from_graph(Graph& graph, const std::string& node_name,
                               const std::string& stream_key = "odom")
{
    auto desc = descriptor_from_graph(graph, node_name);
    auto cfg  = desc.has_value() ? desc->subscriber_config(stream_key) : std::nullopt;
    if (not cfg.has_value())
    {
        std::print(stderr, "[media] no '{}' stream descriptor on node '{}' — odom subscriber not created\n",
                   stream_key, node_name);
        return nullptr;
    }
    auto sub = std::make_unique<OdomSubscriber>();
    if (not sub->init(*cfg))
    {
        std::print(stderr, "[media] odom subscriber init FAILED (node '{}' topic '{}')\n",
                   node_name, cfg->topic_name);
        return nullptr;
    }
    std::print("[media] odom subscriber up from '{}' descriptor ('{}'): domain={} topic='{}'\n",
               node_name, stream_key, cfg->domain_id, cfg->topic_name);
    return sub;
}

}  // namespace rc::media
