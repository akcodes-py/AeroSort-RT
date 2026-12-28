#pragma once

#include "postprocess.cuh"
#include <string>
#include <vector>

struct Track {
    int id;
    int cls;
    float x1, y1, x2, y2;
    float cx, cy;
    float score;
    float vx_px_per_frame;
    int last_frame;
    int missed_frames;
    bool triggered;
};

struct DiverterEvent {
    int cam_id;
    int frame_idx;
    int track_id;
    int cls;
    float cx;
    float cy;
    float velocity_mps;
    float t_arrive_ms;
    float e2e_latency_ms;
    bool sla_pass;
};

struct TrackRenderBox {
    int frame_idx;
    int cam_id;
    int track_id;
    int cls;
    float conf;
    float x1, y1, x2, y2;
    bool predicted;
    bool triggered;
};

struct FrameDetRecord {
    int cam_id;
    int frame_idx;
    std::vector<Detection> detections;
    bool diverter_fired;
};

class DiverterSimulator {
public:
    explicit DiverterSimulator(int num_cams, float diverter_x_px = 1050.0f);

    void update(int cam_id, int frame_idx, const Detection* dets, int count, float e2e_latency_ms);
    void write_json(const std::string& path) const;
    void write_tracks_json(const std::string& path) const;

    int total_triggers() const { return static_cast<int>(events_.size()); }
    int sla_passes() const;
    double sla_pass_rate() const;

private:
    int num_cams_;
    float diverter_x_px_;
    int next_track_id_ = 1;
    std::vector<std::vector<Track>> tracks_;
    std::vector<DiverterEvent> events_;
    std::vector<FrameDetRecord> frame_records_;
    std::vector<TrackRenderBox> render_tracks_;
};
