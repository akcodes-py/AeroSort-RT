#include "diverter_sim.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>

namespace {
constexpr float kPxPerMeter = 600.0f;
constexpr float kFps = 60.0f;
constexpr float kFrameMs = 1000.0f / kFps;
constexpr float kSlaMaxMs = 15.0f;
constexpr float kTriggerMinX = 980.0f;
constexpr float kTriggerMaxX = 1070.0f;
constexpr int kMaxMissedFrames = 5;

float box_iou(const Detection& d, const Track& t) {
    float ix1 = std::max(d.x1, t.x1);
    float iy1 = std::max(d.y1, t.y1);
    float ix2 = std::min(d.x2, t.x2);
    float iy2 = std::min(d.y2, t.y2);
    float iw = std::max(0.0f, ix2 - ix1);
    float ih = std::max(0.0f, iy2 - iy1);
    float inter = iw * ih;
    float area_d = std::max(0.0f, d.x2 - d.x1) * std::max(0.0f, d.y2 - d.y1);
    float area_t = std::max(0.0f, t.x2 - t.x1) * std::max(0.0f, t.y2 - t.y1);
    float uni = area_d + area_t - inter;
    return (uni > 1e-6f) ? (inter / uni) : 0.0f;
}
}  // namespace

DiverterSimulator::DiverterSimulator(int num_cams, float diverter_x_px)
    : num_cams_(num_cams), diverter_x_px_(diverter_x_px), tracks_(num_cams) {}

void DiverterSimulator::update(
    int cam_id,
    int frame_idx,
    const Detection* dets,
    int count,
    float e2e_latency_ms) {
    auto& cam_tracks = tracks_[cam_id];

    // Prune stale tracks beyond max_missed_frames or off the right edge
    cam_tracks.erase(
        std::remove_if(cam_tracks.begin(), cam_tracks.end(),
                       [](const Track& t) { return t.missed_frames > kMaxMissedFrames || t.x1 > 1290.0f; }),
        cam_tracks.end());

    bool fired_this_frame = false;
    std::vector<bool> track_matched(cam_tracks.size(), false);

    for (int i = 0; i < count; ++i) {
        const Detection& d = dets[i];
        float cx = 0.5f * (d.x1 + d.x2);
        float cy = 0.5f * (d.y1 + d.y2);

        int best_idx = -1;
        float best_score = 0.0f;

        for (size_t j = 0; j < cam_tracks.size(); ++j) {
            if (track_matched[j] || cam_tracks[j].cls != d.cls) continue;
            float pred_cx = cam_tracks[j].cx + cam_tracks[j].vx_px_per_frame;
            float iou = box_iou(d, cam_tracks[j]);
            float dy = std::fabs(cy - cam_tracks[j].cy);
            float dx = std::fabs(cx - pred_cx);
            if (iou > 0.12f || (dy < 45.0f && dx < 55.0f)) {
                float match_score = iou + (1.0f / (1.0f + dy + dx));
                if (match_score > best_score) {
                    best_score = match_score;
                    best_idx = static_cast<int>(j);
                }
            }
        }

        if (best_idx >= 0) {
            track_matched[best_idx] = true;
            Track& tr = cam_tracks[best_idx];
            int dt = std::max(1, frame_idx - tr.last_frame);
            float inst_vx = (cx - tr.cx) / static_cast<float>(dt);
            if (inst_vx > 5.0f && inst_vx < 45.0f) {
                tr.vx_px_per_frame = 0.7f * tr.vx_px_per_frame + 0.3f * inst_vx;
            }
            tr.x1 = d.x1;
            tr.y1 = d.y1;
            tr.x2 = d.x2;
            tr.y2 = d.y2;
            tr.cx = cx;
            tr.cy = cy;
            tr.score = d.score;
            tr.last_frame = frame_idx;
            tr.missed_frames = 0;
        } else {
            Track nt{};
            nt.id = next_track_id_++;
            nt.cls = d.cls;
            nt.x1 = d.x1;
            nt.y1 = d.y1;
            nt.x2 = d.x2;
            nt.y2 = d.y2;
            nt.cx = cx;
            nt.cy = cy;
            nt.score = d.score;
            nt.vx_px_per_frame = 20.0f;  // 2.0 m/s prior at 600 px/m, 60 FPS
            nt.last_frame = frame_idx;
            nt.missed_frames = 0;
            nt.triggered = false;
            cam_tracks.push_back(nt);
            track_matched.push_back(true);
        }
    }

    // Constant-velocity prediction for missed tracks (anti-flicker up to kMaxMissedFrames)
    for (size_t j = 0; j < cam_tracks.size(); ++j) {
        if (!track_matched[j]) {
            Track& tr = cam_tracks[j];
            tr.missed_frames++;
            tr.x1 += tr.vx_px_per_frame;
            tr.x2 += tr.vx_px_per_frame;
            tr.cx += tr.vx_px_per_frame;
        }
    }

    // Trigger check + export render boxes for all active tracks within max_missed_frames
    for (auto& tr : cam_tracks) {
        if (tr.missed_frames > kMaxMissedFrames) continue;

        bool fired_now = false;
        if (!tr.triggered && tr.cx >= kTriggerMinX && tr.cx <= kTriggerMaxX) {
            tr.triggered = true;
            fired_this_frame = true;
            fired_now = true;
            float vx_mps = (tr.vx_px_per_frame * kFps) / kPxPerMeter;
            float dist_px = std::max(0.0f, diverter_x_px_ - tr.cx);
            float t_arrive_ms = (dist_px / std::max(1.0f, tr.vx_px_per_frame)) * kFrameMs;
            bool sla_ok = (e2e_latency_ms <= kSlaMaxMs);

            events_.push_back(DiverterEvent{
                cam_id,
                frame_idx,
                tr.id,
                tr.cls,
                tr.cx,
                tr.cy,
                vx_mps,
                t_arrive_ms,
                e2e_latency_ms,
                sla_ok,
            });
        }

        render_tracks_.push_back(TrackRenderBox{
            frame_idx,
            cam_id,
            tr.id,
            tr.cls,
            tr.score,
            tr.x1,
            tr.y1,
            tr.x2,
            tr.y2,
            tr.missed_frames > 0,
            fired_now || tr.triggered,
        });
    }

    FrameDetRecord rec;
    rec.cam_id = cam_id;
    rec.frame_idx = frame_idx;
    rec.detections.assign(dets, dets + count);
    rec.diverter_fired = fired_this_frame;
    frame_records_.push_back(std::move(rec));
}

int DiverterSimulator::sla_passes() const {
    int ok = 0;
    for (const auto& e : events_) {
        if (e.sla_pass) ok++;
    }
    return ok;
}

double DiverterSimulator::sla_pass_rate() const {
    if (events_.empty()) return 100.0;
    return 100.0 * static_cast<double>(sla_passes()) / static_cast<double>(events_.size());
}

void DiverterSimulator::write_json(const std::string& path) const {
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream ofs(path);
    ofs << std::fixed << std::setprecision(3);
    ofs << "{\n"
        << "  \"diverter_x_px\": " << diverter_x_px_ << ",\n"
        << "  \"sla_max_ms\": " << kSlaMaxMs << ",\n"
        << "  \"total_triggers\": " << events_.size() << ",\n"
        << "  \"sla_passes\": " << sla_passes() << ",\n"
        << "  \"sla_pass_rate_pct\": " << sla_pass_rate() << ",\n"
        << "  \"events\": [\n";
    for (size_t i = 0; i < events_.size(); ++i) {
        const auto& e = events_[i];
        ofs << "    {\"cam\": " << e.cam_id
            << ", \"frame\": " << e.frame_idx
            << ", \"track_id\": " << e.track_id
            << ", \"class\": \"" << waste_class_name(e.cls) << "\""
            << ", \"cx\": " << e.cx
            << ", \"cy\": " << e.cy
            << ", \"velocity_mps\": " << e.velocity_mps
            << ", \"t_arrive_ms\": " << e.t_arrive_ms
            << ", \"e2e_latency_ms\": " << e.e2e_latency_ms
            << ", \"sla_pass\": " << (e.sla_pass ? "true" : "false") << "}";
        ofs << (i + 1 < events_.size() ? ",\n" : "\n");
    }
    ofs << "  ],\n"
        << "  \"frames\": [\n";
    for (size_t i = 0; i < frame_records_.size(); ++i) {
        const auto& fr = frame_records_[i];
        ofs << "    {\"cam\": " << fr.cam_id
            << ", \"frame\": " << fr.frame_idx
            << ", \"diverter_fired\": " << (fr.diverter_fired ? "true" : "false")
            << ", \"dets\": [";
        for (size_t j = 0; j < fr.detections.size(); ++j) {
            const auto& d = fr.detections[j];
            ofs << "{\"x1\":" << d.x1 << ",\"y1\":" << d.y1
                << ",\"x2\":" << d.x2 << ",\"y2\":" << d.y2
                << ",\"score\":" << d.score
                << ",\"cls\":\"" << waste_class_name(d.cls) << "\"}";
            if (j + 1 < fr.detections.size()) ofs << ",";
        }
        ofs << "]}";
        ofs << (i + 1 < frame_records_.size() ? ",\n" : "\n");
    }
    ofs << "  ]\n}\n";
}

void DiverterSimulator::write_tracks_json(const std::string& path) const {
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream ofs(path);
    ofs << std::fixed << std::setprecision(2);
    ofs << "{\n"
        << "  \"diverter_x_px\": " << diverter_x_px_ << ",\n"
        << "  \"tracks\": [\n";
    for (size_t i = 0; i < render_tracks_.size(); ++i) {
        const auto& tb = render_tracks_[i];
        ofs << "    {\"frame\":" << tb.frame_idx
            << ",\"cam\":" << tb.cam_id
            << ",\"track_id\":" << tb.track_id
            << ",\"class\":\"" << waste_class_name(tb.cls) << "\""
            << ",\"conf\":" << tb.conf
            << ",\"x1\":" << tb.x1
            << ",\"y1\":" << tb.y1
            << ",\"x2\":" << tb.x2
            << ",\"y2\":" << tb.y2
            << ",\"predicted\":" << (tb.predicted ? "true" : "false")
            << ",\"triggered\":" << (tb.triggered ? "true" : "false") << "}";
        ofs << (i + 1 < render_tracks_.size() ? ",\n" : "\n");
    }
    ofs << "  ]\n}\n";
}
