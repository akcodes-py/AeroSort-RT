#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct FramePackHeader {
    uint32_t magic;
    uint32_t num_cams;
    uint32_t num_frames;
    uint32_t width;
    uint32_t height;
    uint32_t channels;
};

struct FrameDataset {
    FramePackHeader header{};
    std::vector<uint8_t> data;

    size_t frame_bytes() const {
        return static_cast<size_t>(header.width) * header.height * header.channels;
    }

    const uint8_t* frame_ptr(uint32_t cam, uint32_t t) const {
        size_t idx = (static_cast<size_t>(cam) * header.num_frames + t) * frame_bytes();
        return data.data() + idx;
    }
};

FrameDataset load_frames_bin(const std::string& path);
