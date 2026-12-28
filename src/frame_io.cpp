#include "frame_io.h"
#include <cstdio>
#include <stdexcept>

FrameDataset load_frames_bin(const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        throw std::runtime_error("Failed to open frame pack: " + path);
    }

    FrameDataset ds;
    if (std::fread(&ds.header, sizeof(FramePackHeader), 1, fp) != 1) {
        std::fclose(fp);
        throw std::runtime_error("Failed to read header from: " + path);
    }

    constexpr uint32_t kExpectedMagic = 0x57535434u;  // "WST4"
    if (ds.header.magic != kExpectedMagic) {
        std::fclose(fp);
        throw std::runtime_error("Invalid magic in frame pack: " + path);
    }

    size_t total_frames = static_cast<size_t>(ds.header.num_cams) * ds.header.num_frames;
    size_t total_bytes = total_frames * ds.frame_bytes();
    ds.data.resize(total_bytes);

    size_t read_bytes = std::fread(ds.data.data(), 1, total_bytes, fp);
    std::fclose(fp);
    if (read_bytes != total_bytes) {
        throw std::runtime_error("Truncated frame pack: " + path);
    }
    return ds;
}
