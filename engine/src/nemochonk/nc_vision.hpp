// engine/src/nemochonk/nc_vision.hpp - Pixtral image encoder for Mistral 5 NemoChonk (mmproj GGUF, projector "pixtral").
//
// Picture -> [IMG] / [IMG_BREAK] embedding rows for the text model:
//   decode (stb) -> Pillow bicubic resize into a multiple of patch*merge, centred on black (llama.cpp mtmd's
//   longest-edge preprocessor) -> CLIP mean/std -> 14x14 patch conv -> RMSNorm -> 30 ViT blocks (2D RoPE, SwiGLU)
//   -> RMSNorm -> 2x2 patch merger -> GELU MLP -> one row per merged patch, plus the mmproj's [IMG_BREAK] row after
//   every row of patches except the last.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcVisionHparams {
    int image_size = 1540;   // longest edge after resizing
    int patch = 14;
    int merge = 2;           // spatial merge (2x2)
    int width = 2048;        // ViT hidden size
    int ffn = 6144;
    int layers = 30;
    int heads = 16;
    int out_dim = 3072;      // text model hidden size
    float eps = 1e-5f;
    float rope_theta = 10000.0f;
    float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    float std[3] = {0.26862954f, 0.26130258f, 0.27577711f};
};

// A picture ready for the encoder: planar RGB floats, normalised, h and w multiples of patch*merge.
struct NcVisionImage {
    int w = 0, h = 0;
    std::vector<float> chw;  // [3][h][w]
};

// Decode an encoded picture (PNG / JPEG / BMP / GIF first frame) and prepare it for the encoder.
bool nc_vision_prepare(const NcVisionHparams& hp, const uint8_t* bytes, size_t n, NcVisionImage& out, std::string& err);

// Embedding rows an image of this size produces, and its merged-patch grid.
struct NcVisionGrid {
    int cols = 0, rows = 0;  // merged patches per row / per column
    int n_rows_out() const { return cols * rows + rows - 1; }
};
NcVisionGrid nc_vision_grid(const NcVisionHparams& hp, const NcVisionImage& img);

class NcVisionEncoder {
public:
    NcVisionEncoder();
    ~NcVisionEncoder();
    NcVisionEncoder(const NcVisionEncoder&) = delete;
    NcVisionEncoder& operator=(const NcVisionEncoder&) = delete;

    // Load the mmproj GGUF: block weights into pinned host memory (streamed to `device` per picture), the rest and
    // the work buffers for the largest picture onto `device`, so that the text engine, loaded afterwards, plans its
    // expert cache around them.
    bool load(const std::string& mmproj_path, int device, std::string& err);
    const NcVisionHparams& hparams() const { return hp_; }
    size_t device_bytes() const;  // GPU memory held: resident weights, two streamed block slots, work buffers
    size_t pinned_bytes() const;  // pinned host memory holding the streamed block weights

    // Encode one prepared picture. Appends grid.n_rows_out() BF16 rows of hparams().out_dim to `rows_bf16`.
    bool encode(const NcVisionImage& img, std::vector<uint16_t>& rows_bf16, NcVisionGrid& grid, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    NcVisionHparams hp_;
};

} // namespace strata::nemochonk
