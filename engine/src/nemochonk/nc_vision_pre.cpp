// engine/src/nemochonk/nc_vision_pre.cpp - picture decoding and Pixtral preprocessing (host side).
#include "nc_vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#include "../../third_party/stb/stb_image.h"

namespace strata::nemochonk {
namespace {

// Pillow's Resample.c for 8-bit images: bicubic (a = -0.5), support scaled by the downscale factor (antialias),
// 22-bit fixed-point taps, horizontal pass then vertical pass, each rounded to uint8.
constexpr int kPrecisionBits = 32 - 8 - 2;

double bicubic(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

struct Taps {
    int ksize = 0;
    std::vector<int> bounds;  // per output pixel: first input index, count
    std::vector<int> k;       // per output pixel: ksize fixed-point weights
};

Taps precompute(int in_size, int out_size) {
    const double scale = (double)in_size / out_size;
    const double filterscale = std::max(scale, 1.0);
    const double support = 2.0 * filterscale;
    Taps t;
    t.ksize = (int)std::ceil(support) * 2 + 1;
    t.bounds.resize((size_t)out_size * 2);
    t.k.assign((size_t)out_size * t.ksize, 0);
    std::vector<double> w((size_t)t.ksize);
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        const double ss = 1.0 / filterscale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        double ww = 0.0;
        for (int x = 0; x < xmax; ++x) {
            w[(size_t)x] = bicubic((x + xmin - center + 0.5) * ss);
            ww += w[(size_t)x];
        }
        for (int x = 0; x < xmax; ++x) {
            const double v = ww != 0.0 ? w[(size_t)x] / ww : w[(size_t)x];
            t.k[(size_t)xx * t.ksize + x] = (int)(v < 0 ? std::trunc(-0.5 + v * (1 << kPrecisionBits))
                                                        : std::trunc(0.5 + v * (1 << kPrecisionBits)));
        }
        t.bounds[(size_t)xx * 2] = xmin;
        t.bounds[(size_t)xx * 2 + 1] = xmax;
    }
    return t;
}

uint8_t clip8(int64_t v) {
    v >>= kPrecisionBits;
    return (uint8_t)std::clamp<int64_t>(v, 0, 255);
}

// RGB interleaved, Pillow's order: horizontal first, then vertical.
void resize_rgb(const uint8_t* src, int sw, int sh, std::vector<uint8_t>& dst, int dw, int dh) {
    std::vector<uint8_t> tmp;
    const uint8_t* cur = src;
    int cw = sw;
    if (dw != sw) {
        const Taps t = precompute(sw, dw);
        tmp.resize((size_t)dw * sh * 3);
        for (int y = 0; y < sh; ++y)
            for (int x = 0; x < dw; ++x) {
                const int xmin = t.bounds[(size_t)x * 2], n = t.bounds[(size_t)x * 2 + 1];
                const int* k = &t.k[(size_t)x * t.ksize];
                for (int c = 0; c < 3; ++c) {
                    int64_t s = 1 << (kPrecisionBits - 1);
                    for (int i = 0; i < n; ++i) s += (int64_t)src[((size_t)y * sw + xmin + i) * 3 + c] * k[i];
                    tmp[((size_t)y * dw + x) * 3 + c] = clip8(s);
                }
            }
        cur = tmp.data();
        cw = dw;
    }
    if (dh == sh) {
        dst.assign(cur, cur + (size_t)cw * sh * 3);
        return;
    }
    const Taps t = precompute(sh, dh);
    dst.resize((size_t)cw * dh * 3);
    for (int y = 0; y < dh; ++y) {
        const int ymin = t.bounds[(size_t)y * 2], n = t.bounds[(size_t)y * 2 + 1];
        const int* k = &t.k[(size_t)y * t.ksize];
        for (int x = 0; x < cw; ++x)
            for (int c = 0; c < 3; ++c) {
                int64_t s = 1 << (kPrecisionBits - 1);
                for (int i = 0; i < n; ++i) s += (int64_t)cur[((size_t)(ymin + i) * cw + x) * 3 + c] * k[i];
                dst[((size_t)y * cw + x) * 3 + c] = clip8(s);
            }
    }
}

int ceil_to(float x, int f) { return (int)std::ceil(x / (float)f) * f; }

} // namespace

NcVisionGrid nc_vision_grid(const NcVisionHparams& hp, const NcVisionImage& img) {
    const int unit = hp.patch * hp.merge;
    return {img.w / unit, img.h / unit};
}

bool nc_vision_prepare(const NcVisionHparams& hp, const uint8_t* bytes, size_t n, NcVisionImage& out, std::string& err) {
    int w = 0, h = 0, comp = 0;
    uint8_t* rgb = stbi_load_from_memory(bytes, (int)n, &w, &h, &comp, 3);
    if (!rgb) {
        err = std::string("cannot decode picture: ") + stbi_failure_reason();
        return false;
    }
    // Target size (llama.cpp mtmd longest-edge preprocessor): fit the longest edge, round each side up to the unit.
    const int unit = hp.patch * hp.merge;
    const int longest = std::min(hp.image_size, std::max(w, h));
    const float scale = std::min((float)longest / w, (float)longest / h);
    const int tw = ceil_to(w * scale, unit), th = ceil_to(h * scale, unit);
    // Resize keeping the aspect ratio, centred on black.
    const float fit = std::min((float)tw / w, (float)th / h);
    const int nw = std::min((int)std::ceil(w * fit), tw), nh = std::min((int)std::ceil(h * fit), th);
    std::vector<uint8_t> resized;
    if (nw == w && nh == h) resized.assign(rgb, rgb + (size_t)w * h * 3);
    else resize_rgb(rgb, w, h, resized, nw, nh);
    stbi_image_free(rgb);

    out.w = tw;
    out.h = th;
    out.chw.assign((size_t)3 * tw * th, 0.0f);
    const int ox = (tw - nw) / 2, oy = (th - nh) / 2;
    for (int c = 0; c < 3; ++c) {
        const float pad = (0.0f - hp.mean[c]) / hp.std[c];
        float* plane = out.chw.data() + (size_t)c * tw * th;
        std::fill(plane, plane + (size_t)tw * th, pad);
        for (int y = 0; y < nh; ++y)
            for (int x = 0; x < nw; ++x) {
                const float v = resized[((size_t)y * nw + x) * 3 + c] / 255.0f;
                plane[(size_t)(y + oy) * tw + x + ox] = (v - hp.mean[c]) / hp.std[c];
            }
    }
    return true;
}

} // namespace strata::nemochonk
