// engine/src/nemochonk/nc_vision.cu - Pixtral image encoder (see nc_vision.hpp). The 30 ViT blocks' BF16 matrices live
// in pinned host memory and stream to two device slots, block l+1 copying while block l computes; norms, the patch
// embedding and the projector stay on the GPU. The residual stream, norms, softmax and the patch embedding run in FP32.
// GEMMs go through cuBLAS / hipBLAS.
#include "nc_vision.hpp"

#include "nc_gguf.hpp"
#include "nc_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>

namespace strata::nemochonk {
namespace {

#define NCV_CHECK(call)                                                                   \
    do {                                                                                  \
        cudaError_t e_ = (call);                                                          \
        if (e_ != cudaSuccess) {                                                          \
            err = std::string("vision: ") + #call + ": " + cudaGetErrorString(e_);        \
            return false;                                                                 \
        }                                                                                 \
    } while (0)
#define NCV_BLAS(call)                                                                    \
    do {                                                                                  \
        if ((call) != CUBLAS_STATUS_SUCCESS) { err = std::string("vision: ") + #call; return false; } \
    } while (0)

constexpr int kQChunk = 128;     // query rows per attention chunk
constexpr int kFfnChunk = 1024;  // patch rows per FFN chunk

template <typename TOut>
__global__ void k_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w, TOut* __restrict__ y,
                              int W, float eps) {
    const float* xr = x + (size_t)blockIdx.x * W;
    __shared__ float s_part[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < W; i += blockDim.x) ss += xr[i] * xr[i];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if ((threadIdx.x & 31) == 0) s_part[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? s_part[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (threadIdx.x == 0) s_part[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(s_part[0] / W + eps);
    TOut* yr = y + (size_t)blockIdx.x * W;
    for (int i = threadIdx.x; i < W; i += blockDim.x) yr[i] = (TOut)(xr[i] * inv * w[i]);
}

// 2D RoPE as llama.cpp's build_rope_2d(interleave_freq = true), rotating adjacent pairs: pairs 0..D/4-1 turn with the
// patch row at base^(-2i/(D/2)), pairs D/4..D/2-1 with the patch column at base^(-2i/(D/2) - 2/D).
__global__ void k_rope2d(__nv_bfloat16* __restrict__ x, int N, int heads, int D, int grid_w, float log_base) {
    const int half_pairs = D / 4;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)N * heads * (D / 2);
    if (idx >= total) return;
    const int p = (int)(idx % (D / 2));
    const int64_t nh = idx / (D / 2);
    const int n = (int)(nh / heads);
    const bool col = p >= half_pairs;
    const int i = col ? p - half_pairs : p;
    const float pos = (float)(col ? n % grid_w : n / grid_w);
    const float expo = -2.0f * (float)i / (float)(D / 2) - (col ? 2.0f / (float)D : 0.0f);
    const float ang = pos * expf(expo * log_base);
    float s, c;
    sincosf(ang, &s, &c);
    __nv_bfloat16* v = x + nh * D + 2 * p;
    const float x0 = __bfloat162float(v[0]), x1 = __bfloat162float(v[1]);
    v[0] = __float2bfloat16(x0 * c - x1 * s);
    v[1] = __float2bfloat16(x0 * s + x1 * c);
}

__global__ void k_softmax_rows(const float* __restrict__ s, __nv_bfloat16* __restrict__ p, int n) {
    const float* row = s + (size_t)blockIdx.x * n;
    __nv_bfloat16* out = p + (size_t)blockIdx.x * n;
    __shared__ float s_red[32];
    __shared__ float s_bcast;
    const int nwarps = blockDim.x >> 5, lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, row[i]);
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    if (lane == 0) s_red[wid] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = s_red[0];
        for (int w = 1; w < nwarps; ++w) v = fmaxf(v, s_red[w]);
        s_bcast = v;
    }
    __syncthreads();
    m = s_bcast;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += expf(row[i] - m);
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    __syncthreads();
    if (lane == 0) s_red[wid] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = 0.0f;
        for (int w = 0; w < nwarps; ++w) v += s_red[w];
        s_bcast = 1.0f / v;
    }
    __syncthreads();
    const float inv = s_bcast;
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = __float2bfloat16(expf(row[i] - m) * inv);
}

__global__ void k_silu_mul(__nv_bfloat16* __restrict__ g, const __nv_bfloat16* __restrict__ u, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = __bfloat162float(g[i]);
    g[i] = __float2bfloat16(a / (1.0f + expf(-a)) * __bfloat162float(u[i]));
}

__global__ void k_gelu_erf(__nv_bfloat16* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = __bfloat162float(x[i]);
    x[i] = __float2bfloat16(0.5f * a * (1.0f + erff(a * 0.70710678f)));
}

// torch unfold(kernel = stride = 2) order: feature = ch * 4 + ki * 2 + kj.
__global__ void k_merge_gather(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y,
                               int W, int gw, int cols, int64_t total) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int f = (int)(idx % (4 * W));
    const int64_t t = idx / (4 * W);
    const int ch = f >> 2, ki = (f >> 1) & 1, kj = f & 1;
    const int r = (int)(t / cols), c = (int)(t % cols);
    y[idx] = x[((int64_t)(2 * r + ki) * gw + (2 * c + kj)) * W + ch];
}

inline unsigned blocks_for(int64_t n, int bs) { return (unsigned)((n + bs - 1) / bs); }

uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

} // namespace

struct NcVisionEncoder::Impl {
    int device = 0;
    cublasHandle_t blas = nullptr;
    cudaStream_t stream = nullptr, copy_stream = nullptr;
    cudaEvent_t copied[2] = {nullptr, nullptr}, used[2] = {nullptr, nullptr};
    std::vector<void*> allocs;
    size_t device_bytes = 0, pinned_bytes = 0;

    // Streamed block matrices, in this order inside a block's pinned copy and inside a device slot.
    enum Mat { Q, K, V, O, GATE, UP, DOWN, kMats };
    size_t mat_off[kMats + 1] = {};  // element offsets; mat_off[kMats] = elements per block
    uint16_t* host_blocks = nullptr; // pinned, [layers][mat_off[kMats]] BF16
    __nv_bfloat16* slot[2] = {nullptr, nullptr};
    std::vector<float*> ln1, ln2;    // resident

    float* patch_w = nullptr;   // [width][3*patch*patch], FP32
    float* pre_ln = nullptr;
    float* mm_norm = nullptr;
    __nv_bfloat16 *merger = nullptr, *mm1 = nullptr, *mm2 = nullptr;
    std::vector<uint16_t> img_break;  // [out_dim] BF16 bits

    int max_patches = 0;
    float *patches = nullptr, *h = nullptr, *tmp = nullptr, *scores = nullptr;
    __nv_bfloat16 *xn = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *ao = nullptr;
    __nv_bfloat16 *g = nullptr, *u = nullptr, *probs = nullptr;
    __nv_bfloat16 *mg = nullptr, *m1 = nullptr, *p1 = nullptr, *p2 = nullptr;

    ~Impl() {
        if (blas) cublasDestroy(blas);
        for (cudaEvent_t e : {copied[0], copied[1], used[0], used[1]}) if (e) cudaEventDestroy(e);
        if (stream) cudaStreamDestroy(stream);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        for (void* p : allocs) cudaFree(p);
        if (host_blocks) cudaFreeHost(host_blocks);
    }

    template <typename T>
    bool alloc(T*& p, size_t count, std::string& err) {
        NCV_CHECK(cudaMalloc(&p, count * sizeof(T)));
        allocs.push_back(p);
        device_bytes += count * sizeof(T);
        return true;
    }

    // Tensor (any GGUF float type) -> BF16 bits at dst.
    static bool read_bf16(const NcGgufDir& g, const std::string& name, size_t count, uint16_t* dst, std::string& err) {
        const GgufTensorInfo* ti = g.find(name);
        if (!ti) { err = "vision: missing tensor " + name; return false; }
        if (ti->qtype == NcQuantType::BF16) return g.read_tensor(name, dst, count * 2, err);
        std::vector<float> f;
        if (!g.read_tensor_f32(name, f, err)) return false;
        if (f.size() != count) { err = "vision: unexpected size of " + name; return false; }
        for (size_t i = 0; i < count; ++i) dst[i] = f32_to_bf16_bits(f[i]);
        return true;
    }

    bool upload_f32(const NcGgufDir& g, const std::string& name, size_t count, float*& dst, std::string& err) {
        std::vector<float> host;
        if (!g.read_tensor_f32(name, host, err)) return false;
        if (host.size() != count) { err = "vision: unexpected size of " + name; return false; }
        if (!alloc(dst, count, err)) return false;
        NCV_CHECK(cudaMemcpy(dst, host.data(), count * 4, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_bf16(const NcGgufDir& g, const std::string& name, size_t count, __nv_bfloat16*& dst, std::string& err) {
        std::vector<uint16_t> host(count);
        if (!read_bf16(g, name, count, host.data(), err)) return false;
        if (!alloc(dst, count, err)) return false;
        NCV_CHECK(cudaMemcpy(dst, host.data(), count * 2, cudaMemcpyHostToDevice));
        return true;
    }

    const __nv_bfloat16* mat(int s, Mat m) const { return slot[s] + mat_off[m]; }

    // Queue block l's matrices into slot l % 2 once the compute stream is done with that slot.
    bool stream_block(int l, std::string& err) {
        const int s = l & 1;
        const size_t n = mat_off[kMats];
        NCV_CHECK(cudaStreamWaitEvent(copy_stream, used[s], 0));
        NCV_CHECK(cudaMemcpyAsync(slot[s], host_blocks + (size_t)l * n, n * 2, cudaMemcpyHostToDevice, copy_stream));
        NCV_CHECK(cudaEventRecord(copied[s], copy_stream));
        return true;
    }
};

NcVisionEncoder::NcVisionEncoder() = default;
NcVisionEncoder::~NcVisionEncoder() = default;

size_t NcVisionEncoder::device_bytes() const { return impl_ ? impl_->device_bytes : 0; }
size_t NcVisionEncoder::pinned_bytes() const { return impl_ ? impl_->pinned_bytes : 0; }

bool NcVisionEncoder::load(const std::string& mmproj_path, int device, std::string& err) {
    NcGgufDir g;
    if (!g.open(mmproj_path, err)) return false;
    auto meta_s = [&](const char* k) { const auto* m = g.get_meta(k); return m ? m->str : std::string(); };
    auto meta_i = [&](const char* k, int def) { const auto* m = g.get_meta(k); return m ? (int)m->as_i64(def) : def; };
    auto meta_f = [&](const char* k, float def) { const auto* m = g.get_meta(k); return m ? (float)m->as_f64(def) : def; };
    if (meta_s("general.architecture") != "clip" || meta_s("clip.projector_type") != "pixtral") {
        err = "vision: " + mmproj_path + " is not a pixtral mmproj GGUF";
        return false;
    }
    hp_.image_size = meta_i("clip.vision.preproc_image_size", meta_i("clip.vision.image_size", hp_.image_size));
    hp_.patch = meta_i("clip.vision.patch_size", hp_.patch);
    hp_.merge = meta_i("clip.vision.spatial_merge_size", hp_.merge);
    hp_.width = meta_i("clip.vision.embedding_length", hp_.width);
    hp_.ffn = meta_i("clip.vision.feed_forward_length", hp_.ffn);
    hp_.layers = meta_i("clip.vision.block_count", hp_.layers);
    hp_.heads = meta_i("clip.vision.attention.head_count", hp_.heads);
    hp_.out_dim = meta_i("clip.vision.projection_dim", hp_.out_dim);
    hp_.eps = meta_f("clip.vision.attention.layer_norm_epsilon", hp_.eps);
    hp_.rope_theta = meta_f("clip.rope.freq_base", hp_.rope_theta);
    if (const auto* m = g.get_meta("clip.vision.image_mean"); m && m->arr_f64.size() == 3)
        for (int c = 0; c < 3; ++c) hp_.mean[c] = (float)m->arr_f64[(size_t)c];
    if (const auto* m = g.get_meta("clip.vision.image_std"); m && m->arr_f64.size() == 3)
        for (int c = 0; c < 3; ++c) hp_.std[c] = (float)m->arr_f64[(size_t)c];
    if (hp_.width % hp_.heads != 0 || hp_.width / hp_.heads % 4 != 0) {
        err = "vision: unsupported head size";
        return false;
    }

    impl_ = std::make_unique<Impl>();
    Impl& m = *impl_;
    m.device = device;
    NCV_CHECK(cudaSetDevice(device));
    NCV_CHECK(cudaStreamCreateWithFlags(&m.stream, cudaStreamNonBlocking));
    NCV_CHECK(cudaStreamCreateWithFlags(&m.copy_stream, cudaStreamNonBlocking));
    for (int s = 0; s < 2; ++s) {
        NCV_CHECK(cudaEventCreateWithFlags(&m.copied[s], cudaEventDisableTiming));
        NCV_CHECK(cudaEventCreateWithFlags(&m.used[s], cudaEventDisableTiming));
    }
    NCV_BLAS(cublasCreate(&m.blas));

    const size_t W = hp_.width, F = hp_.ffn, O = hp_.out_dim, PK = 3 * hp_.patch * hp_.patch;
    if (!m.upload_f32(g, "v.patch_embd.weight", W * PK, m.patch_w, err)) return false;
    if (!m.upload_f32(g, "v.pre_ln.weight", W, m.pre_ln, err)) return false;
    if (!m.upload_f32(g, "mm.input_norm.weight", W, m.mm_norm, err)) return false;
    const size_t mw = W * hp_.merge * hp_.merge;
    if (!m.upload_bf16(g, "mm.patch_merger.weight", mw * W, m.merger, err)) return false;
    if (!m.upload_bf16(g, "mm.1.weight", W * O, m.mm1, err)) return false;
    if (!m.upload_bf16(g, "mm.2.weight", O * O, m.mm2, err)) return false;
    std::vector<float> brk;
    if (!g.read_tensor_f32("v.token_embd.img_break", brk, err)) return false;
    if (brk.size() != O) { err = "vision: unexpected [IMG_BREAK] size"; return false; }
    m.img_break.resize(O);
    for (size_t i = 0; i < O; ++i) m.img_break[i] = f32_to_bf16_bits(brk[i]);

    // Block matrices -> one pinned host copy; norms -> GPU.
    const char* names[Impl::kMats] = {"attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down"};
    const size_t sizes[Impl::kMats] = {W * W, W * W, W * W, W * W, W * F, W * F, F * W};
    for (int i = 0; i < Impl::kMats; ++i) m.mat_off[i + 1] = m.mat_off[i] + sizes[i];
    const size_t per_block = m.mat_off[Impl::kMats];
    m.pinned_bytes = (size_t)hp_.layers * per_block * 2;
    NCV_CHECK(cudaMallocHost(&m.host_blocks, m.pinned_bytes));
    m.ln1.resize((size_t)hp_.layers);
    m.ln2.resize((size_t)hp_.layers);
    for (int l = 0; l < hp_.layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        uint16_t* dst = m.host_blocks + (size_t)l * per_block;
        for (int i = 0; i < Impl::kMats; ++i)
            if (!Impl::read_bf16(g, p + names[i] + ".weight", sizes[i], dst + m.mat_off[i], err)) return false;
        if (!m.upload_f32(g, p + "ln1.weight", W, m.ln1[(size_t)l], err) ||
            !m.upload_f32(g, p + "ln2.weight", W, m.ln2[(size_t)l], err))
            return false;
    }
    if (!m.alloc(m.slot[0], per_block, err) || !m.alloc(m.slot[1], per_block, err)) return false;

    // Work buffers for the largest picture.
    const int side = (hp_.image_size + hp_.patch * hp_.merge - 1) / (hp_.patch * hp_.merge) * hp_.merge;
    const size_t N = (size_t)side * side;
    m.max_patches = (int)N;
    const size_t nm = N / (hp_.merge * hp_.merge);
    if (!m.alloc(m.patches, N * PK, err) || !m.alloc(m.h, N * W, err) || !m.alloc(m.tmp, N * W, err) ||
        !m.alloc(m.xn, N * W, err) || !m.alloc(m.q, N * W, err) || !m.alloc(m.k, N * W, err) ||
        !m.alloc(m.v, N * W, err) || !m.alloc(m.ao, N * W, err) || !m.alloc(m.g, (size_t)kFfnChunk * F, err) ||
        !m.alloc(m.u, (size_t)kFfnChunk * F, err) || !m.alloc(m.scores, (size_t)hp_.heads * kQChunk * N, err) ||
        !m.alloc(m.probs, (size_t)hp_.heads * kQChunk * N, err) || !m.alloc(m.mg, nm * mw, err) ||
        !m.alloc(m.m1, nm * W, err) || !m.alloc(m.p1, nm * O, err) || !m.alloc(m.p2, nm * O, err))
        return false;
    return true;
}

bool NcVisionEncoder::encode(const NcVisionImage& img, std::vector<uint16_t>& rows_bf16, NcVisionGrid& grid,
                             std::string& err) {
    Impl& m = *impl_;
    const int P = hp_.patch, W = hp_.width, F = hp_.ffn, O = hp_.out_dim, H = hp_.heads, D = W / H;
    const int gw = img.w / P, gh = img.h / P, N = gw * gh, PK = 3 * P * P;
    grid = nc_vision_grid(hp_, img);
    if (img.w % (P * hp_.merge) != 0 || img.h % (P * hp_.merge) != 0 || N > m.max_patches) {
        err = "vision: picture size " + std::to_string(img.w) + "x" + std::to_string(img.h) + " not prepared";
        return false;
    }
    NCV_CHECK(cudaSetDevice(m.device));
    cudaStream_t s = m.stream;
    NCV_BLAS(cublasSetStream(m.blas, s));
    // Both slots start free; block 0 starts copying while the patches embed.
    NCV_CHECK(cudaEventRecord(m.used[0], s));
    NCV_CHECK(cudaEventRecord(m.used[1], s));
    if (!m.stream_block(0, err)) return false;

    // Patch matrix [N][3*P*P] in the conv weight's (c, ky, kx) order, then the patch embedding in FP32.
    std::vector<float> host((size_t)N * PK);
    for (int py = 0; py < gh; ++py)
        for (int px = 0; px < gw; ++px) {
            float* row = &host[((size_t)py * gw + px) * PK];
            for (int c = 0; c < 3; ++c)
                for (int ky = 0; ky < P; ++ky)
                    std::memcpy(row + (c * P + ky) * P,
                                &img.chw[((size_t)c * img.h + py * P + ky) * img.w + px * P], P * sizeof(float));
        }
    NCV_CHECK(cudaMemcpyAsync(m.patches, host.data(), host.size() * 4, cudaMemcpyHostToDevice, s));
    const float one = 1.0f, zero = 0.0f;
    NCV_BLAS(cublasSgemm(m.blas, CUBLAS_OP_T, CUBLAS_OP_N, W, N, PK, &one, m.patch_w, PK, m.patches, PK, &zero,
                         m.tmp, W));
    k_rmsnorm_f32<float><<<N, 256, 0, s>>>(m.tmp, m.pre_ln, m.h, W, hp_.eps);

    const int64_t NW = (int64_t)N * W;
    const float scale = 1.0f / std::sqrt((float)D), log_base = std::log(hp_.rope_theta);
    using M = Impl::Mat;
    for (int l = 0; l < hp_.layers; ++l) {
        const int sl = l & 1;
        if (l + 1 < hp_.layers && !m.stream_block(l + 1, err)) return false;
        NCV_CHECK(cudaStreamWaitEvent(s, m.copied[sl], 0));

        k_rmsnorm_f32<__nv_bfloat16><<<N, 256, 0, s>>>(m.h, m.ln1[(size_t)l], m.xn, W, hp_.eps);
        nc_bf16_linear(m.blas, m.xn, m.mat(sl, M::Q), m.q, N, W, W, s);
        nc_bf16_linear(m.blas, m.xn, m.mat(sl, M::K), m.k, N, W, W, s);
        nc_bf16_linear(m.blas, m.xn, m.mat(sl, M::V), m.v, N, W, W, s);
        const int64_t npairs = (int64_t)N * H * (D / 2);
        k_rope2d<<<blocks_for(npairs, 256), 256, 0, s>>>(m.q, N, H, D, gw, log_base);
        k_rope2d<<<blocks_for(npairs, 256), 256, 0, s>>>(m.k, N, H, D, gw, log_base);
        for (int q0 = 0; q0 < N; q0 += kQChunk) {
            const int qc = std::min(kQChunk, N - q0);
            // scores[h][i][j] = scale * q[q0+i, h] . k[j, h]   (column-major: N x qc per head)
            NCV_BLAS(cublasGemmStridedBatchedEx(m.blas, CUBLAS_OP_T, CUBLAS_OP_N, N, qc, D, &scale,
                                                m.k, CUDA_R_16BF, W, D, m.q + (size_t)q0 * W, CUDA_R_16BF, W, D,
                                                &zero, m.scores, CUDA_R_32F, N, (int64_t)N * qc, H,
                                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            k_softmax_rows<<<H * qc, 256, 0, s>>>(m.scores, m.probs, N);
            // out[q0+i, h*D+d] = sum_j probs[h][i][j] * v[j, h*D+d]
            NCV_BLAS(cublasGemmStridedBatchedEx(m.blas, CUBLAS_OP_N, CUBLAS_OP_N, D, qc, N, &one,
                                                m.v, CUDA_R_16BF, W, D, m.probs, CUDA_R_16BF, N, (int64_t)N * qc,
                                                &zero, m.ao + (size_t)q0 * W, CUDA_R_16BF, W, D, H,
                                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
        nc_bf16_linear_f32(m.blas, m.ao, m.mat(sl, M::O), m.tmp, N, W, W, s);
        nc_add_f32(m.h, m.tmp, NW, s);

        k_rmsnorm_f32<__nv_bfloat16><<<N, 256, 0, s>>>(m.h, m.ln2[(size_t)l], m.xn, W, hp_.eps);
        for (int r0 = 0; r0 < N; r0 += kFfnChunk) {
            const int rc = std::min(kFfnChunk, N - r0);
            const int64_t RF = (int64_t)rc * F;
            nc_bf16_linear(m.blas, m.xn + (size_t)r0 * W, m.mat(sl, M::GATE), m.g, rc, F, W, s);
            nc_bf16_linear(m.blas, m.xn + (size_t)r0 * W, m.mat(sl, M::UP), m.u, rc, F, W, s);
            k_silu_mul<<<blocks_for(RF, 256), 256, 0, s>>>(m.g, m.u, RF);
            nc_bf16_linear_f32(m.blas, m.g, m.mat(sl, M::DOWN), m.tmp + (size_t)r0 * W, rc, W, F, s);
        }
        nc_add_f32(m.h, m.tmp, NW, s);
        NCV_CHECK(cudaEventRecord(m.used[sl], s));
    }

    // Patch merger and projector.
    const int nm = grid.cols * grid.rows, MW = W * hp_.merge * hp_.merge;
    k_rmsnorm_f32<__nv_bfloat16><<<N, 256, 0, s>>>(m.h, m.mm_norm, m.xn, W, hp_.eps);
    const int64_t ng = (int64_t)nm * MW;
    k_merge_gather<<<blocks_for(ng, 256), 256, 0, s>>>(m.xn, m.mg, W, gw, grid.cols, ng);
    nc_bf16_linear(m.blas, m.mg, m.merger, m.m1, nm, W, MW, s);
    nc_bf16_linear(m.blas, m.m1, m.mm1, m.p1, nm, O, W, s);
    k_gelu_erf<<<blocks_for((int64_t)nm * O, 256), 256, 0, s>>>(m.p1, (int64_t)nm * O);
    nc_bf16_linear(m.blas, m.p1, m.mm2, m.p2, nm, O, O, s);
    NCV_CHECK(cudaGetLastError());

    std::vector<uint16_t> out((size_t)nm * O);
    NCV_CHECK(cudaMemcpyAsync(out.data(), m.p2, out.size() * 2, cudaMemcpyDeviceToHost, s));
    NCV_CHECK(cudaStreamSynchronize(s));

    // One row per merged patch, the [IMG_BREAK] row after every row of patches but the last.
    rows_bf16.reserve(rows_bf16.size() + (size_t)grid.n_rows_out() * O);
    for (int r = 0; r < grid.rows; ++r) {
        rows_bf16.insert(rows_bf16.end(), out.begin() + (size_t)r * grid.cols * O,
                         out.begin() + (size_t)(r + 1) * grid.cols * O);
        if (r + 1 < grid.rows) rows_bf16.insert(rows_bf16.end(), m.img_break.begin(), m.img_break.end());
    }
    return true;
}

} // namespace strata::nemochonk
