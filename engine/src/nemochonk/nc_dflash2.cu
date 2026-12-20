// engine/src/nemochonk/nc_dflash2.cu - DFlash2 drafter for NemoChonk (see nc_dflash2.hpp).
#include "nc_dflash2.hpp"

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <thread>

namespace strata::nemochonk {
namespace {

__device__ __forceinline__ float bf2f(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f2bf(float x) { return __float2bfloat16(x); }

__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o, 32);
    __syncthreads();
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += sh[i];
    return t;
}

__device__ __forceinline__ float block_max(float v, float* sh) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o, 32));
    __syncthreads();
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    float t = -FLT_MAX;
    for (int i = 0; i < nw; ++i) t = fmaxf(t, sh[i]);
    return t;
}

// out[r] = bf16(rms(in[r]) * w); in is f32 (residual) or bf16.
template <typename InT>
__global__ void k_rmsnorm(const InT* in, const __nv_bfloat16* w, __nv_bfloat16* out, int H, float eps) {
    __shared__ float sh[32];
    const InT* x = in + (size_t)blockIdx.x * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = (float)x[i];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh) / H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) out[(size_t)blockIdx.x * H + i] = f2bf((float)x[i] * inv * bf2f(w[i]));
}

// Per-head RMSNorm (w may be null: copy) and NeoX RoPE (rope != 0) of rows [M][nh][hd]; row m goes to dst row
// (cap ? (pos0 + m) % cap : m) with dst row stride nh*hd.
__global__ void k_head_norm_rope(const __nv_bfloat16* src, int src_stride, __nv_bfloat16* dst, int cap, int pos0, int nh,
                                 int hd, const __nv_bfloat16* w, float eps, int rope, float theta) {
    __shared__ float sh[32];
    __shared__ float v[256];
    const int m = blockIdx.x / nh, h = blockIdx.x % nh, i = threadIdx.x;   // blockDim == hd
    const float x = bf2f(src[(size_t)m * src_stride + (size_t)h * hd + i]);
    float y = x;
    if (w) y = x * rsqrtf(block_sum(x * x, sh) / hd + eps) * bf2f(w[i]);
    if (rope) {
        v[i] = y;
        __syncthreads();
        const int half = hd / 2, j = i % half;
        const float ang = (float)(pos0 + m) * powf(theta, -2.f * (float)j / (float)hd);
        float s, c;
        sincosf(ang, &s, &c);
        const float rot = i < half ? -v[i + half] : v[i - half];
        y = y * c + rot * s;
    }
    const size_t row = cap ? (size_t)((pos0 + m) % cap) : (size_t)m;
    dst[row * (size_t)nh * hd + (size_t)h * hd + i] = f2bf(y);
}

// Grouped dynamic causal convolution along the block rows:
// out[t][c] = sum_o (base[o][c] + dyn[t][half][o][c / gs]) * x[t - o][c]
__global__ void k_dconv(const __nv_bfloat16* x, const __nv_bfloat16* dyn, const float* base, __nv_bfloat16* out, int M, int H,
                        int ks, int gs, int half) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * H) return;
    const int t = idx / H, c = idx % H, groups = H / gs, g = c / gs;
    const __nv_bfloat16* dt = dyn + (size_t)t * 2 * ks * groups + (size_t)half * ks * groups;
    float acc = 0.f;
    for (int o = 0; o < ks && o <= t; ++o) acc += (base[(size_t)o * H + c] + bf2f(dt[o * groups + g])) * bf2f(x[(size_t)(t - o) * H + c]);
    out[idx] = f2bf(acc);
}

__global__ void k_silu_mul(const __nv_bfloat16* g, const __nv_bfloat16* u, __nv_bfloat16* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = bf2f(g[i]);
    out[i] = f2bf(a / (1.f + __expf(-a)) * bf2f(u[i]));
}

__global__ void k_add_to_f32(float* h, const __nv_bfloat16* d, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] += bf2f(d[i]);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* a, float* b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = bf2f(a[i]);
}

// One block per (query row, head). Keys: ring positions [lo, s) then the M block rows (positions s..s+M-1).
// win > 0: key visible iff |pos_q - pos_k| < win.
constexpr int kMaxKeys = 4096 + 64;
__global__ void k_attn(const __nv_bfloat16* q, const __nv_bfloat16* kring, const __nv_bfloat16* vring, const __nv_bfloat16* kb,
                       const __nv_bfloat16* vb, __nv_bfloat16* out, int M, int nh, int nkv, int hd, int cap, int lo, int s, int win,
                       float scale) {
    __shared__ float sc[kMaxKeys];
    __shared__ float qs[256];
    __shared__ float sh[32];
    const int m = blockIdx.x / nh, h = blockIdx.x % nh, kvh = h / (nh / nkv);
    const int pq = s + m, nring = s - lo, nk = nring + M;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) qs[i] = bf2f(q[((size_t)m * nh + h) * hd + i]) * scale;
    __syncthreads();
    float mx = -FLT_MAX;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) {
        const int pk = j < nring ? lo + j : s + (j - nring);
        const __nv_bfloat16* kr = j < nring ? kring + ((size_t)(pk % cap) * nkv + kvh) * hd : kb + ((size_t)(j - nring) * nkv + kvh) * hd;
        float d = -FLT_MAX;
        if (win <= 0 || abs(pq - pk) < win) {
            d = 0.f;
            for (int i = 0; i < hd; i += 8) {
                const uint4 raw = *reinterpret_cast<const uint4*>(kr + i);
                const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
                for (int u = 0; u < 8; ++u) d += qs[i + u] * bf2f(e[u]);
            }
        }
        sc[j] = d;
        mx = fmaxf(mx, d);
    }
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) {
        const float p = sc[j] == -FLT_MAX ? 0.f : __expf(sc[j] - mx);
        sc[j] = p;
        sum += p;
    }
    sum = block_sum(sum, sh);   // ends with a barrier, so sc is complete
    const float inv = 1.f / sum;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < nk; ++j) {
            const float p = sc[j];
            if (p == 0.f) continue;
            const int pk = j < nring ? lo + j : 0;
            const __nv_bfloat16* vr = j < nring ? vring + ((size_t)(pk % cap) * nkv + kvh) * hd : vb + ((size_t)(j - nring) * nkv + kvh) * hd;
            acc += p * bf2f(vr[i]);
        }
        out[((size_t)m * nh + h) * hd + i] = f2bf(acc * inv);
    }
}

// Top-k of each row, stage 1: block (row, chunk) keeps the k largest of its chunk.
constexpr int kTopChunk = 4096;
__global__ void k_topk_part(const float* logits, int V, int k, float* pval, int* pid, int nchunks) {
    __shared__ float v[kTopChunk];
    __shared__ float sh[32];
    __shared__ int win_idx;
    const int row = blockIdx.x / nchunks, ch = blockIdx.x % nchunks, base = ch * kTopChunk;
    const int n = min(kTopChunk, V - base);
    for (int i = threadIdx.x; i < kTopChunk; i += blockDim.x) v[i] = i < n ? logits[(size_t)row * V + base + i] : -FLT_MAX;
    __syncthreads();
    for (int r = 0; r < k; ++r) {
        float best = -FLT_MAX;
        for (int i = threadIdx.x; i < kTopChunk; i += blockDim.x) best = fmaxf(best, v[i]);
        best = block_max(best, sh);
        if (threadIdx.x == 0) win_idx = kTopChunk;
        __syncthreads();
        for (int i = threadIdx.x; i < kTopChunk; i += blockDim.x)
            if (v[i] == best) atomicMin(&win_idx, i);
        __syncthreads();
        if (threadIdx.x == 0) {
            const size_t o = ((size_t)row * nchunks + ch) * k + r;
            pval[o] = best;
            pid[o] = win_idx < kTopChunk ? base + win_idx : 0;
            if (win_idx < kTopChunk) v[win_idx] = -FLT_MAX;
        }
        __syncthreads();
    }
}

// Stage 2: one block per row over its nchunks * k candidates.
__global__ void k_topk_final(const float* pval, const int* pid, int n, int k, float* oval, int* oid) {
    __shared__ float v[4096];
    __shared__ float sh[32];
    __shared__ int win_idx;
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) v[i] = pval[(size_t)row * n + i];
    __syncthreads();
    for (int r = 0; r < k; ++r) {
        float best = -FLT_MAX;
        for (int i = threadIdx.x; i < n; i += blockDim.x) best = fmaxf(best, v[i]);
        best = block_max(best, sh);
        if (threadIdx.x == 0) win_idx = n;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (v[i] == best) atomicMin(&win_idx, i);
        __syncthreads();
        if (threadIdx.x == 0) {
            oval[(size_t)row * k + r] = best;
            oid[(size_t)row * k + r] = pid[(size_t)row * n + win_idx];
            v[win_idx] = -FLT_MAX;
        }
        __syncthreads();
    }
}

inline int nblk(int n, int t) { return (n + t - 1) / t; }
constexpr int kGemvRows = 6;   // nc_linear's quantized GEMV handles up to 6 rows

// ---- config.json (flat keys only) ----
std::string json_raw(const std::string& t, const std::string& key) {
    const size_t p = t.find("\"" + key + "\"");
    if (p == std::string::npos) return "";
    size_t i = t.find(':', p) + 1;
    while (i < t.size() && std::isspace((unsigned char)t[i])) ++i;
    if (t[i] == '[') return t.substr(i, t.find(']', i) - i + 1);
    size_t j = i;
    while (j < t.size() && t[j] != ',' && t[j] != '}' && t[j] != '\n') ++j;
    return t.substr(i, j - i);
}
std::vector<int> json_ints(const std::string& raw) {
    std::vector<int> v;
    for (size_t i = 0; i < raw.size(); ++i)
        if (std::isdigit((unsigned char)raw[i])) {
            v.push_back(std::atoi(raw.c_str() + i));
            while (i < raw.size() && std::isdigit((unsigned char)raw[i])) ++i;
        }
    return v;
}

}  // namespace

NcDflash2::~NcDflash2() {
    for (void* p : allocs_) cudaFree(p);
}

void* NcDflash2::dalloc(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    allocs_.push_back(p);
    dev_bytes_ += bytes;
    return p;
}

bool NcDflash2::upload_bf16(const SafetensorsDir& st, const std::string& name, size_t n, __nv_bfloat16*& d, std::string& err) {
    std::vector<uint16_t> h(n);
    if (!st.read_bf16(name, h.data(), n, err)) return false;
    d = (__nv_bfloat16*)dalloc(n * 2);
    if (!d) { err = "dflash2: out of VRAM at " + name; return false; }
    return cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice) == cudaSuccess || (err = "dflash2: upload " + name, false);
}

// BF16 [N][K] -> Q8_0 rows (fp16 scale + 32 int8 per 32 values), quantized on all host threads.
bool NcDflash2::upload_q8(const SafetensorsDir& st, const std::string& name, int N, int K, NcLinearWeight& w, std::string& err) {
    std::vector<uint16_t> h((size_t)N * K);
    if (!st.read_bf16(name, h.data(), h.size(), err)) return false;
    const size_t rb = (size_t)K / 32 * 34;
    std::vector<uint8_t> q((size_t)N * rb);
    const int nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] {
            for (int r = t; r < N; r += nt)
                for (int b = 0; b < K / 32; ++b) {
                    float x[32], amax = 0.f;
                    for (int i = 0; i < 32; ++i) {
                        const uint32_t u = (uint32_t)h[(size_t)r * K + b * 32 + i] << 16;
                        std::memcpy(&x[i], &u, 4);
                        amax = std::max(amax, std::fabs(x[i]));
                    }
                    const float d = amax / 127.f;
                    const __half dh = __float2half(d);
                    uint8_t* o = q.data() + (size_t)r * rb + (size_t)b * 34;
                    std::memcpy(o, &dh, 2);
                    for (int i = 0; i < 32; ++i) o[2 + i] = (uint8_t)(int8_t)(d > 0.f ? std::lrintf(x[i] / d) : 0);
                }
        });
    for (auto& x : th) x.join();
    w.qtype = NcQuantType::Q8_0;
    w.N = N;
    w.K = K;
    w.raw = (uint8_t*)dalloc(q.size());
    if (!w.raw) { err = "dflash2: out of VRAM at " + name; return false; }
    return cudaMemcpy(w.raw, q.data(), q.size(), cudaMemcpyHostToDevice) == cudaSuccess || (err = "dflash2: upload " + name, false);
}

bool NcDflash2::load(const std::string& dir, int dev, int H, std::string& err) {
    std::ifstream f(dir + "/config.json");
    if (!f) { err = "dflash2: cannot read " + dir + "/config.json"; return false; }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string t = ss.str();
    auto num = [&](const char* k) { return std::atoi(json_raw(t, k).c_str()); };
    H_ = num("hidden_size"); NH_ = num("num_attention_heads"); NKV_ = num("num_key_value_heads"); HD_ = num("head_dim");
    FF_ = num("intermediate_size"); L_ = num("num_hidden_layers"); win_ = num("sliding_window");
    gs_ = num("conv_group_size"); ks_ = num("conv_kernel_size"); mask_id_ = num("mask_token_id");
    top_k_ = num("selector_top_k"); rank_ = num("selector_rank");
    eps_ = (float)std::atof(json_raw(t, "rms_norm_eps").c_str());
    theta_ = (float)std::atof(json_raw(t, "rope_theta").c_str());
    taps_ = json_ints(json_raw(t, "target_layer_ids"));
    const std::vector<int> no_rope = json_ints(json_raw(t, "no_rope_layers"));
    std::vector<std::string> type_names;   // layer_types: one quoted name per layer
    {
        const std::string types = json_raw(t, "layer_types");
        for (size_t a = types.find('"'); a != std::string::npos; a = types.find('"', types.find('"', a + 1) + 1))
            type_names.push_back(types.substr(a + 1, types.find('"', a + 1) - a - 1));
    }
    if (H_ != H) { err = "dflash2: hidden_size " + std::to_string(H_) + " != target " + std::to_string(H); return false; }
    if (HD_ > 256 || HD_ % 8 || NH_ % NKV_ || H_ % gs_ || win_ + 64 > kMaxKeys || top_k_ > 64 || taps_.empty() || ks_ < 1) {
        err = "dflash2: unsupported config in " + dir;
        return false;
    }
    if (const char* b = std::getenv("NC_DF2_BLOCK")) block_ = std::clamp(std::atoi(b), 2, 6);
    if (const char* p = std::getenv("NC_DF2_MIN_P")) min_p_ = (float)std::atof(p);
    cap_ = win_ + 8;   // verify rows past the committed position may overwrite at most a few ring rows

    SafetensorsDir st;
    if (!st.open(dir, err)) return false;
    if (cudaSetDevice(dev) != cudaSuccess) { err = "dflash2: cudaSetDevice"; return false; }
    const int ntap = (int)taps_.size(), KVD = NKV_ * HD_, groups = H_ / gs_;
    if (!upload_q8(st, "fc.weight", H_, ntap * H_, fc_, err)) return false;
    hp_.N = rank_; hp_.K = H_;
    if (!upload_bf16(st, "candidate_selector.hidden_projection.weight", (size_t)rank_ * H_, hp_.bf16, err)) return false;
    if (!upload_bf16(st, "hidden_norm.weight", H_, hidden_norm_, err) || !upload_bf16(st, "norm.weight", H_, norm_, err)) return false;
    {
        const TensorLoc* pl = st.find("candidate_selector.predecessor_codebook");
        if (!pl || pl->shape.size() != 2 || pl->shape[1] != rank_) { err = "dflash2: selector codebook shape"; return false; }
        const size_t n = (size_t)pl->shape[0] * rank_;
        pred_cb_.resize(n);
        succ_cb_.resize(n);
        if (!st.read_bf16("candidate_selector.predecessor_codebook", pred_cb_.data(), n, err) ||
            !st.read_bf16("candidate_selector.successor_codebook", succ_cb_.data(), n, err)) return false;
    }
    layers_.resize((size_t)L_);
    for (int l = 0; l < L_; ++l) {
        Layer& ly = layers_[(size_t)l];
        const std::string p = "layers." + std::to_string(l) + ".";
        ly.rope = std::find(no_rope.begin(), no_rope.end(), l) == no_rope.end();
        ly.full = (size_t)l < type_names.size() && type_names[(size_t)l] == "full_attention";
        if (!upload_q8(st, p + "self_attn.q_proj.weight", NH_ * HD_, H_, ly.q, err) ||
            !upload_q8(st, p + "self_attn.k_proj.weight", KVD, H_, ly.k, err) ||
            !upload_q8(st, p + "self_attn.v_proj.weight", KVD, H_, ly.v, err) ||
            !upload_q8(st, p + "self_attn.o_proj.weight", H_, NH_ * HD_, ly.o, err) ||
            !upload_q8(st, p + "mlp.gate_proj.weight", FF_, H_, ly.gate, err) ||
            !upload_q8(st, p + "mlp.up_proj.weight", FF_, H_, ly.up, err) ||
            !upload_q8(st, p + "mlp.down_proj.weight", H_, FF_, ly.down, err) ||
            !upload_q8(st, p + "attention_conv.kernel_projection.weight", 2 * ks_ * groups, H_, ly.akp, err) ||
            !upload_q8(st, p + "mlp_conv.kernel_projection.weight", 2 * ks_ * groups, H_, ly.mkp, err) ||
            !upload_bf16(st, p + "input_layernorm.weight", H_, ly.in_ln, err) ||
            !upload_bf16(st, p + "post_attention_layernorm.weight", H_, ly.post_ln, err) ||
            !upload_bf16(st, p + "self_attn.q_norm.weight", HD_, ly.q_norm, err) ||
            !upload_bf16(st, p + "self_attn.k_norm.weight", HD_, ly.k_norm, err))
            return false;
        for (int c = 0; c < 2; ++c) {
            std::vector<float> b;
            if (!st.read_as_f32(p + (c ? "mlp_conv.base_kernel" : "attention_conv.base_kernel"), b, (size_t)2 * ks_ * H_, err)) return false;
            float*& d = c ? ly.mbase : ly.abase;
            d = (float*)dalloc(b.size() * 4);
            if (!d || cudaMemcpy(d, b.data(), b.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: base_kernel upload"; return false; }
        }
        ly.kring = (__nv_bfloat16*)dalloc((size_t)cap_ * KVD * 2);
        ly.vring = (__nv_bfloat16*)dalloc((size_t)cap_ * KVD * 2);
        if (!ly.kring || !ly.vring) { err = "dflash2: out of VRAM (ring)"; return false; }
    }
    ring_pos_.assign((size_t)cap_, -1);
    ring_tok_.assign((size_t)cap_, -1);

    // scratch: context sub-batches of up to kCtxRows rows, draft blocks of block_ rows
    const int kCtxRows = 256, R = std::max(kCtxRows, block_);
    d_x_ = (__nv_bfloat16*)dalloc((size_t)R * H_ * 2);
    d_xc_ = (__nv_bfloat16*)dalloc((size_t)block_ * H_ * 2);
    d_q_ = (__nv_bfloat16*)dalloc((size_t)block_ * NH_ * HD_ * 2);
    d_k_ = (__nv_bfloat16*)dalloc((size_t)R * KVD * 2);
    d_v_ = (__nv_bfloat16*)dalloc((size_t)R * KVD * 2);
    d_o_ = (__nv_bfloat16*)dalloc((size_t)block_ * NH_ * HD_ * 2);
    d_t_ = (__nv_bfloat16*)dalloc((size_t)block_ * H_ * 2);
    d_g_ = (__nv_bfloat16*)dalloc((size_t)block_ * FF_ * 2);
    d_u_ = (__nv_bfloat16*)dalloc((size_t)block_ * FF_ * 2);
    d_dyn_ = (__nv_bfloat16*)dalloc((size_t)block_ * 2 * ks_ * groups * 2);
    d_h_ = (float*)dalloc((size_t)R * H_ * 4);
    deq_elems_ = (size_t)KVD * H_ + (size_t)kCtxRows * (H_ + KVD);
    d_deq_ = (__nv_bfloat16*)dalloc(deq_elems_ * 2);
    d_act_ = (uint8_t*)dalloc((size_t)kGemvRows * nc_act_img_col_bytes(std::max({FF_, NH_ * HD_, ntap * H_})) + 256);
    const int vocab_max = 1 << 18, nch = nblk(vocab_max, kTopChunk);
    d_logits_ = (float*)dalloc((size_t)block_ * vocab_max * 4);
    d_part_val_ = (float*)dalloc((size_t)block_ * nch * top_k_ * 4);
    d_part_id_ = (int*)dalloc((size_t)block_ * nch * top_k_ * 4);
    d_cval_ = (float*)dalloc((size_t)block_ * top_k_ * 4);
    d_cid_ = (int*)dalloc((size_t)block_ * top_k_ * 4);
    d_hp_ = (float*)dalloc((size_t)block_ * rank_ * 4);
    if (!d_x_ || !d_xc_ || !d_q_ || !d_k_ || !d_v_ || !d_o_ || !d_t_ || !d_g_ || !d_u_ || !d_dyn_ || !d_h_ || !d_deq_ ||
        !d_act_ || !d_logits_ || !d_part_val_ || !d_part_id_ || !d_cval_ || !d_cid_ || !d_hp_) {
        err = "dflash2: out of VRAM (scratch)";
        return false;
    }
    return true;
}

bool NcDflash2::alloc_taps(int rows, std::string& err) {
    d_feat_ = (__nv_bfloat16*)dalloc((size_t)rows * tap_pitch() * 2);
    if (!d_feat_) err = "dflash2: out of VRAM (tap buffer)";
    return d_feat_ != nullptr;
}

void NcDflash2::linear(const __nv_bfloat16* A, const NcLinearWeight& W, __nv_bfloat16* C, int M, cublasHandle_t cublas,
                       cudaStream_t stream) {
    nc_linear(cublas, A, W, C, M, d_deq_, stream, nullptr, d_act_, deq_elems_);
}

void NcDflash2::add_context(int T, int pos0, const int* toks, cublasHandle_t cublas, cudaStream_t stream) {
    // rows that a later row of the same call would overwrite in the ring never matter
    const int skip = std::max(0, T - cap_);
    const int KVD = NKV_ * HD_;
    for (int r0 = skip; r0 < T; r0 += 256) {
        const int n = std::min(256, T - r0), p0 = pos0 + r0;
        // fc is Q8_0: rows go through the M <= 6 GEMV (a prefill chunk reads it ~n/6 times, still ~1% of the chunk)
        for (int g = 0; g < n; g += kGemvRows)
            nc_linear_f32(cublas, d_feat_ + (size_t)(r0 + g) * tap_pitch(), fc_, d_h_ + (size_t)g * H_, std::min(kGemvRows, n - g),
                          d_deq_, stream, nullptr, d_act_, deq_elems_);
        k_rmsnorm<float><<<n, 256, 0, stream>>>(d_h_, hidden_norm_, d_x_, H_, eps_);
        for (int l = 0; l < L_; ++l) {
            Layer& ly = layers_[(size_t)l];
            linear(d_x_, ly.k, d_k_, n, cublas, stream);
            linear(d_x_, ly.v, d_v_, n, cublas, stream);
            k_head_norm_rope<<<n * NKV_, HD_, 0, stream>>>(d_k_, KVD, ly.kring, cap_, p0, NKV_, HD_, ly.k_norm, eps_, ly.rope, theta_);
            k_head_norm_rope<<<n * NKV_, HD_, 0, stream>>>(d_v_, KVD, ly.vring, cap_, p0, NKV_, HD_, nullptr, eps_, 0, theta_);
        }
    }
    for (int i = skip; i < T; ++i) {
        ring_pos_[(size_t)((pos0 + i) % cap_)] = pos0 + i;
        ring_tok_[(size_t)((pos0 + i) % cap_)] = toks[i];
    }
}

int NcDflash2::context_lo(int s, const std::vector<int>& active) const {
    int p = s;
    const int floor = std::max(0, s - (cap_ - 8));
    while (p > floor) {
        const size_t slot = (size_t)((p - 1) % cap_);
        if (ring_pos_[slot] != p - 1 || (size_t)(p - 1) >= active.size() || ring_tok_[slot] != active[(size_t)(p - 1)]) break;
        --p;
    }
    return p;
}

bool NcDflash2::draft(const __nv_bfloat16* emb, int anchor, int s, int lo, const NcLinearWeight& head, int vocab,
                      cublasHandle_t cublas, cudaStream_t stream, std::vector<int>& out, std::string& err) {
    const int M = block_, Q = NH_ * HD_, KVD = NKV_ * HD_, nh = H_ * M;
    const float scale = 1.f / std::sqrt((float)HD_);
    k_bf16_to_f32<<<nblk(nh, 256), 256, 0, stream>>>(emb, d_h_, nh);
    for (int l = 0; l < L_; ++l) {
        Layer& ly = layers_[(size_t)l];
        // attention
        k_rmsnorm<float><<<M, 256, 0, stream>>>(d_h_, ly.in_ln, d_x_, H_, eps_);
        linear(d_x_, ly.akp, d_dyn_, M, cublas, stream);
        k_dconv<<<nblk(nh, 256), 256, 0, stream>>>(d_x_, d_dyn_, ly.abase, d_xc_, M, H_, ks_, gs_, 0);
        linear(d_xc_, ly.q, d_q_, M, cublas, stream);
        linear(d_xc_, ly.k, d_k_, M, cublas, stream);
        linear(d_xc_, ly.v, d_v_, M, cublas, stream);
        k_head_norm_rope<<<M * NH_, HD_, 0, stream>>>(d_q_, Q, d_q_, 0, s, NH_, HD_, ly.q_norm, eps_, ly.rope, theta_);
        k_head_norm_rope<<<M * NKV_, HD_, 0, stream>>>(d_k_, KVD, d_k_, 0, s, NKV_, HD_, ly.k_norm, eps_, ly.rope, theta_);
        k_attn<<<M * NH_, 128, 0, stream>>>(d_q_, ly.kring, ly.vring, d_k_, d_v_, d_o_, M, NH_, NKV_, HD_, cap_, lo, s,
                                            ly.full ? 0 : win_, scale);
        linear(d_o_, ly.o, d_t_, M, cublas, stream);
        k_dconv<<<nblk(nh, 256), 256, 0, stream>>>(d_t_, d_dyn_, ly.abase + (size_t)ks_ * H_, d_xc_, M, H_, ks_, gs_, 1);
        k_add_to_f32<<<nblk(nh, 256), 256, 0, stream>>>(d_h_, d_xc_, nh);
        // MLP
        k_rmsnorm<float><<<M, 256, 0, stream>>>(d_h_, ly.post_ln, d_x_, H_, eps_);
        linear(d_x_, ly.mkp, d_dyn_, M, cublas, stream);
        k_dconv<<<nblk(nh, 256), 256, 0, stream>>>(d_x_, d_dyn_, ly.mbase, d_xc_, M, H_, ks_, gs_, 0);
        linear(d_xc_, ly.gate, d_g_, M, cublas, stream);
        linear(d_xc_, ly.up, d_u_, M, cublas, stream);
        k_silu_mul<<<nblk(M * FF_, 256), 256, 0, stream>>>(d_g_, d_u_, d_g_, M * FF_);
        linear(d_g_, ly.down, d_t_, M, cublas, stream);
        k_dconv<<<nblk(nh, 256), 256, 0, stream>>>(d_t_, d_dyn_, ly.mbase + (size_t)ks_ * H_, d_xc_, M, H_, ks_, gs_, 1);
        k_add_to_f32<<<nblk(nh, 256), 256, 0, stream>>>(d_h_, d_xc_, nh);
    }
    // draft rows 1..M-1: norm, target head, top-k, selector projection
    const int D = M - 1;
    k_rmsnorm<float><<<D, 256, 0, stream>>>(d_h_ + H_, norm_, d_x_, H_, eps_);
    nc_linear_f32(cublas, d_x_, head, d_logits_, D, d_deq_, stream, nullptr, d_act_, deq_elems_);
    const int nch = nblk(vocab, kTopChunk);
    k_topk_part<<<D * nch, 256, 0, stream>>>(d_logits_, vocab, top_k_, d_part_val_, d_part_id_, nch);
    k_topk_final<<<D, 256, 0, stream>>>(d_part_val_, d_part_id_, nch * top_k_, top_k_, d_cval_, d_cid_);
    nc_bf16_linear_f32(cublas, d_x_, hp_.bf16, d_hp_, D, rank_, H_, stream, nullptr);
    h_cval_.resize((size_t)D * top_k_);
    h_cid_.resize((size_t)D * top_k_);
    h_hp_.resize((size_t)D * rank_);
    cudaMemcpyAsync(h_cval_.data(), d_cval_, h_cval_.size() * 4, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_cid_.data(), d_cid_, h_cid_.size() * 4, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_hp_.data(), d_hp_, h_hp_.size() * 4, cudaMemcpyDeviceToHost, stream);
    const cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) { err = std::string("dflash2 draft: ") + cudaGetErrorString(ce); return false; }

    auto bf = [](uint16_t u) { uint32_t x = (uint32_t)u << 16; float f; std::memcpy(&f, &x, 4); return f; };
    const size_t ncb = pred_cb_.size() / (size_t)rank_;
    std::vector<float> ah((size_t)rank_);
    out.clear();
    int pred = anchor;
    for (int i = 0; i < D; ++i) {
        const uint16_t* a = pred_cb_.data() + (size_t)((size_t)pred < ncb ? pred : 0) * rank_;
        for (int r = 0; r < rank_; ++r) ah[(size_t)r] = bf(a[r]) * h_hp_[(size_t)i * rank_ + r];
        int best = 0, bj = 0;
        float bv = -FLT_MAX;
        for (int j = 0; j < top_k_; ++j) {
            const int c = h_cid_[(size_t)i * top_k_ + j];
            const uint16_t* b = succ_cb_.data() + (size_t)((size_t)c < ncb ? c : 0) * rank_;
            float sc = h_cval_[(size_t)i * top_k_ + j];
            for (int r = 0; r < rank_; ++r) sc += bf(b[r]) * ah[(size_t)r];
            if (sc > bv) { bv = sc; best = c; bj = j; }
        }
        // the head's probability of the pick within the top-k (values are sorted, [0] is the largest)
        const float* cv = h_cval_.data() + (size_t)i * top_k_;
        float z = 0.f;
        for (int j = 0; j < top_k_; ++j) z += std::exp(cv[j] - cv[0]);
        if (std::exp(cv[bj] - cv[0]) / z < min_p_) break;
        out.push_back(best);
        pred = best;
    }
    return true;
}

}  // namespace strata::nemochonk
