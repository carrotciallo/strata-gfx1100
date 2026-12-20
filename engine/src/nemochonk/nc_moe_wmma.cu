// engine/src/nemochonk/nc_moe_wmma.cu - RDNA3 (gfx11) INT8 WMMA routed-expert up-projection for prefill.
//
// The grouped GPU expert path (nc_kquant_experts_gpu_grouped) multiplies each expert's Q3_K w1 and Q4_K w2 rows with up to
// 8 tokens by dp4a. Here one wave multiplies 16 rows with 16 tokens per v_wmma_i32_16x16x16_iu8, so a group of up to 32 tokens
// reads its weights once. Q3_K decoding and the gfx11 fragment layout follow the main engine's
// engine/src/kernels/cuda/moe_wmma_kq_exact_hip.cuh. Activations are the engine's Q8_1 image (int8[K], f32 d[K/32], f32 sum[K/32]).
// Only the summation order differs from the dp4a kernel.
#include "nc_kernels.cuh"

#include <cstdlib>

namespace strata::nemochonk {

#if defined(STRATA_USE_HIP)
namespace {

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
                                        defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define NC_WMMA_GFX11 1
#else
#define NC_WMMA_GFX11 0
#endif

typedef int nc_i32x4 __attribute__((ext_vector_type(4)));
typedef int nc_i32x8 __attribute__((ext_vector_type(8)));

constexpr int kWaves = 8;                  // 256 threads, 16 rows per wave
constexpr int kRowsPerBlock = kWaves * 16;
constexpr int kTokPass = 32;               // tokens per pass: two 16-token WMMA tiles
constexpr int kQ3Bytes = 110;              // block_q3_K: hmask[32] qs[64] scales[12] d(fp16)

__device__ __forceinline__ uint32_t ld32(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

// 6-bit Q3_K sub-block scale `is` (0..15), minus 32
__device__ __forceinline__ int q3_scale(const uint8_t* sc, int is) {
    const int lo = is < 8 ? (sc[is] & 0xF) : (sc[is - 8] >> 4);
    const int hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

__device__ __forceinline__ float relu2_clamped(float x, float cs) {   // = kq_clamped_relu2
    if (x <= 0.0f) return 0.0f;
    const float c = __bfloat162float(__float2bfloat16(cs * tanhf(x / cs)));
    return c > 0.0f ? c * c : 0.0f;
}

__global__ void __launch_bounds__(256)
k_moe_w1_q3k_wmma(const uint8_t* __restrict__ latent_img, const GpuExpertGroup* __restrict__ groups,
                  const int32_t* __restrict__ tok_ids, __nv_bfloat16* __restrict__ inter_out, int L, int I, size_t col_bytes,
                  float clamp_scale) {
#if NC_WMMA_GFX11
    extern __shared__ __align__(16) uint8_t smem[];
    const int xs = L + 16, nb = L / 32, nsb = L / 256;
    int8_t* s_xq = reinterpret_cast<int8_t*>(smem);                          // [kTokPass][xs]
    float* s_xd = reinterpret_cast<float*>(smem + (size_t)kTokPass * xs);   // [kTokPass][nb]

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, l16 = lane & 15, hi = lane >> 4;
    const int row0 = blockIdx.x * kRowsPerBlock + wave * 16;
    const bool r_ok = row0 + l16 < I;
    const uint8_t* wrow = grp.w1_packed + (size_t)(r_ok ? row0 + l16 : 0) * nsb * kQ3Bytes;

    for (int off = 0; off < grp.count; off += kTokPass) {
        const int nc = min(kTokPass, grp.count - off);
        __syncthreads();
        const int qw = L / 16;
        for (int idx = threadIdx.x; idx < kTokPass * qw; idx += blockDim.x) {
            const int j = idx / qw, u = idx - j * qw;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (j < nc) {
                const size_t src = tok_ids ? (size_t)tok_ids[grp.tok_offset + off + j] : (size_t)(grp.tok_offset + off + j);
                v = reinterpret_cast<const uint4*>(latent_img + src * col_bytes)[u];
            }
            *reinterpret_cast<uint4*>(s_xq + (size_t)j * xs + u * 16) = v;
        }
        for (int idx = threadIdx.x; idx < kTokPass * nb; idx += blockDim.x) {
            const int j = idx / nb, b = idx - j * nb;
            float d = 0.0f;
            if (j < nc) {
                const size_t src = tok_ids ? (size_t)tok_ids[grp.tok_offset + off + j] : (size_t)(grp.tok_offset + off + j);
                d = reinterpret_cast<const float*>(latent_img + src * col_bytes + L)[b];
            }
            s_xd[j * nb + b] = d;
        }
        __syncthreads();

        float acc[2][8] = {};
        for (int ch = 0; ch < nsb; ++ch) {
            const uint8_t* blk = wrow + (size_t)ch * kQ3Bytes;
            const uint8_t* hm = blk;
            const uint8_t* qs = blk + 32;
            const uint8_t* sc = blk + 96;
            uint16_t dh = 0;
            if (r_ok) __builtin_memcpy(&dh, blk + 108, 2);
            const float d_my = r_ok ? __half2float(__ushort_as_half(dh)) : 0.0f;
            float d_row[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) d_row[k] = __shfl_sync(0xFFFFFFFFu, d_my, 2 * k + hi);
#pragma unroll 1
            for (int b = 0; b < 8; ++b) {
                int w[8] = {};
                int s0 = 0, s1 = 0;
                if (r_ok) {
                    const int shift = 2 * (b & 3);
                    const uint8_t* q = qs + 32 * (b >> 2);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint32_t ql = (ld32(q + 4 * k) >> shift) & 0x03030303u;
                        const uint32_t hb = (ld32(hm + 4 * k) >> b) & 0x01010101u;
                        w[k] = __vsub4((int)(ql | (hb << 2)), 0x04040404);
                    }
                    s0 = q3_scale(sc, 2 * b);
                    s1 = q3_scale(sc, 2 * b + 1);
                }
                const int sp = (s0 & 0xFFFF) | (s1 << 16);
                int sr[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) sr[k] = __shfl_sync(0xFFFFFFFFu, sp, 2 * k + hi);
                const nc_i32x4 wa = {w[0], w[1], w[2], w[3]};
                const nc_i32x4 wb = {w[4], w[5], w[6], w[7]};
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int8_t* xr = s_xq + (size_t)(t * 16 + l16) * xs + (ch * 8 + b) * 32;
                    const int4 x01 = *reinterpret_cast<const int4*>(xr);
                    const int4 x23 = *reinterpret_cast<const int4*>(xr + 16);
                    const nc_i32x4 xa = {x01.x, x01.y, x01.z, x01.w};
                    const nc_i32x4 xb = {x23.x, x23.y, x23.z, x23.w};
                    const nc_i32x8 z = {0, 0, 0, 0, 0, 0, 0, 0};
                    const nc_i32x8 d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, wa, true, xa, z, false);
                    const nc_i32x8 d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, wb, true, xb, z, false);
                    const float dx = s_xd[(t * 16 + l16) * nb + ch * 8 + b];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int a0 = (int)(int16_t)(sr[k] & 0xFFFF), a1 = sr[k] >> 16;
                        acc[t][k] += d_row[k] * dx * (float)(d0[k] * a0 + d1[k] * a1);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int tok = t * 16 + l16;
            if (tok >= nc) continue;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int row = row0 + 2 * k + hi;
                if (row < I)
                    inter_out[(size_t)(grp.tok_offset + off + tok) * I + row] =
                        __float2bfloat16(relu2_clamped(acc[t][k], clamp_scale));
            }
        }
    }
#endif
}

constexpr int kQ4Bytes = 144;              // block_q4_K: d, dmin (fp16), scales[12], qs[128]
constexpr int kW2Tile = 512;               // K elements of the activation tile held in LDS

// Byte j (0..11) of a Q4_K scales[] held as three words
__device__ __forceinline__ int q4_sbyte(const uint32_t (&h)[4], int j) {
    return (int)((h[1 + (j >> 2)] >> (8 * (j & 3))) & 0xFFu);
}

__global__ void __launch_bounds__(256)
k_moe_w2_q4k_wmma(const uint8_t* __restrict__ inter_img, const GpuExpertGroup* __restrict__ groups,
                  const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_w, float* __restrict__ latent_accum,
                  int L, int I, size_t col_bytes, size_t dsz) {
#if NC_WMMA_GFX11
    constexpr int xs = kW2Tile + 16, nbt = kW2Tile / 32;
    __shared__ __align__(16) int8_t s_xq[kTokPass][xs];
    __shared__ float s_xd[kTokPass][nbt];
    __shared__ float s_xs[kTokPass][nbt];

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, l16 = lane & 15, hi = lane >> 4;
    const int row0 = blockIdx.x * kRowsPerBlock + wave * 16;
    const bool r_ok = row0 + l16 < L;
    const int nsb = I / 256;
    const uint8_t* wrow = grp.w2_packed + (size_t)(r_ok ? row0 + l16 : 0) * nsb * kQ4Bytes;

    for (int off = 0; off < grp.count; off += kTokPass) {
        const int nc = min(kTokPass, grp.count - off);
        const uint8_t* xb = inter_img + (size_t)(grp.tok_offset + off) * col_bytes;
        float acc[2][8] = {};
        for (int k0 = 0; k0 < I; k0 += kW2Tile) {
            __syncthreads();
            for (int idx = threadIdx.x; idx < kTokPass * (kW2Tile / 16); idx += blockDim.x) {
                const int j = idx / (kW2Tile / 16), u = idx % (kW2Tile / 16);
                uint4 v = make_uint4(0, 0, 0, 0);
                if (j < nc) v = reinterpret_cast<const uint4*>(xb + (size_t)j * col_bytes + k0)[u];
                *reinterpret_cast<uint4*>(&s_xq[j][u * 16]) = v;
            }
            for (int idx = threadIdx.x; idx < kTokPass * nbt; idx += blockDim.x) {
                const int j = idx / nbt, f = idx % nbt;
                float d = 0.0f, sm = 0.0f;
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * col_bytes + I;
                    d = reinterpret_cast<const float*>(xc)[k0 / 32 + f];
                    sm = reinterpret_cast<const float*>(xc + dsz)[k0 / 32 + f];
                }
                s_xd[j][f] = d;
                s_xs[j][f] = sm;
            }
            __syncthreads();

            for (int c = 0; c < kW2Tile / 256; ++c) {
                const uint8_t* blk = wrow + (size_t)(k0 / 256 + c) * kQ4Bytes;
                uint32_t hdr[4] = {0u, 0u, 0u, 0u};
                if (r_ok) __builtin_memcpy(hdr, blk, 16);
                uint32_t h[8][4];
                float dd[8], dmin[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) h[k][i] = __shfl_sync(0xFFFFFFFFu, hdr[i], 2 * k + hi);
                    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h[k][0]));
                    dd[k] = f.x;
                    dmin[k] = f.y;
                }
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    int w[8] = {};
                    if (r_ok) {
                        const uint8_t* q = blk + 16 + 32 * (b >> 1);
#pragma unroll
                        for (int k = 0; k < 8; ++k) w[k] = (int)((ld32(q + 4 * k) >> (4 * (b & 1))) & 0x0F0F0F0Fu);
                    }
                    float dsc[8], dmm[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        int sc, m;
                        if (b < 4) {
                            sc = q4_sbyte(h[k], b) & 63;
                            m = q4_sbyte(h[k], b + 4) & 63;
                        } else {
                            sc = (q4_sbyte(h[k], b + 4) & 0xF) | ((q4_sbyte(h[k], b - 4) >> 6) << 4);
                            m = (q4_sbyte(h[k], b + 4) >> 4) | ((q4_sbyte(h[k], b) >> 6) << 4);
                        }
                        dsc[k] = dd[k] * (float)sc;
                        dmm[k] = dmin[k] * (float)m;
                    }
                    const nc_i32x4 wa = {w[0], w[1], w[2], w[3]};
                    const nc_i32x4 wb = {w[4], w[5], w[6], w[7]};
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const int j = t * 16 + l16;
                        const int8_t* xr = &s_xq[j][c * 256 + b * 32];
                        const int4 x01 = *reinterpret_cast<const int4*>(xr);
                        const int4 x23 = *reinterpret_cast<const int4*>(xr + 16);
                        const nc_i32x4 xa = {x01.x, x01.y, x01.z, x01.w};
                        const nc_i32x4 xb4 = {x23.x, x23.y, x23.z, x23.w};
                        nc_i32x8 dot = {0, 0, 0, 0, 0, 0, 0, 0};
                        dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, wa, true, xa, dot, false);
                        dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, wb, true, xb4, dot, false);
                        const float dx = s_xd[j][c * 8 + b], sx = s_xs[j][c * 8 + b];
#pragma unroll
                        for (int k = 0; k < 8; ++k) acc[t][k] += dsc[k] * dx * (float)dot[k] - dmm[k] * sx;
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int tok = t * 16 + l16;
            if (tok >= nc) continue;
            const int task = grp.tok_offset + off + tok;
            const float wt = tok_w[task];
            float* dst = latent_accum + (size_t)tok_ids[task] * L;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int row = row0 + 2 * k + hi;
                if (row < L) atomicAdd(dst + row, wt * acc[t][k]);
            }
        }
    }
#endif
}

}  // namespace

bool nc_moe_wmma_on() {
    static const bool on = [] {
        const char* e = std::getenv("NC_MOE_WMMA");
        return !(e && e[0] == '0');
    }();
    return on;
}

void nc_moe_w1_q3k_wmma(const uint8_t* latent_img, const GpuExpertGroup* d_groups, const int32_t* tok_ids, int n_groups,
                        __nv_bfloat16* inter_out, int L, int I, size_t col_bytes, float clamp_scale, cudaStream_t stream) {
    const size_t smem = (size_t)kTokPass * (L + 16) + (size_t)kTokPass * (L / 32) * sizeof(float);
    dim3 grid((unsigned)((I + kRowsPerBlock - 1) / kRowsPerBlock), (unsigned)n_groups);
    k_moe_w1_q3k_wmma<<<grid, 256, smem, stream>>>(latent_img, d_groups, tok_ids, inter_out, L, I, col_bytes, clamp_scale);
}

void nc_moe_w2_q4k_wmma(const uint8_t* inter_img, const GpuExpertGroup* d_groups, const int32_t* tok_ids, const float* tok_w,
                        int n_groups, float* latent_accum, int L, int I, size_t col_bytes, size_t dsz, cudaStream_t stream) {
    dim3 grid((unsigned)((L + kRowsPerBlock - 1) / kRowsPerBlock), (unsigned)n_groups);
    k_moe_w2_q4k_wmma<<<grid, 256, 0, stream>>>(inter_img, d_groups, tok_ids, tok_w, latent_accum, L, I, col_bytes, dsz);
}

#else

bool nc_moe_wmma_on() { return false; }
void nc_moe_w1_q3k_wmma(const uint8_t*, const GpuExpertGroup*, const int32_t*, int, __nv_bfloat16*, int, int, size_t, float,
                        cudaStream_t) {}
void nc_moe_w2_q4k_wmma(const uint8_t*, const GpuExpertGroup*, const int32_t*, const float*, int, float*, int, int, size_t, size_t,
                        cudaStream_t) {}

#endif

}  // namespace strata::nemochonk
