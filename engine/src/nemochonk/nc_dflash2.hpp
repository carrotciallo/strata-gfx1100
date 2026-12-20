// engine/src/nemochonk/nc_dflash2.hpp - DFlash2 block-diffusion drafter for NemoChonk (TensorFold NemoChonk-Nano-95B-A7B-DFlash2).
//
// Context: after the target blocks in `tap_blocks` the engine reads each row's wide residual with the head's readout and
// output norm (the same math as the final readout); the 5 taps -> fc -> RMSNorm -> per layer K (head-normed, roped except
// in the no-rope layer) and V into a ring indexed by position. Block: row 0 = the anchor token's embedding, rows 1.. = the
// mask token's. Each of the 5 layers: RMSNorm -> grouped dynamic causal convolution along the block rows -> attention over
// the ring and the block (non-causal inside the block) -> o_proj -> convolution; then the same around a SwiGLU MLP. Draft
// rows are normed, scored with the target's head (top-32) and a rank-256 bilinear selector (on the host) walks them.
//
// The checkpoint was trained with 16-row blocks; a 4-row block (3 drafts, the verify window the 7900 XT can afford) keeps
// nearly all of the acceptance (terminal/tools/dflash2/README.md). The large matrices are quantized to Q8_0 on load so
// they run through the engine's M <= 6 GEMV. A draft stops at the first pick whose head probability within the top-k is
// below min_p (0.5): each verified token costs about 5 ms of MoE work on this card, so a likely miss is not worth it.
// Tuning: NC_DF2_BLOCK (2..6 rows, default 4), NC_DF2_MIN_P.
#pragma once

#include "nc_kernels.cuh"
#include "nc_safetensors.hpp"

#include <string>
#include <vector>

namespace strata::nemochonk {

class NcDflash2 {
public:
    ~NcDflash2();

    // Reads <dir>/config.json and model.safetensors onto device dev. H = target hidden size.
    bool load(const std::string& dir, int dev, int H, std::string& err);
    bool alloc_taps(int rows, std::string& err);   // rows = the engine's largest forward chunk
    size_t device_bytes() const { return dev_bytes_; }

    const std::vector<int>& tap_blocks() const { return taps_; }
    int n_draft() const { return block_ - 1; }

    // Tap buffer [alloc_taps rows][n_taps * H]: the engine writes column block k (row pitch tap_pitch()) after tap_blocks()[k].
    __nv_bfloat16* tap_buf() const { return d_feat_; }
    size_t tap_pitch() const { return (size_t)taps_.size() * H_; }

    // Adds context rows pos0 .. pos0+T-1 from tap_buf() rows 0..T-1. toks: the tokens at those positions (tags).
    void add_context(int T, int pos0, const int* toks, cublasHandle_t cublas, cudaStream_t stream);
    // First position p such that every ring row in [p, s) holds position p's row for these tokens.
    int context_lo(int s, const std::vector<int>& active) const;

    // Drafts n_draft() tokens after `anchor` at position s. emb: device bf16 [block][H] rows (anchor, then masks).
    bool draft(const __nv_bfloat16* emb, int anchor, int s, int lo, const NcLinearWeight& head, int vocab,
               cublasHandle_t cublas, cudaStream_t stream, std::vector<int>& out, std::string& err);
    int mask_id() const { return mask_id_; }
    int block() const { return block_; }

private:
    struct Layer {
        NcLinearWeight q, k, v, o, gate, up, down, akp, mkp;   // akp / mkp: attention / mlp conv kernel projections
        __nv_bfloat16 *in_ln = nullptr, *post_ln = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        float *abase = nullptr, *mbase = nullptr;               // [2][ks][H]
        __nv_bfloat16 *kring = nullptr, *vring = nullptr;      // [cap][NKV][HD]
        bool rope = true, full = false;
    };
    bool upload_q8(const SafetensorsDir& st, const std::string& name, int N, int K, NcLinearWeight& w, std::string& err);
    bool upload_bf16(const SafetensorsDir& st, const std::string& name, size_t n, __nv_bfloat16*& d, std::string& err);
    void* dalloc(size_t bytes);
    void linear(const __nv_bfloat16* A, const NcLinearWeight& W, __nv_bfloat16* C, int M, cublasHandle_t cublas, cudaStream_t stream);

    int H_ = 0, NH_ = 0, NKV_ = 0, HD_ = 0, FF_ = 0, L_ = 0, win_ = 0, gs_ = 0, ks_ = 0, mask_id_ = 0, top_k_ = 0, rank_ = 0;
    int block_ = 4, cap_ = 0;
    float eps_ = 1e-6f, theta_ = 10000.f, min_p_ = 0.5f;
    std::vector<int> taps_;
    std::vector<Layer> layers_;
    NcLinearWeight fc_, hp_;
    __nv_bfloat16 *hidden_norm_ = nullptr, *norm_ = nullptr;
    __nv_bfloat16* d_feat_ = nullptr;
    std::vector<int> ring_pos_, ring_tok_;
    std::vector<void*> allocs_;
    size_t dev_bytes_ = 0;
    // scratch
    __nv_bfloat16 *d_x_ = nullptr, *d_xc_ = nullptr, *d_q_ = nullptr, *d_k_ = nullptr, *d_v_ = nullptr, *d_o_ = nullptr,
                  *d_t_ = nullptr, *d_g_ = nullptr, *d_u_ = nullptr, *d_dyn_ = nullptr, *d_deq_ = nullptr;
    float *d_h_ = nullptr, *d_logits_ = nullptr, *d_cval_ = nullptr, *d_hp_ = nullptr, *d_part_val_ = nullptr;
    int *d_cid_ = nullptr, *d_part_id_ = nullptr;
    uint8_t* d_act_ = nullptr;
    size_t deq_elems_ = 0;
    // selector codebooks stay on the host (only a few rows are read per draft)
    std::vector<uint16_t> pred_cb_, succ_cb_;
    std::vector<float> h_cval_, h_hp_;
    std::vector<int> h_cid_;
};

}  // namespace strata::nemochonk
