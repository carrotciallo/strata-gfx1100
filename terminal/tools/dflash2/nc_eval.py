"""Offline DFlash2 acceptance on NemoChonk taps (NC_DF2_TAP_FILE), teacher-forced on the model's own greedy output.

Drafter math follows terminal/tools/dflash2/dflash2_ref.py (z-lab DFlash2DraftModel), on the GPU.
usage: python nc_eval.py <drafter_dir> <gguf> <taps...>  [--variants v1,v2] [--anchors N]
"""
import json, struct, sys, os, argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../engine/third_party/strata-gguf-py"))
import types
sys.modules.setdefault("yaml", types.ModuleType("yaml"))  # gguf/metadata.py imports it; the reader does not use it
from gguf import GGUFReader
from gguf.quants import dequantize

dev = torch.device("cuda")
ID_INST_END, ID_THINK, ID_THINK_END, ID_EOS = 4, 34, 35, 2


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        raw = np.asarray(mm[base + a: base + b])
        assert v["dtype"] in ("BF16", "F32", "F16"), v["dtype"]
        if v["dtype"] == "BF16":
            t = torch.from_numpy(raw.view(np.int16).copy()).view(torch.bfloat16)
        elif v["dtype"] == "F16":
            t = torch.from_numpy(raw.view(np.float16).copy())
        else:
            t = torch.from_numpy(raw.view(np.float32).copy())
        out[k] = t.reshape(v["shape"])
    return out


def gguf_tensor(reader, name):
    for t in reader.tensors:
        if t.name == name:
            shape = [int(x) for x in t.shape][::-1]  # GGUF lists dims fastest first
            while len(shape) > 1 and shape[0] == 1:
                shape = shape[1:]
            a = np.ascontiguousarray(dequantize(t.data, t.tensor_type), dtype=np.float32)
            return torch.from_numpy(a.reshape(shape))
    raise KeyError(name)


def rms(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class Drafter:
    def __init__(self, ddir, embed, head):
        cfg = json.load(open(os.path.join(ddir, "config.json")))
        dc = cfg["dflash_config"]
        self.H, self.L = cfg["hidden_size"], cfg["num_hidden_layers"]
        self.NH, self.NKV, self.HD = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.win = cfg["sliding_window"]
        self.layer_types = cfg.get("layer_types", ["sliding_attention"] * self.L)
        self.no_rope = set(cfg.get("no_rope_layers", []))
        self.theta = cfg.get("rope_parameters", {}).get("rope_theta", cfg.get("rope_theta", 10000.0))
        self.eps = cfg["rms_norm_eps"]
        self.gs, self.ks = dc["conv_group_size"], dc["conv_kernel_size"]
        self.mask_id, self.top_k, self.block = dc["mask_token_id"], dc["selector_top_k"], dc["block_size"]
        self.taps = dc["target_layer_ids"]
        w = load_safetensors(os.path.join(ddir, "model.safetensors"))
        self.w = {k: (v.to(dev) if "codebook" in k else v.float().to(dev)) for k, v in w.items()}
        self.embed, self.head = embed, head  # device bf16
        self.inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.HD, 2, dtype=torch.float32, device=dev) / self.HD))

    def cos_sin(self, pos):
        fr = pos.float()[:, None] * self.inv_freq[None, :]
        emb = torch.cat([fr, fr], dim=-1)
        return emb.cos(), emb.sin()

    def rope(self, l, x, cos, sin):
        return x if l in self.no_rope else x * cos[:, None, :] + rotate_half(x) * sin[:, None, :]

    def set_context(self, feats):
        w = self.w
        h = rms(feats @ w["fc.weight"].T, w["hidden_norm.weight"], self.eps)
        n = h.shape[0]
        cos, sin = self.cos_sin(torch.arange(n, device=dev))
        self.Kc, self.Vc = [], []
        for l in range(self.L):
            p = "layers.%d.self_attn." % l
            k = rms((h @ w[p + "k_proj.weight"].T).view(n, self.NKV, self.HD), w[p + "k_norm.weight"], self.eps)
            k = self.rope(l, k, cos, sin)
            v = (h @ w[p + "v_proj.weight"].T).view(n, self.NKV, self.HD)
            self.Kc.append(k.permute(1, 0, 2).contiguous())
            self.Vc.append(v.permute(1, 0, 2).contiguous())

    def conv(self, x, dyn, base):
        b, H = x.shape
        groups = H // self.gs
        blocks = x.view(b, groups, self.gs)
        out = torch.zeros_like(blocks)
        for o in range(base.shape[0]):
            vals = blocks if o == 0 else F.pad(blocks[:-o], (0, 0, 0, 0, o, 0))
            out = out + base[o].float().view(1, groups, self.gs) * vals + dyn[:, o, :, None] * vals
        return out.view(b, H)

    def prepare(self, x, p):
        groups = self.H // self.gs
        dyn = (x @ self.w[p + "kernel_projection.weight"].T).view(x.shape[0], 2, self.ks, groups)
        return self.conv(x, dyn[:, 0], self.w[p + "base_kernel"][0]), dyn[:, 1]

    def finish(self, x, dyn, p):
        return self.conv(x, dyn, self.w[p + "base_kernel"][1])

    @torch.no_grad()
    def draft(self, s, anchor, b):
        w = self.w
        H, NH, NKV, HD = self.H, self.NH, self.NKV, self.HD
        ids = torch.tensor([anchor] + [self.mask_id] * (b - 1), device=dev)
        h = self.embed[ids].float()
        pos = torch.arange(s, s + b, device=dev)
        cos, sin = self.cos_sin(pos)
        for l in range(self.L):
            full = self.layer_types[l] == "full_attention"
            lo = 0 if full else max(0, s - self.win + 1)
            p = "layers.%d." % l
            r = h
            x = rms(h, w[p + "input_layernorm.weight"], self.eps)
            x, kdyn = self.prepare(x, p + "attention_conv.")
            q = rms((x @ w[p + "self_attn.q_proj.weight"].T).view(b, NH, HD), w[p + "self_attn.q_norm.weight"], self.eps)
            kn = rms((x @ w[p + "self_attn.k_proj.weight"].T).view(b, NKV, HD), w[p + "self_attn.k_norm.weight"], self.eps)
            vn = (x @ w[p + "self_attn.v_proj.weight"].T).view(b, NKV, HD)
            q, kn = self.rope(l, q, cos, sin), self.rope(l, kn, cos, sin)
            K = torch.cat([self.Kc[l][:, lo:s, :], kn.permute(1, 0, 2)], dim=1)
            V = torch.cat([self.Vc[l][:, lo:s, :], vn.permute(1, 0, 2)], dim=1)
            kpos = torch.cat([torch.arange(lo, s, device=dev), pos])
            vis = torch.ones(b, K.shape[1], dtype=torch.bool, device=dev) if full else \
                (pos[:, None] - kpos[None, :]).abs() < self.win
            rep = NH // NKV
            sc = torch.einsum("bhd,hkd->hbk", q, K.repeat_interleave(rep, 0)) * (HD ** -0.5)
            att = torch.softmax(sc.masked_fill(~vis[None], float("-inf")), dim=-1)
            o = torch.einsum("hbk,hkd->bhd", att, V.repeat_interleave(rep, 0)).reshape(b, NH * HD)
            o = self.finish(o @ w[p + "self_attn.o_proj.weight"].T, kdyn, p + "attention_conv.")
            h = r + o
            r = h
            x = rms(h, w[p + "post_attention_layernorm.weight"], self.eps)
            x, mdyn = self.prepare(x, p + "mlp_conv.")
            m = (F.silu(x @ w[p + "mlp.gate_proj.weight"].T) * (x @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
            h = r + self.finish(m, mdyn, p + "mlp_conv.")
        out = rms(h, w["norm.weight"], self.eps)[1:]
        logits = (out.to(torch.bfloat16) @ self.head.T).float()
        unary, cand = torch.topk(logits, self.top_k, dim=-1)
        hp = out @ w["candidate_selector.hidden_projection.weight"].T
        A, B = w["candidate_selector.predecessor_codebook"], w["candidate_selector.successor_codebook"]
        pred, path = anchor, []
        for i in range(b - 1):
            sc = unary[i] + (B[cand[i]].float() @ (A[pred].float() * hp[i]))
            pred = int(cand[i][int(torch.argmax(sc))])
            path.append(pred)
        return path, logits.argmax(-1).tolist()


def read_taps(path):
    with open(path, "rb") as f:
        magic, ver, H, R, nt = struct.unpack("<5i", f.read(20))
        assert magic == 0x5444434E and ver == 1
        blocks = struct.unpack("<%di" % nt, f.read(4 * nt))
        data = f.read()
    rec = 8 + 4 * nt * R * H
    n = len(data) // rec
    arr = np.frombuffer(data[: n * rec], dtype=np.uint8).reshape(n, rec)
    meta = arr[:, :8].copy().view(np.int32)
    taps = arr[:, 8:].copy().view(np.float32).reshape(n, nt, R, H)
    return blocks, meta[:, 0], meta[:, 1], taps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("drafter")
    ap.add_argument("gguf")
    ap.add_argument("taps", nargs="+")
    ap.add_argument("--variants", default="head,next,mean,sum,headnorm")
    ap.add_argument("--anchors", type=int, default=200)
    a = ap.parse_args()

    rd = GGUFReader(a.gguf)
    names = [t.name for t in rd.tensors]
    print("hc tensors (sample):", [n for n in names if "hc_" in n][:8])
    embed = gguf_tensor(rd, "token_embd.weight").to(torch.bfloat16).to(dev)
    head = gguf_tensor(rd, "output.weight").to(torch.bfloat16).to(dev)
    head_read = gguf_tensor(rd, "hc_head_read.weight").float().to(dev)
    final_norm = gguf_tensor(rd, "output_norm.weight").float().to(dev)
    # "next": each tap mixed with the read factors of the block after it (the head's for the last block)
    nblk = 1 + max(int(n.split(".")[1]) for n in names if n.startswith("blk."))
    def next_read(b):
        return head_read if b + 1 >= nblk else gguf_tensor(rd, "blk.%d.hc_attn_read.weight" % (b + 1)).float().to(dev)
    print("embed", tuple(embed.shape), "head", tuple(head.shape), "hc_head_read", head_read.tolist())
    d = Drafter(a.drafter, embed, head)
    print("drafter taps", d.taps, "block", d.block, "top_k", d.top_k, "conv", d.ks)

    for tp in a.taps:
        blocks, pos, tok, taps = read_taps(tp)
        assert list(blocks) == list(d.taps), (blocks, d.taps)
        # the generated region starts after the prompt's last [/INST] (and [THINK][/THINK] for reasoning none)
        start = int(np.where(tok == ID_INST_END)[0][-1]) + 1
        if start + 1 < len(tok) and tok[start] == ID_THINK and tok[start + 1] == ID_THINK_END:
            start += 2
        S = torch.from_numpy(taps).to(dev)  # [n, nt, R, H]
        for var in a.variants.split(","):
            if var == "mean":
                feats = S.mean(2)
            elif var == "sum":
                feats = S.sum(2)
            elif var == "head":
                feats = (S * head_read.view(1, 1, -1, 1)).sum(2)
            elif var == "next":
                nr = torch.stack([next_read(b) for b in blocks])  # [nt, R]
                feats = (S * nr.view(1, len(blocks), -1, 1)).sum(2)
            elif var == "headnorm":
                feats = rms((S * head_read.view(1, 1, -1, 1)).sum(2), final_norm, 1e-5)
            else:
                raise SystemExit("unknown variant " + var)
            feats = feats.reshape(feats.shape[0], -1)
            d.set_context(feats)
            n = len(tok)
            anchors = list(range(start, n - d.block))
            step = max(1, len(anchors) // a.anchors)
            acc_full, acc_w4, top1_acc, cnt = 0, 0, 0, 0
            for s in anchors[::step]:
                path, top1 = d.draft(s, int(tok[s]), d.block)
                truth = tok[s + 1: s + d.block].tolist()
                k = 0
                while k < len(path) and path[k] == truth[k]:
                    k += 1
                acc_full += 1 + k
                acc_w4 += 1 + min(k, 3)
                top1_acc += int(top1[0] == truth[0])
                cnt += 1
            print(f"{os.path.basename(tp):14s} {var:9s} anchors={cnt:4d} tok/round full={acc_full/cnt:.2f} "
                  f"window4={acc_w4/cnt:.2f} first-token={top1_acc/cnt:.1%}  (gen tokens {n-start}, |feat| {feats[start:].norm(dim=-1).mean():.0f})")


if __name__ == "__main__":
    main()
