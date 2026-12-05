# Release weights -> engine weight file (maintainer step, once per release; users download the result: weights.py).
#
#     python -m nenya_mac.convert <release folder | Hub repo id> <out.oe> [--revision REV]
#                                  [--dense q8] [--experts q8] [--head q4x64] [--fold f32]
#
# Reads the release's config.json and safetensors one tensor at a time (memory-mapped; ~1 min and 8.4 GB peak resident
# memory on Linux, the mapped files included) and writes the engine's own format, .oe: quantised
# matrices, the mHC boundaries folded into the output projections, the screened LM head, the Engram tables and
# hashing buffers. Next to it, <out>.json records the provenance (source, revision, sha256 of input and output). Needs numpy, torch and safetensors (pip install "nenya-mac[convert]") and
# nothing else: no training code, tokenizer or engine sources. It also converts a fine-tune saved in the release's
# format, for use with NENYA_MAC_WEIGHTS=<file.oe>.
#
# The format is the engine's own: the engine's development converter defines it on the training model; quantize() and
# Writer below are copied from it verbatim, and the walk writes the same tensors in the same order from the release's
# names, so both converters give byte-identical files. load_release_as_training() reads the release back into
# training names, for that check.

import argparse
import hashlib
import json
import os
import struct
import sys

import numpy as np

DEFAULT_FORMATS = {"dense": "q8", "experts": "q8", "head": "q4x64", "fold": "f32"}   # the engine's defaults
CHOICES = {"dense": ("f16", "q8", "q4"), "experts": ("f16", "q8", "q4"), "head": ("f16", "q8", "q4", "q4x", "q4x64"),
           "fold": ("f16", "f32")}
GDN_GATE = "sigmoid"      # the GDN-2 output gate as trained (fla FusedRMSNormGated(activation="sigmoid"))

# --------------------------------------------------------------------------- the engine format (copied verbatim)
ALIGN = 16384
GROUP = 32


def quantize(w, fmt, GROUP=GROUP):
    """w: float32 [N, K] (or [..., K]). Returns (dict of arrays to store, dequantised float32 copy).
    q8/q4 use groups of GROUP consecutive weights along K."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    if fmt == "f32":
        return {"w": w}, w.copy()
    if fmt == "f16":
        h = w.astype(np.float16)
        return {"w": h}, h.astype(np.float32)
    K = w.shape[-1]
    assert K % GROUP == 0, f"K={K} is not a multiple of {GROUP}"
    g = w.reshape(*w.shape[:-1], K // GROUP, GROUP)
    if fmt == "q8":
        amax = np.abs(g).max(-1, keepdims=True)
        s = (amax / 127.0).astype(np.float16)
        sf = s.astype(np.float32)
        safe = np.where(sf == 0, 1.0, sf)
        q = np.clip(np.rint(g / safe), -127, 127).astype(np.int8)
        deq = (q.astype(np.float32) * sf).reshape(w.shape)
        return {"w": q.reshape(w.shape), "s": s[..., 0]}, deq
    if fmt == "q4":
        lo = g.min(-1, keepdims=True)
        hi = g.max(-1, keepdims=True)
        s = ((hi - lo) / 15.0).astype(np.float16)
        m = lo.astype(np.float16)
        sf, mf = s.astype(np.float32), m.astype(np.float32)
        safe = np.where(sf == 0, 1.0, sf)
        q = np.clip(np.rint((g - mf) / safe), 0, 15).astype(np.uint32)
        deq = (q.astype(np.float32) * sf + mf).reshape(w.shape)
        qr = q.reshape(*w.shape[:-1], K // 8, 8)
        packed = np.zeros(qr.shape[:-1], dtype=np.uint32)
        for i in range(8):
            packed |= qr[..., i] << np.uint32(4 * i)
        sm = np.stack([s[..., 0], m[..., 0]], -1)       # half2 (scale, min) per group
        return {"w": packed, "s": sm}, deq
    raise ValueError(fmt)


class Writer:
    """Streams each tensor to a temporary data file as it is added (constant RAM at any model size); write()
    then emits magic + header + the data. store=False: only compute the effective weights, keep nothing."""
    def __init__(self, store=True, tmp_path=None):
        self.store = store
        self.meta = {}          # name -> {offset, nbytes, dtype, shape}
        self.mats = {}          # name -> {fmt, N, K, E, G}
        self.off = 0
        self.tmp = None
        if store:
            import tempfile
            self.tmp = tempfile.NamedTemporaryFile(dir=tmp_path, delete=False, suffix=".oe.data")

    def add(self, name, arr):
        if not self.store:
            return
        arr = np.ascontiguousarray(arr)
        assert name not in self.meta, name
        self.meta[name] = {"offset": self.off, "nbytes": int(arr.nbytes), "dtype": str(arr.dtype),
                           "shape": list(arr.shape)}
        self.tmp.write(arr.tobytes())
        pad = (arr.nbytes + ALIGN - 1) // ALIGN * ALIGN - arr.nbytes
        self.tmp.write(b"\0" * pad)
        self.off += arr.nbytes + pad

    def f32(self, name, t):
        self.add(name, _np(t).astype(np.float32))

    def f16(self, name, t):
        self.add(name, _np(t).astype(np.float16))

    def mat(self, name, w, fmt, experts=False, group=GROUP, want="deq"):
        """w: [N, K] or [E, N, K] float. Returns the dequantised float32 copy (what the engine computes with),
        or with want="parts" the stored arrays (used to keep huge expert stacks quantised in the reference)."""
        w = _np(w).astype(np.float32)
        parts, deq = quantize(w, fmt, group)
        self.add(name + ".w", parts["w"])
        if "s" in parts:
            self.add(name + ".s", parts["s"])
        self.mats[name] = {"fmt": fmt, "N": int(w.shape[-2]), "K": int(w.shape[-1]),
                           "E": int(w.shape[0]) if experts else 0, "G": group}
        return parts if want == "parts" else deq

    def write(self, path, config):
        import shutil
        header = {"config": config, "mats": self.mats, "tensors": self.meta, "data_start": 0}
        for _ in range(3):                        # data_start depends on the header length: iterate to a fixpoint
            hb = json.dumps(header).encode()
            ds = (16 + len(hb) + ALIGN - 1) // ALIGN * ALIGN
            if ds == header["data_start"]:
                break
            header["data_start"] = ds
        hb = json.dumps(header).encode()
        self.tmp.flush()
        with open(path, "wb") as f:
            f.write(b"OLMOEDGE")
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            f.write(b"\0" * (header["data_start"] - 16 - len(hb)))
            with open(self.tmp.name, "rb") as d:
                shutil.copyfileobj(d, f, 64 << 20)
        self.tmp.close()
        os.unlink(self.tmp.name)
        return header["data_start"] + self.off


def _np(t):
    import torch
    if isinstance(t, torch.Tensor):
        return t.detach().float().cpu().numpy() if t.is_floating_point() else t.detach().cpu().numpy()
    return np.asarray(t)


# --------------------------------------------------------------------------- the release, read lazily
class Release:
    """A release folder's config.json and tensors (by their Hugging Face names), each read when asked for."""

    def __init__(self, folder):
        from safetensors import safe_open
        self.folder = folder
        with open(os.path.join(folder, "config.json")) as f:
            self.config = json.load(f)
        index = os.path.join(folder, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                names = sorted(set(json.load(f)["weight_map"].values()))
        else:
            names = ["model.safetensors"]
        self.files = [os.path.join(folder, n) for n in names]
        self._where = {}
        for path in self.files:
            handle = safe_open(path, framework="pt")
            for key in handle.keys():
                self._where[key] = handle

    def __contains__(self, name):
        return name in self._where

    def __call__(self, name):
        """The tensor, floating point as float32 (the release stores bf16 and fp32), integers as stored."""
        t = self._where[name].get_tensor(name)
        return t.float() if t.is_floating_point() else t

    def cat(self, names, dim=0):
        import torch
        return torch.cat([self(n) for n in names], dim)


def resolve_source(source, revision=None):
    """(local folder, Hub repo id or None, commit or None): `source` is a release folder or a Hub repo id."""
    if os.path.isdir(source):
        return source, None, None
    from huggingface_hub import HfApi, snapshot_download
    sha = HfApi().model_info(source, revision=revision).sha
    folder = snapshot_download(source, revision=sha,
                               allow_patterns=["config.json", "*.safetensors", "model.safetensors.index.json"])
    return folder, source, sha


# --------------------------------------------------------------------------- release -> engine file
def export_release(R, fmts, path):
    """Write the engine file `path` from the release R. Returns the engine config (the file header's "config").
    Mirrors the engine converter's export() step for step: same tensors, same order, same arithmetic."""
    import torch

    hf, cfg = R.config, R.config["training_config"]
    D, NS, NH = cfg["emb_dim"], cfg["n"], cfg["n_heads"]
    assert hf["rms_norm_eps"] == 1e-5 and hf["mla_kv_norm_eps"] == 1e-6, "engine: norm eps 1e-5, MLA kv_norm eps 1e-6"
    assert hf["linear_conv_kernel_dim"] == 4, "engine supports GDN-2 short conv width 4"
    W = Writer(store=True, tmp_path=os.path.dirname(os.path.abspath(path)))

    blocks = []
    outs = {}          # (i, "att"|"ffn") -> (effective output weight [D, K], bias or None)
    thetas = {}        # (i, "att"|"ffn") -> f16-rounded theta [NTH, NS*D]
    gdn = mla = moe = dense = None     # one block of each kind, for the shapes in the config
    n_blocks = hf["num_hidden_layers"]
    for i in range(n_blocks):
        p = f"model.layers.{i}."
        info = {}
        for s in ("att", "ffn"):
            m = f"{p}mHC_{s}."
            thetas[(i, s)] = W.mat(f"b{i}.{s}.theta", R(m + "theta.weight"), "f16")
            prm = torch.cat([torch.stack([R(m + "alpha_pre"), R(m + "alpha_post"), R(m + "alpha_res")]).reshape(3),
                             R(m + "beta_pre").reshape(-1), R(m + "beta_post").reshape(-1),
                             R(m + "beta_res").reshape(-1)])
            W.f32(f"b{i}.{s}.prm", prm)
        W.f32(f"b{i}.n1", R(p + "norm1.weight"))
        W.f32(f"b{i}.n2", R(p + "norm2.weight"))

        if p + "att_latent.W_KU.weight" in R:
            info["att"] = "mla"
            a = p + "att_latent."
            mla = mla or a
            W.mat(f"b{i}.mla.in", R.cat([a + "W_KVD.weight", a + "W_query.weight", a + "W_gate.weight"]), fmts["dense"])
            W.f32(f"b{i}.mla.kvw", R(a + "kv_norm.weight"))
            W.mat(f"b{i}.mla.wku", R(a + "W_KU.weight"), "f16")
            W.mat(f"b{i}.mla.wvu", R(a + "W_VU.weight"), "f16")
            wo = W.mat(f"b{i}.mla.out", R(a + "out_proj.weight"), fmts["dense"])
            bias = R(a + "out_proj.bias")
            outs[(i, "att")] = (wo, _np(bias).astype(np.float32))
            W.f32(f"b{i}.mla.outb", bias)
        else:
            info["att"] = "gdn"
            g = p + "gda_att."
            gdn = gdn or g
            W.mat(f"b{i}.gdn.in", R.cat([g + n + ".weight" for n in ("q_proj", "k_proj", "v_proj", "b_proj", "w_proj",
                                                                      "f_proj.0", "g_proj.0")]), fmts["dense"])
            cw = torch.cat([R(g + c + "_conv1d.weight")[:, 0] for c in ("q", "k", "v")], 0)     # [C3, 4]
            W.f32(f"b{i}.gdn.cw", cw.t().contiguous())                                             # [4, C3]
            W.mat(f"b{i}.gdn.f1", R(g + "f_proj.1.weight"), "f16")
            W.mat(f"b{i}.gdn.g1", R(g + "g_proj.1.weight"), "f16")
            W.f32(f"b{i}.gdn.g1b", R(g + "g_proj.1.bias"))
            W.f32(f"b{i}.gdn.alog", R(g + "A_log"))
            W.f32(f"b{i}.gdn.dtb", R(g + "dt_bias"))
            W.f32(f"b{i}.gdn.onw", R(g + "o_norm.weight"))
            outs[(i, "att")] = (W.mat(f"b{i}.gdn.out", R(g + "o_proj.weight"), fmts["dense"]), None)

        f = p + "ff."
        if f + "gate.weight" in R:
            info["ffn"] = "moe"
            moe = moe or f
            W.mat(f"b{i}.moe.router", R(f + "gate.weight"), "f32")
            W.f32(f"b{i}.moe.qb", R(f + "balancer.bias"))
            W.mat(f"b{i}.moe.in", R.cat([f + "expert_down.weight", f + "fc1_shared.weight", f + "fc2_shared.weight"]),
                  fmts["dense"])
            gu = R(f + "w_gate_up").transpose(1, 2).contiguous()            # [E, 2H, DL]
            W.mat(f"b{i}.moe.gu", gu, fmts["experts"], experts=True, want="parts")
            del gu
            dn = R(f + "w_down").transpose(1, 2).contiguous()               # [E, DL, H]
            W.mat(f"b{i}.moe.dn", dn, fmts["experts"], experts=True, want="parts")
            del dn
            deq = W.mat(f"b{i}.moe.out", R.cat([f + "expert_up.weight", f + "fc3_shared.weight"], 1), fmts["dense"])
            outs[(i, "ffn")] = (deq, None)
        elif f + "fc3.weight" in R:
            # SwiGLU (fc3(silu(fc1 x) * fc2 x), no biases): [fc1 | fc2] as one matrix, gate rows first
            info["ffn"] = "dense_glu"
            dense = dense or f
            assert not any(f + n + ".bias" in R for n in ("fc1", "fc2", "fc3")), "engine: SwiGLU FFN without biases"
            W.mat(f"b{i}.ffd.gu", R.cat([f + "fc1.weight", f + "fc2.weight"]), fmts["dense"])
            outs[(i, "ffn")] = (W.mat(f"b{i}.ffd.dn", R(f + "fc3.weight"), fmts["dense"]), None)
        else:
            raise ValueError(f"block {i}: neither an MoE nor a SwiGLU feed-forward (the release's two kinds)")
        blocks.append(info)

    # Folded mHC boundaries: the next sublayer's projection of THIS sublayer's output, theta_next . xl, is
    # linear in the output GEMV's input a: theta_s (W a + b) = (theta_s W) a + theta_s b. F = [theta_s W]
    # (s = 0..NS-1, NTH rows each) runs as extra fp32 rows beside the output GEMV.
    for i in range(n_blocks):
        for s, nxt in (("att", (i, "ffn")), ("ffn", (i + 1, "att"))):
            if nxt not in thetas:
                continue
            wo, bo = outs[(i, s)]
            th = thetas[nxt].reshape(-1, NS, D).astype(np.float64)                  # [NTH, NS, D]
            F = np.einsum("osd,dk->sok", th, wo.astype(np.float64)).reshape(NS * th.shape[0], -1)
            W.mat(f"b{i}.{s}.fold", F.astype(np.float32), fmts.get("fold", "f32"))
            fb = np.zeros(F.shape[0]) if bo is None else np.einsum("osd,d->so", th, bo.astype(np.float64)).reshape(-1)
            W.f32(f"b{i}.{s}.foldb", fb.astype(np.float32))

    # Engram
    eng_layers = [int(l) for l in hf["engram_layers"]]
    orders = sorted(cfg["n_gram"])
    assert hf["engram_conv_kernel_dim"] == 4, "engine supports the Engram conv with kernel 4 (dilation = max order)"
    for lid in eng_layers:
        e = f"model.engrams.{lid}."
        W.mat(f"eng{lid}.tab", R(e + "tables.weight"), "f16", want="parts")
        W.mat(f"eng{lid}.vk", R.cat([e + "W_V.weight"] + [f"{e}W_K.{s}.weight" for s in range(NS)]), fmts["dense"])
        W.f32(f"eng{lid}.vkb", R.cat([e + "W_V.bias"] + [f"{e}W_K.{s}.bias" for s in range(NS)]))
        for nm in ("norm_h", "norm_k", "norm_v"):
            W.f32(f"eng{lid}.{nm}", R(f"{e}{nm}.weight"))
        cw = torch.stack([R(f"{e}conv.{s}.weight")[:, 0, :] for s in range(NS)], 0)    # [NS, D, 4]
        assert cw.shape[-1] == 4
        W.f32(f"eng{lid}.cw", cw.permute(2, 0, 1).contiguous())                        # [4, NS, D]
        sizes = R(e + "table_sizes").reshape(-1)
        offsets = R(e + "table_offsets")
        assert torch.equal(offsets, torch.cat([sizes.new_zeros(1), sizes.cumsum(0)[:-1]])), "Engram table offsets"
        W.add(f"eng{lid}.mult", _np(R(e + "multipliers")).astype(np.int64))
        W.add(f"eng{lid}.mod", _np(sizes).astype(np.int64))
        W.add(f"eng{lid}.off", _np(offsets).astype(np.int64))
    # the Engram norms have eps=None as trained: torch then uses fp32's machine epsilon
    eng_eps = float(np.finfo(np.float32).eps)

    # embeddings / head
    emb = R("model.embed_tokens.weight")
    W.mat("emb", emb, "f16")
    tied = "lm_head.weight" not in R
    head = emb if tied else R("lm_head.weight")
    if fmts["head"] in ("q4x", "q4x64"):
        # 4-bit screening copy; the chosen token is re-scored exactly from an fp16 table: the tied embedding,
        # or (untied head) the head's own fp16 copy.
        group = 64 if fmts["head"] == "q4x64" else GROUP
        assert D % group == 0, f"emb_dim {D} must be a multiple of {group} for --head {fmts['head']}"
        W.mat("head", head, "q4", group=group)
        if not tied:
            W.mat("head16", head, "f16")
    else:
        W.mat("head", head, fmts["head"])
    del emb, head
    W.f32("final_norm", R("model.norm.weight"))
    has_emb_norm = "model.emb_norm.weight" in R
    if has_emb_norm:                     # RMSNorm on the looked-up embedding (input side only: the head reads the raw table)
        W.f32("emb_norm", R("model.emb_norm.weight"))
    lookup = R("model.engram_lookup")
    W.add("lookup", _np(lookup).astype(np.int32))

    def rows(name):
        return R._where[name].get_slice(name).get_shape()

    pad_id = hf["engram_pad_id"] if hf.get("engram_pad_id") is not None else int(lookup[hf["engram_pad_token"]])
    n_gdn_heads = rows(gdn + "A_log")[0] if gdn else 1
    W_KU = rows(mla + "W_KU.weight") if mla else None
    if mla:
        assert rows(mla + "W_KVD.weight")[0] == W_KU[1] + cfg["kr_dim"], "MLA: W_KVD = latent + shared key"
    config = dict(
        D=D, NS=NS, NH=NH,
        GK=rows(gdn + "q_proj.weight")[0] // n_gdn_heads if gdn else 64,
        GV=rows(gdn + "v_proj.weight")[0] // n_gdn_heads if gdn else 64,
        MHD=W_KU[0] // NH if mla else D // NH, LAT=W_KU[1] if mla else 0, KR=cfg["kr_dim"] if mla else 0,
        E=rows(moe + "w_gate_up")[0] if moe else 0, TOPK=cfg["num_experts_per_tok"] if moe else 0,
        DL=rows(moe + "expert_down.weight")[0] if moe else 0, HID=rows(moe + "w_down")[1] if moe else 0,
        SHH=rows(moe + "fc1_shared.weight")[0] if moe else 0,
        DFF=rows(dense + "fc1.weight")[0] if dense else 4 * D,
        V=int(rows("model.embed_tokens.weight")[0]), VT=int(cfg.get("tokenizer_vocab_size", hf["vocab_size"])),
        tied_head=bool(tied),
        DMEM=cfg.get("d_mem", D), DHE=rows(f"model.engrams.{eng_layers[0]}.tables.weight")[1] if eng_layers else 0,
        ENG_K=cfg.get("engram_num_heads", 8), ENG_ORDERS=orders,
        eng_layers=eng_layers, eng_pad_id=int(pad_id), eng_eps=eng_eps,
        blocks=blocks, sinkhorn_iters=20, eos_id=int(hf["eot_token_id"]),
        emb_norm=has_emb_norm,
        # document masking: the token after <|endoftext|> starts a new document
        doc_masking=bool(hf.get("doc_masking", False)),
        formats=fmts, head_rescore=fmts["head"] in ("q4x", "q4x64"),
        gdn_gate=GDN_GATE,
        head_group=64 if fmts["head"] == "q4x64" else GROUP,
    )
    nbytes = W.write(path, config)
    print(f"wrote {path}: {nbytes / 1e6:.1f} MB")
    return config


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(64 << 20), b""):
            h.update(block)
    return h.hexdigest()


def convert(source, out_path, revision=None, **formats):
    """Write the engine weight file `out_path` (and its provenance, `out_path` + ".json") from a release folder or a
    Hub repo id (at `revision`, default its main branch). formats: dense / experts / head / fold (DEFAULT_FORMATS).
    Returns the provenance."""
    import torch

    from . import __version__
    fmts = dict(DEFAULT_FORMATS, **{k: v for k, v in formats.items() if v})
    for k, v in fmts.items():
        if v not in CHOICES[k]:
            raise ValueError(f"{k}={v!r}: choose from {CHOICES[k]}")
    folder, repo_id, sha = resolve_source(source, revision)
    R = Release(folder)
    with torch.no_grad():
        config = export_release(R, fmts, out_path)
    provenance = {
        "source": repo_id or os.path.abspath(folder), "revision": sha,
        "inputs": {os.path.basename(p): _sha256(p) for p in R.files},
        "converter": f"nenya_mac.convert {__version__}", "formats": fmts,
        "file": os.path.basename(out_path), "bytes": os.path.getsize(out_path), "sha256": _sha256(out_path),
        "vocab": [config["VT"], config["V"]], "blocks": len(config["blocks"]),
    }
    with open(out_path + ".json", "w") as f:
        json.dump(provenance, f, indent=2)
        f.write("\n")
    return provenance


# --------------------------------------------------------------------------- the release in training names
# HF name prefix -> training name prefix (the inverse of the release's checkpoint converter)
PREFIXES = [
    ("model.embed_tokens.", "tok_emb."),
    ("model.emb_norm.", "emb_norm."),
    ("model.layers.", "trf_blocks."),
    ("model.engrams.", "engrams."),
    ("model.norm.", "final_norm."),
    ("lm_head.", "out_head."),
]


def hf_to_training_key(key):
    """Training name of a release tensor, or None for the Engram hashing buffers (returned separately)."""
    if key == "model.engram_lookup" or key.endswith((".multipliers", ".table_sizes")):
        return None
    for hf, tr in PREFIXES:
        if key.startswith(hf):
            return tr + key[len(hf):]
    raise KeyError(f"unexpected release tensor {key}")


def load_release_as_training(folder):
    """(state_dict in training names, fp32; the training config dict; the Engram hashing buffers by training name):
    the release read back as the training checkpoint, for checks against the training code."""
    R = Release(folder)
    cfg = dict(R.config["training_config"])            # written by the release converter: the checkpoint's config
    cfg["n_gram"] = set(cfg["n_gram"])
    sd, buffers = {}, {}
    for key in R._where:
        tr = hf_to_training_key(key)
        t = R(key)
        if tr is None:
            if key == "model.engram_lookup":
                buffers["engram_lookup"] = t
            else:
                layer = key.split(".")[2]
                buffers[("engram_mult_" if key.endswith("multipliers") else "engram_mod_") + layer] = t
            continue
        sd[tr] = t
    if "out_head.weight" not in sd:                      # tied: the release stores the embedding once
        sd["out_head.weight"] = sd["tok_emb.weight"]
    # the Engram modules' table_offsets are non-persistent in training: drop them (the training code rebuilds them)
    sd = {k: v for k, v in sd.items() if not k.endswith(".table_offsets")}
    return sd, cfg, buffers


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m nenya_mac.convert",
                                 description="release (folder or Hub repo id) -> Metal engine weight file")
    ap.add_argument("source", help="release folder (config.json + safetensors) or Hub repo id")
    ap.add_argument("out_file")
    ap.add_argument("--revision", help="Hub revision (branch, tag or commit) when the source is a repo id")
    for k, v in DEFAULT_FORMATS.items():
        ap.add_argument(f"--{k}", default=v, choices=CHOICES[k])
    a = ap.parse_args(argv)
    prov = convert(a.source, a.out_file, a.revision, **{k: getattr(a, k) for k in DEFAULT_FORMATS})
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    sys.exit(main())
