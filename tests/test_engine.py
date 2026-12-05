# Acceptance test for a plugged-in engine (run on an Apple-silicon Mac, once nenya_mac/lib holds the engine).
# The checks the engine is held to, in the order that catches mistakes cheapest-first:
#   1. contract   -- the API nenya/mac.py relies on (version, available, Engine methods)
#   2. val loss   -- the engine's mean NLL on the training val windows must land near the release's measured value:
#                    it compares against training, not against a reference that may share a mistake (this is what
#                    caught a swish/sigmoid mix-up in the GDN-2 gate during development)
#   3. parity     -- next-token logits against transformers (fp32) on mixed prompts: KL, top-1 agreement; a
#                    mismatch that starts at one position with unchanged perplexity is usually an MoE routing
#                    near-tie (expert scores within ~1e-5), not a bug
#   4. prefill    -- prompts of 6+ tokens run batched through every layer (chunks of 512): the next-token logits
#                    after a prompt fed at once must equal those after feeding it token by token (short prompts, and
#                    a 1,300-token prompt from the val file: three chunks, document boundaries inside)
#   5. generation -- greedy continuations side by side with transformers; sampling with top_k=1 must equal
#                    greedy (the top-k cut of contract version 2)
#
#   python tests/test_engine.py --release <HF release folder or repo id> [--weights file] [--val eval_tokens.bin]
#       [--val-target 2.4408]   (PyTorch fp32 on the same 16 windows, measured on the M4 2026-10-15)
import argparse
import math
import sys

import numpy as np

PROMPTS = [
    "It is a truth universally acknowledged, that a single man in possession of a good fortune,",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "The mitochondrion is the organelle that",
    "Question: What is the capital of Australia?\nAnswer:",
]


def check_contract(mod):
    assert mod.ENGINE_API_VERSION == 3, mod.ENGINE_API_VERSION
    assert mod.available(), "nenya_mac.available() is False: the library did not load"
    for name in ("reset", "append", "logits", "generate"):
        assert callable(getattr(mod.Engine, name, None)), f"Engine.{name} missing"
    print("contract: OK")


def val_loss(eng, path, windows=16, ctx=1024):
    # the training script's val rows: consecutive ctx+1 windows of the val file
    data = np.memmap(path, dtype=np.uint32, mode="r")
    nll = []
    for w in range(windows):
        ids = data[w * ctx: w * ctx + ctx + 1].astype(np.int64).tolist()
        eng.reset()
        for t in range(ctx):
            eng.append([ids[t]])
            lg = eng.logits().astype(np.float64)
            m = lg.max()
            nll.append(m + math.log(np.exp(lg - m).sum()) - lg[ids[t + 1]])
    return float(np.mean(nll)), float(np.std(nll) / math.sqrt(len(nll)))


def parity(eng, model, tok):
    import torch
    for text in PROMPTS:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            ref = model(torch.tensor([ids])).logits[0].float().numpy()
        eng.reset()
        got = []
        for t in ids:
            eng.append([t])
            got.append(eng.logits())
        got = np.stack(got)
        n_real = model.config.tokenizer_vocab_size       # the release masks the padding rows' logits
        ref, got = ref[:, :n_real], got[:, :n_real]
        lp_r = ref - np.logaddexp.reduce(ref, -1, keepdims=True)
        lp_g = got - np.logaddexp.reduce(got, -1, keepdims=True)
        kl = (np.exp(lp_r) * (lp_r - lp_g)).sum(-1)
        agree = (ref.argmax(-1) == got.argmax(-1)).mean()
        err = np.abs(ref - got).max(-1) / np.abs(ref).max(-1)
        first_bad = int(np.argmax(err > 1e-2)) if (err > 1e-2).any() else None
        print(f"parity {text[:40]!r:44s} KL mean {kl.mean():.2e}  top-1 {agree:.3f}  max rel err {err.max():.1e}"
              + (f"  (first >1e-2 at position {first_bad}: check the MoE router gap there)" if first_bad else ""))


def prefill(eng, tok, val=None, n_real=100278):
    """Logits after the prompt fed at once (batched prefill) vs fed token by token (decode steps)."""
    import time
    assert eng.prefill_ok, "the engine reports no batched prefill for this model"
    prompts = [tok(t, add_special_tokens=False)["input_ids"] for t in PROMPTS]
    if val:
        prompts.append(np.memmap(val, dtype=np.uint32, mode="r")[:1300].astype(np.int64).tolist())
    worst = 0.0
    for ids in prompts:
        eng.reset()
        t0 = time.time()
        eng.append(ids)                     # >= 6 tokens: batched
        a = eng.logits()[:n_real]
        dt = time.time() - t0
        eng.reset()
        for t in ids:
            eng.append([t])                 # one token: a decode step
        b = eng.logits()[:n_real]
        err = float(np.abs(a - b).max() / np.abs(b).max())
        worst = max(worst, err)
        print(f"prefill {len(ids):5d} tokens: batched vs token by token max rel err {err:.1e}, same argmax "
              f"{a.argmax() == b.argmax()}  ({len(ids) / dt:.0f} tok/s batched, logits included)")
        assert a.argmax() == b.argmax() and err < 1e-3, "batched prefill differs from token-by-token processing"
    print(f"prefill: OK (worst {worst:.1e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, help="HF release folder or repo id (the transformers reference)")
    ap.add_argument("--weights", help="engine weight file (default: nenya_mac.default_weights())")
    ap.add_argument("--val", help="a uint32 token file of held-out text, for the val-loss check")
    ap.add_argument("--val-target", type=float, default=None,
                    help="the release's val loss on the same windows")
    args = ap.parse_args()

    if sys.platform != "darwin":
        sys.exit("SKIP: the engine runs on Apple silicon only")
    import nenya_mac
    check_contract(nenya_mac)
    eng = nenya_mac.Engine(args.weights or nenya_mac.default_weights(), max_ctx=16384)

    if args.val:
        loss, se = val_loss(eng, args.val)
        verdict = "" if args.val_target is None else (
            "  OK" if abs(loss - args.val_target) < 0.01 else f"  FAIL (target {args.val_target:.4f})")
        print(f"val loss {loss:.4f} +- {se:.4f}{verdict}")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import nenya  # noqa: F401  (registers the model classes)
    tok = AutoTokenizer.from_pretrained(args.release)
    model = AutoModelForCausalLM.from_pretrained(args.release, dtype=torch.float32).eval()
    parity(eng, model, tok)
    prefill(eng, tok, args.val, model.config.tokenizer_vocab_size)

    for text in PROMPTS[:2]:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        eng.reset()
        mine = eng.generate(ids, max_new=40, temperature=0.0, stop=[tok.eos_token_id])
        ref = model.generate(torch.tensor([ids]), max_new_tokens=40, do_sample=False)[0, len(ids):].tolist()
        same = next((i for i, (a, b) in enumerate(zip(mine, ref)) if a != b), min(len(mine), len(ref)))
        print(f"greedy: identical for {same}/{min(len(mine), len(ref))} tokens\n  engine: {tok.decode(mine)!r}\n"
              f"  torch : {tok.decode(ref)!r}")
        eng.reset()
        top1 = eng.generate(ids, max_new=40, temperature=0.9, top_k=1, seed=1, stop=[tok.eos_token_id])
        print(f"top-k: sampling with top_k=1 {'equals' if top1 == mine else 'DIFFERS FROM'} the engine's greedy")
        for kw in (dict(temperature=0.9, top_k=20), dict(temperature=1.0, min_p=0.05),
                   dict(temperature=0.7, top_p=0.95)):       # the study's settings (contract version 3)
            eng.reset()
            out = eng.generate(ids, max_new=40, seed=1, stop=[tok.eos_token_id], **kw)
            print(f"sampled {kw}: {tok.decode(out)!r}")


if __name__ == "__main__":
    main()
