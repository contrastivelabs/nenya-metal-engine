# A user's path on a Mac, end to end: in a fresh environment with the wheel and the `nenya` package installed
# (`pip install dist/nenya_mac-*.whl "nenya[mac]"`, no NENYA_MAC_WEIGHTS), nenya.generate() picks the engine,
# downloads the pinned weight file from the Hub (checked against its provenance), and generates with the default
# sampling, greedy, top-p and min-p, one engine for every call; generation's screened output head agrees with the
# full head (greedy and top-k draws); a 1,000-token prompt runs batched; since nenya-mac 1.0.2 the Hub's download
# counter file (config.json) was fetched from the same pinned commit.
#   python tests/test_install.py
import hashlib
import json
import os
import sys
import time
import warnings

FAILED = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def main():
    if sys.platform != "darwin":
        sys.exit("SKIP: the engine runs on Apple silicon only")
    os.environ.pop("NENYA_MAC_WEIGHTS", None)
    import nenya
    import nenya.mac as bridge
    import nenya_mac
    from nenya_mac import weights as W
    from huggingface_hub import hf_hub_download

    check("the engine is installed and available", bridge.available(), f"nenya_mac {nenya_mac.__version__}")
    t0 = time.time()
    path = nenya_mac.default_weights(nenya.api.DEFAULT_REPO)
    prov = json.load(open(hf_hub_download(W.WEIGHTS_REPO, W.WEIGHTS_FILE + ".json", revision=W.WEIGHTS_REVISION)))
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(64 << 20), b""):
            h.update(block)
    check("the weight file comes from the Hub at the pinned commit",
          W.WEIGHTS_REVISION is not None and f"snapshots/{W.WEIGHTS_REVISION}/" in path,
          f"{time.time() - t0:.0f} s; sha256 {h.hexdigest()[:16]} (provenance {prov['sha256'][:16]}), converted "
          f"from {prov['source']}@{str(prov['revision'])[:10]}")
    check("... byte for byte", h.hexdigest() == prov["sha256"])
    count_file = getattr(W, "COUNT_FILE", None)          # nenya-mac 1.0.2 and later
    try:
        hf_hub_download(W.WEIGHTS_REPO, count_file, revision=W.WEIGHTS_REVISION, local_files_only=True)
        counted = True
    except Exception:  # noqa: BLE001
        counted = False
    check("the download is counted: the Hub's query file was fetched from the pinned commit too", counted,
          f"{count_file} of {W.WEIGHTS_REPO}@{W.WEIGHTS_REVISION[:8]}")

    caught = warnings.catch_warnings(record=True)
    fallbacks = caught.__enter__()            # a fallback to transformers warns: none may happen below
    warnings.simplefilter("always")
    t0 = time.time()
    text = nenya.generate("The mitochondrion is the organelle responsible for", max_new_tokens=40, seed=1)
    check("nenya.generate() with the defaults (T 0.9, top-k 20) runs on the engine",
          bridge._engine.cache_info().currsize == 1 and len(text) > 20, f"{time.time() - t0:.1f} s: {text!r}")
    text = nenya.generate("Question: What is the capital of Australia?\nAnswer:", max_new_tokens=8, temperature=0)
    check("greedy (temperature=0)", "Canberra" in text, repr(text))
    a = nenya.generate("Once upon a time", max_new_tokens=30, temperature=0.7, top_p=0.95, seed=3)
    b = nenya.generate("Once upon a time", max_new_tokens=30, temperature=1.0, top_k=0, min_p=0.05, seed=3)
    again = nenya.generate("Once upon a time", max_new_tokens=30, temperature=0.7, top_p=0.95, seed=3)
    check("top-p and min-p on the engine; the same seed repeats a call", a == again and len(a) > 10 and len(b) > 10,
          f"{a!r} / {b!r}")
    check("one engine served every call, no fallback to transformers", bridge._engine.cache_info().currsize == 1
          and not [w for w in fallbacks if "Metal engine" in str(w.message)])

    # generation's screened output head against the full head (Engine.logits()): greedy must take the full head's top
    # token at every step, and top-k draws must stay within its top k. Both failed on an M2 before the engine's
    # 2026-10-28 fix (lanes dropped from a SIMD-group sum after a loop they left early), while the checks above passed.
    import numpy as np
    tok = bridge._tokenizer(nenya.api.DEFAULT_REPO)
    eng = bridge.engine(repo_id=nenya.api.DEFAULT_REPO)
    steps = wrong = 0
    for text in ("The capital of France is", "The mitochondrion is the organelle that", "Once upon a time, there was a",
                 "def fibonacci(n):\n    if n < 2:\n        return"):
        ids = tok(text, add_special_tokens=False)["input_ids"]
        eng.reset()
        new = eng.generate(ids, 24, temperature=0)
        if steps == 0:
            paris = tok.decode(new[:1])
        eng.reset()
        eng.append(ids)
        for t in new:
            steps += 1
            wrong += int(np.argmax(eng.logits())) != t
            eng.append([t])
    check("greedy takes the full output head's top token at every step", wrong == 0 and paris == " Paris",
          f"{steps - wrong}/{steps} steps; 'The capital of France is' -> {paris!r}")
    ids = tok("The capital of France is", add_special_tokens=False)["input_ids"]
    eng.reset()
    eng.append(ids)
    lg = eng.logits()
    allowed = set(np.flatnonzero(lg >= np.sort(lg)[-20]).tolist())       # the top 20 (ties kept, as transformers)
    draws = []
    for s in range(64):
        eng.reset()
        draws += eng.generate(ids, 1, temperature=0.9, top_k=20, seed=s)
    outside = sum(d not in allowed for d in draws)
    check("the default sampling (T 0.9, top-k 20) draws only from the full head's top 20", outside == 0,
          f"{len(draws)} draws, {len(set(draws))} distinct tokens, {outside} outside")

    para = ("The history of the city goes back many centuries. Its harbour, markets and churches grew as trade "
            "with distant ports brought new goods, new people and new ideas. ")
    n = len(tok(para, add_special_tokens=False)["input_ids"])
    long_prompt = para * (1000 // n + 1)
    n_long = len(tok(long_prompt, add_special_tokens=False)["input_ids"])
    t0 = time.time()
    eng.reset()
    out = eng.generate(tok("The history of", add_special_tokens=False)["input_ids"], 128, temperature=0.9, top_k=20,
                       seed=5)
    per_token = (time.time() - t0) / 128
    check("generation speed", len(out) == 128, f"{1 / per_token:.0f} tok/s for 128 tokens (prompt included)")
    t0 = time.time()
    nenya.generate(long_prompt, max_new_tokens=1, temperature=0)
    ttft = time.time() - t0
    # machine-independent: one token at a time would take about n_long decode steps (M4: ~8 s, M2: ~20 s)
    check("a 1,000-token prompt is processed batched (first token at least 3x sooner than token by token)",
          ttft < n_long * per_token / 3,
          f"{n_long} tokens: first token after {ttft:.2f} s; token by token would take ~{n_long * per_token:.1f} s")
    print(f"\n{'ALL PASS' if not FAILED else f'{len(FAILED)} FAILED: {FAILED}'}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
