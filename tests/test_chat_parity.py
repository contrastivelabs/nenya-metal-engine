# A chat model on the Metal engine against transformers, on a Mac (added for Nenya 1, 2026-12-05). Two steps, each in
# a process of its own, so the 8-bit engine and the fp32 reference never share the memory of a 16 GB Mac:
#
#   python tests/test_chat_parity.py reference --out ref.npz [--repo contrastivelabs/Nenya-1]
#       transformers in fp32 on the CPU (nenya.load): greedy answers to the chat prompts below, and the log-softmax
#       at every position of each prompt's last token and of the answer (teacher forcing)
#   python tests/test_chat_parity.py engine --ref ref.npz [--weights file.oe]
#       the engine on the same token sequences: next-token distributions against the reference (KL, top-1
#       agreement), the engine's own greedy answers against the reference's, the batched prompt path against
#       token-by-token feeding
#
# The engine computes with 8-bit weights converted from the release's bf16 ones, so it lands near the fp32 reference,
# not on it. The prompts use the chat template the way nenya.chat() does: tool calls, a tool result, extraction,
# classification, a no-matching-tool case and a ~900-token document (the batched prompt path, two chunks).
import argparse
import json
import sys
import time

import numpy as np

REPO = "contrastivelabs/Nenya-1"
N_REAL = 100278                  # tokenizer ids; the rows above are padding
STOP = (100265, 100257)          # <|im_end|>, <|endoftext|>
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
CURRENCY = {"type": "function", "function": {
    "name": "convert_currency", "description": "Convert an amount from one currency to another.",
    "parameters": {"type": "object", "properties": {
        "amount": {"type": "number"}, "from_currency": {"type": "string", "description": "ISO code, e.g. USD"},
        "to_currency": {"type": "string", "description": "ISO code, e.g. EUR"}},
        "required": ["amount", "from_currency", "to_currency"]}}}
FLIGHT = {"type": "function", "function": {
    "name": "book_flight", "description": "Book a flight between two cities on a date.",
    "parameters": {"type": "object", "properties": {
        "origin": {"type": "string"}, "destination": {"type": "string"},
        "date": {"type": "string", "description": "YYYY-MM-DD"}}, "required": ["origin", "destination", "date"]}}}
NOTICE = ("Acme Foods is recalling 12,400 jars of its Crunchy Peanut Butter because they may contain small pieces "
          "of glass.")
FIELDS = ('Extract these fields from the document as JSON: "company" (string), "product" (string), "units" (number), '
          '"reason" (string). Use null for a field the document does not state.')
REPORT = " ".join([
    "On March 3, 2026, at about 14:20 local time, a Cessna 172S airplane, registration N738SP, was substantially",
    "damaged when it was involved in an accident near Ocala, Florida. The private pilot and one passenger were not",
    "injured. The airplane was operated as a Title 14 Code of Federal Regulations Part 91 personal flight.",
    "According to the pilot, he departed from Ocala International Airport for a local flight to practice landings.",
    "During the third landing, the airplane touched down long and bounced. The pilot applied full power to go around,",
    "but the airplane drifted left of the runway centerline, struck a taxiway sign, and came to rest in the grass.",
    "Examination of the airplane revealed damage to the left wing and the firewall. The pilot reported no mechanical",
    "malfunctions or failures with the airplane that would have precluded normal operation. The weather reported at",
    "the airport about the time of the accident included wind from 270 degrees at 12 knots gusting to 18 knots,",
    "visibility 10 statute miles, and clear skies. The pilot held a private pilot certificate with an airplane",
    "single-engine land rating and reported 182 hours of total flight experience, of which 41 hours were in the",
    "accident airplane make and model. ",
] * 6)
REPORT_FIELDS = ('Extract these fields from the accident report as JSON: "aircraft_make" (string), "aircraft_model" '
                 '(string), "registration" (string), "injuries" (string), "cfr_part" (number), "pilot_total_hours" '
                 '(number). Use null for a field the report does not state.')
CASES = {
    "tool_call": ([{"role": "user", "content": "What is the weather in Paris right now?"}], [WEATHER]),
    "tool_result": ([{"role": "user", "content": "What is the weather in Paris right now?"},
                     {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
                         "name": "get_weather", "arguments": {"city": "Paris"}}}]},
                     {"role": "tool", "content": '{"temperature_c": 18, "sky": "clear"}'}], [WEATHER]),
    "pick_a_tool": ([{"role": "user", "content": "How many euros is 250 US dollars?"}], [WEATHER, CURRENCY, FLIGHT]),
    "no_tool_fits": ([{"role": "user", "content": "Who wrote Pride and Prejudice?"}], [WEATHER, FLIGHT]),
    "extraction": ([{"role": "system", "content": FIELDS}, {"role": "user", "content": NOTICE}], None),
    "classification": ([{"role": "user", "content": (
        "Which team should handle this message?\n\nMessage:\nI was charged twice when my subscription renewed on "
        "April 15. Please refund one payment.\n\nOptions:\n- order_status\n- refund_request\n- cancel_subscription\n"
        "- login_problem\n- shipping_delay\n\nAnswer with the label only.")}], None),
    "fact": ([{"role": "user", "content": "What is the capital of Australia? Answer in one sentence."}], None),
    "long_document": ([{"role": "system", "content": REPORT_FIELDS}, {"role": "user", "content": REPORT}], None),
}


def prompt_ids(tok, messages, tools):
    return list(tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                        return_dict=True)["input_ids"])


def log_softmax(x):
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def reference(args):
    import torch
    import nenya
    model, tok = nenya.load(args.repo, device="cpu", dtype=torch.float32)
    out = {}
    meta = {}
    for name, (messages, tools) in CASES.items():
        ids = prompt_ids(tok, messages, tools)
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(torch.tensor([ids]), max_new_tokens=args.max_new, do_sample=False,
                                 eos_token_id=list(STOP), pad_token_id=STOP[1])
        answer = gen[0, len(ids):].tolist()
        seq = ids + answer
        with torch.no_grad():
            logits = model(torch.tensor([seq])).logits[0, len(ids) - 1:, :N_REAL].float().numpy()
        lp = np.stack([log_softmax(row) for row in logits]).astype(np.float32)
        out[f"{name}.prompt"] = np.array(ids, dtype=np.int32)
        out[f"{name}.answer"] = np.array(answer, dtype=np.int32)
        out[f"{name}.logprobs"] = lp                    # [len(answer) + 1, N_REAL]: the next token after each prefix
        meta[name] = tok.decode(answer)
        print(f"reference {name}: {len(ids)} prompt tokens, {len(answer)} answer tokens ({time.time() - t0:.0f} s): "
              f"{meta[name][:110]!r}", flush=True)
    out["meta"] = np.array(json.dumps(meta))
    np.savez(args.out, **out)
    print(f"wrote {args.out}")


def engine(args):
    import nenya_mac
    ref = np.load(args.ref)
    meta = json.loads(str(ref["meta"]))
    eng = nenya_mac.Engine(args.weights or nenya_mac.default_weights(args.repo))
    from transformers import AutoTokenizer
    import nenya  # noqa: F401  (registers the model type, so the tokenizer loads without remote code)
    tok = AutoTokenizer.from_pretrained(args.repo)
    failed = []
    kls, agree, total = [], 0, 0
    for name in CASES:
        ids = ref[f"{name}.prompt"].tolist()
        answer = ref[f"{name}.answer"].tolist()
        lp_ref = ref[f"{name}.logprobs"].astype(np.float64)
        eng.reset()
        eng.append(ids)                                 # the batched prompt path from 6 tokens
        rows = [eng.logits()[:N_REAL]]
        for t in answer[:-1] if answer and answer[-1] in STOP else answer:
            eng.append([t])
            rows.append(eng.logits()[:N_REAL])
        n = len(rows)
        case_kl, case_agree = [], 0
        for i in range(n):
            lp_e = log_softmax(rows[i])
            p = np.exp(lp_ref[i])
            case_kl.append(float((p * (lp_ref[i] - lp_e)).sum()))
            case_agree += int(np.argmax(lp_e) == np.argmax(lp_ref[i]))
        kls += case_kl
        agree += case_agree
        total += n
        eng.reset()
        mine = eng.generate(ids, len(answer) + 8, temperature=0.0, stop=list(STOP))
        same = mine == answer
        first = next((i for i, (a, b) in enumerate(zip(mine, answer)) if a != b), min(len(mine), len(answer)))
        verdict = "identical" if same else f"differs from token {first}"
        print(f"engine {name}: KL mean {np.mean(case_kl):.2e} max {max(case_kl):.2e}, top-1 {case_agree}/{n}; "
              f"greedy answer {verdict}", flush=True)
        if not same:
            print(f"   reference: {meta[name][:150]!r}\n   engine:    {tok.decode(mine)[:150]!r}", flush=True)
            if (case_agree / n) < 0.9:
                failed.append(name)
    # the batched prompt path against token-by-token feeding, on the longest prompt
    ids = ref["long_document.prompt"].tolist()
    eng.reset(); eng.append(ids); batched = eng.logits()[:N_REAL].astype(np.float64)
    eng.reset()
    for t in ids:
        eng.append([t])
    serial = eng.logits()[:N_REAL].astype(np.float64)
    rel = float(np.abs(batched - serial).max() / np.abs(serial).max())
    print(f"batched prompt vs token by token ({len(ids)} tokens): max relative difference {rel:.1e}, same argmax: "
          f"{np.argmax(batched) == np.argmax(serial)}", flush=True)
    if rel > 1e-3 or np.argmax(batched) != np.argmax(serial):
        failed.append("batched prompt")
    print(f"ALL: KL mean {np.mean(kls):.2e}, median {np.median(kls):.2e}, max {max(kls):.2e}; "
          f"top-1 agreement {agree}/{total} ({100 * agree / total:.1f}%)")
    print("CHAT_PARITY_OK" if not failed else f"CHAT_PARITY_FAILED: {failed}")
    sys.exit(1 if failed else 0)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--out", required=True)
    r.add_argument("--repo", default=REPO)
    r.add_argument("--max-new", type=int, default=96)
    e = sub.add_parser("engine")
    e.add_argument("--ref", required=True)
    e.add_argument("--repo", default=REPO)
    e.add_argument("--weights", default=None)
    args = ap.parse_args()
    if sys.platform != "darwin" and args.step == "engine":
        sys.exit("SKIP: the engine runs on Apple silicon only")
    reference(args) if args.step == "reference" else engine(args)


if __name__ == "__main__":
    main()
