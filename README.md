<p align="center"><a href="https://contrastivelabs.ai" target="_blank"><img src="https://huggingface.co/spaces/contrastivelabs/README/resolve/main/banner.svg" alt="Contrastive Labs: Small frontier models for everyday work" width="100%"/></a></p>

<div align="center" style="line-height: 1;">
  <a href="https://contrastivelabs.ai" target="_blank"><img alt="Website" src="https://img.shields.io/badge/%F0%9F%8C%90%20Website-Contrastive%20Labs-6b8f3a"/></a>
  <a href="https://contrastivelabs.ai/docs" target="_blank"><img alt="API" src="https://img.shields.io/badge/%E2%9A%A1%20API-Docs-2ea44f"/></a>
  <a href="https://contrastivelabs.ai/playground" target="_blank"><img alt="Playground" src="https://img.shields.io/badge/%F0%9F%8E%AE%20Playground-Try%20Nenya%201-8250df"/></a>
  <a href="https://contrastivelabs.ai/research/nenya-technical-report" target="_blank"><img alt="Technical report" src="https://img.shields.io/badge/%F0%9F%93%84%20Technical%20Report-Nenya-1783ff"/></a>
  <a href="https://huggingface.co/contrastivelabs/Nenya-1" target="_blank"><img alt="Hugging Face: Nenya 1" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Nenya%201-ffc107"/></a>
  <a href="https://github.com/contrastivelabs/nenya-metal-engine/blob/main/LICENSE" target="_blank"><img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-f5de53"/></a>
</div>

Nenya 1 is a 500m active parameter model built on top of our Nenya base. It excels at tool calling, extraction and classification at a fraction of the cost and latency.

**nenya-metal-engine** runs the Nenya models on the GPU of a Mac with Apple silicon: Nenya 1 (chat, tool calls) and
the Nenya base model. It's a Metal inference engine in Objective-C++ and Metal, with 8-bit weights in one 3.47 GB
file, published as the `nenya-mac` package. With it installed, `nenya.chat()` and `nenya.generate()` run on the Mac's
GPU, at about 150 tokens per second on an M2 Pro.

## Quickstart

```bash
pip install "nenya[mac]"          # nenya and this engine (nenya-mac); Python 3.12 or later
```

```python
import nenya

tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
reply = nenya.chat([{"role": "user", "content": "What is the weather in Paris right now?"}], tools=tools)
print(reply["tool_calls"])
# [{'type': 'function', 'function': {'name': 'get_weather', 'arguments': {'city': 'Paris'}}}]

print(nenya.chat([{"role": "user", "content": "Give me three names for a bakery."}])["content"])
print(nenya.generate("The mitochondrion is the organelle responsible for", max_new_tokens=40))   # the base model
```

- **The first call for a model downloads its weight file** (3.47 GB, pinned to a commit) and caches it:
  [Nenya 1](https://huggingface.co/contrastivelabs/Nenya-1-Metal-8bit),
  [base model](https://huggingface.co/contrastivelabs/Nenya-2.5B-A0.5B-Base-Metal-8bit).
- **Decoding:** `nenya.chat()` is greedy when tools are given and samples at temperature 0.9 with top-k 20 otherwise;
  `top_p`, `min_p` and `seed` work too. A call with transformers' own `generate()` arguments runs on transformers
  instead, with a warning; `backend="mac"` refuses to fall back.
- **Your own fine-tune:** `pip install "nenya-mac[convert]"`, then `python -m nenya_mac.convert <folder or repo id> my.oe`,
  and set `NENYA_MAC_WEIGHTS=my.oe`.
- **Without `nenya`**, the engine takes token ids:
  ```python
  import nenya_mac
  eng = nenya_mac.Engine(nenya_mac.default_weights("contrastivelabs/Nenya-1"))   # one session, up to 16,384 tokens
  eng.append(prompt_ids)                                    # the prompt, batched through every layer
  logits = eng.logits()                                     # next-token logits, numpy float32
  new_ids = eng.generate([], 64, temperature=0.0, stop=[100265, 100257])
  ```

## Speed and memory on a Mac

One sequence at a time, in the Metal engine.

|**Decoding speed (tokens/s)** | Apple M2 Pro | Apple M4 base | Apple M1 base |
|---|---|---|---|
| Empty context | **155.1** | **127.1** | **74.3** |
| 1K tokens | 153.1 | 123.9 | 72.5 |
| 4K tokens | 144.5 | 114.1 | 67.6 |
| 16K tokens | 123.4 | 92.5 | 55.5 |

| **Peak memory while decoding** | Apple M2 Pro | Apple M4 base | Apple M1 base |
|---|---|---|---|
| At 1K tokens | 3.75 GB | 4.10 GB | 4.07 GB |
| At 16K tokens | 3.94 GB | 4.30 GB | 4.26 GB |
| Without the weight file (1K / 16K) | 0.26 / 0.46 GB | 0.67 / 0.86 GB | 0.54 / 0.73 GB |

**Prompt processing and time to first token.** Prompts run through every layer at once, in chunks of 512 tokens:

| Prompt length (tokens) | 16 | 64 | 256 | 1,024 | 4,096 | 16,384 |
|---|---|---|---|---|---|---|
| Time to first token, M2 Pro | 0.04 s | 0.06 s | 0.14 s | 0.55 s | 2.6 s | 17.3 s |
| Time to first token, M4 | 0.04 s | 0.06 s | 0.15 s | 0.57 s | 2.7 s | 18.6 s |
| Prompt processing, M2 Pro (tokens/s) | 359 | 1,083 | 1,775 | 1,873 | 1,572 | 949 |
| Prompt processing, M4 (tokens/s) | 392 | 1,129 | 1,720 | 1,801 | 1,510 | 909 |

Memory is from `/usr/bin/time -l`: peak resident, which includes the memory-mapped weight file, and peak footprint,
the engine's own memory.

## Benchmarks

<p align="center"><img src="https://huggingface.co/contrastivelabs/Nenya-1/resolve/main/assets/benchmarks.png" alt="Nenya 1 against eight open models on tool calling (BFCL v4 single-turn), extraction and classification" width="100%"/></p>

<p align="center"><img src="https://huggingface.co/contrastivelabs/Nenya-1/resolve/main/assets/speed.png" alt="Latency per call, cost per 1,000 calls and energy per call, Nenya 1 against eight open models" width="100%"/></p>

For full benchmarks, visit [contrastivelabs.com](https://contrastivelabs.com).

## Accuracy with Nenya 1

On an Apple M2 Pro (macOS 27), against transformers running the released weights in fp32 on the CPU:

| Check | Result |
|---|---|
| Next token on eight chat prompts (tool calls, a tool result, extraction, classification, a 1,657-token document) | the same token at 159 of 159 positions; KL mean 3.9e-4 |
| Greedy answers to the same prompts | 8 of 8 identical |
| A 1,657-token prompt batched, against token by token | max relative difference 3.8e-7 |
| `nenya_mac.convert` on the published model, against the published weight file | byte-identical |

## How it works

- 8-bit weights in groups of 32, dequantised inside the matrix kernels. A 4-bit copy of the output head screens the
  vocabulary and the candidates are re-scored exactly in fp16.
- Prompts run through every layer at once, in chunks of 512, on the GPU's matrix units. Generation runs one token per
  step, with sampling and stop tokens on the GPU, so many steps run without a round trip to the CPU.
- Activations, the router and all recurrent state stay in fp32. The attention cache keeps only MLA's compressed
  latent, 352 values per token in each of the 9 MLA layers.
- The kernels compile when the engine loads, for the model's dimensions. Python drives the engine through ctypes
  (`nenya_mac/engine.py`).

## Build from source

On an Apple-silicon Mac with the Xcode command-line tools and Python 3.12:

```bash
pip install build wheel
./build_wheel.sh                          # compiles engine/ into nenya_mac/lib/ and builds dist/nenya_mac-*.whl
pip install dist/nenya_mac-*.whl "nenya[mac]"
python tests/test_install.py              # weights from the Hub, sampling, speed, batched prompts
```

`tests/test_chat_parity.py` compares a chat model on the engine with transformers in fp32, in two steps so the two
never share the memory of a 16 GB Mac. `tests/test_engine.py` is the engine's acceptance test (logits, batched
prompts, generation against transformers).

The wheels on PyPI carry the engine library built in October 2026. Built from this repository it gives bit-identical
outputs (logits at every position, greedy and seeded sampling; checked on an M2 Pro).

## Limitations

- Apple silicon only (M1 or later), macOS 11 or later, Python 3.12 or later.
- One sequence at a time: no batching across requests. To serve many users, use
  [nenya-vllm](https://github.com/contrastivelabs/nenya-vllm) on an NVIDIA GPU.
- 16,384 tokens of context.
- 8-bit weights: very close to the released bf16 model, not identical (see Accuracy with Nenya 1).

## License

Apache 2.0: see [`LICENSE`](https://github.com/contrastivelabs/nenya-metal-engine/blob/main/LICENSE) and [`NOTICE`](https://github.com/contrastivelabs/nenya-metal-engine/blob/main/NOTICE). The models' weights
are licensed in their repositories ([Nenya 1](https://huggingface.co/contrastivelabs/Nenya-1),
[base model](https://huggingface.co/contrastivelabs/Nenya-2.5B-A0.5B-Base)).

## Links

- [Nenya 1 on Hugging Face](https://huggingface.co/contrastivelabs/Nenya-1): the model card, with all the benchmarks.
- [API docs](https://contrastivelabs.ai/docs): call Nenya 1 through our hosted, OpenAI-compatible API.
- [Cookbooks](https://contrastivelabs.ai/cookbook): worked examples of extraction, classification and tool calling.
- [Playground](https://contrastivelabs.ai/playground): try Nenya 1 in your browser.
- [`nenya` on PyPI](https://pypi.org/project/nenya/): the pip package that runs Nenya on any device.
- [`nenya-vllm` on GitHub](https://github.com/contrastivelabs/nenya-vllm): the vLLM plugin for serving on NVIDIA GPUs.
- [Metal 8-bit weights](https://huggingface.co/contrastivelabs/Nenya-1-Metal-8bit): the weight file of the Metal engine for Apple silicon.
