# Looped Qwen3.8-Flash-Next on AMD (RDNA4, HIP)

Notes, configs and test scripts for running the recurrent-depth ("looped") adapter for Qwen3.8-Flash-Next on AMD GPUs
(gfx1201) with a quantized base. **No source patch was needed**: the publisher's Strata fork already has a HIP backend and
builds unmodified for gfx1201 with ROCm 7.2.

This repo holds only our glue. It does **not** contain model weights, the adapter, packs, or any Strata source.

## Upstream pieces (not in this repo)

| What | Where |
|---|---|
| Looped adapter (268 MB overlay, `ckpt_final.safetensors`) | `alesha-pro/Looped-Qwen3.8-Flash-Next` on Hugging Face |
| Engine (Strata fork with `--loop-adapter`, HIP + CUDA) | `github.com/alesha-pro/Strata`, branch `feat/looped-qwen4exp` |
| Base model used here | a Qwen3.8-Flash-Next GSQ-RCO GGUF (3.5-bit: Q8_0 dense, Q3_K/Q2_0/Q2_K experts) + n-gram/PLE shard |
| DFlash2 drafter | fetched by Strata's own `drafting_fetch.ensure_for` (about 1.2 GB) |

Check the upstream licenses before redistributing anything. This repo has no license yet.

## Recipe (what worked)

1. **Build** the fork for HIP (CPU-only compile, about 10 minutes):
   `cmake -S engine -B build-hip-loop -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_AMD_COMMUNITY_TUNING=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_GEOMETRY=flash_next -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm`
   (with `HIP_PLATFORM=amd ROCM_PATH=/opt/rocm`), then `cmake --build build-hip-loop --target strata -j6`. `strata --help` lists `--loop-adapter`, `--loop-passes`, `--loop-cd-omega`.
2. **Pack** your GGUF (about 1.4 GB; the experts stay in the GGUF): `python3 terminal/tools/iq_pack.py --gguf <shard1> --out <pack> --compat-bf16`.
3. **Adapter**: download `ckpt_final.safetensors` + `ckpt_final.json` (keep the `.json` beside it).
4. **Drafter**: in `terminal/`, `drafting_fetch.ensure_for(DATA_DIR, model_name=..., backend='hip', archs=['gfx1201'], vram_mib=...)`.
5. **Vision (optional, CPU, no VRAM)**: `cmake -G Ninja -S terminal/tools/vision -B build-vision -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_CUDA=OFF -DSTRATA_PORTABLE=ON && cmake --build build-vision --target strata-vision -j6`.
6. **Serve**: `python3 configs/make_configs.py` (reads paths from env vars, see its docstring), then from Strata's `terminal/`:
   `python3 -m serve.server --engine strata --config looped.json --port 8091`. Use `llama-swap/profiles.yaml` for llama-swap.

Flags the engine insists on for a native pack: `--spec N` with N >= 2, a numeric `--prefill` for one-shot runs, and `--expert-profile`.
Multi-GPU `--layer-split` only works in `--serve` mode, not one-shot.

## Results (our machine, short prompts, greedy)

Machine: GPU 0 = 34 GB card (PCIe probe about 42 GB/s), GPU 1 = 16 GB RX 9070 XT (PCIe probe about 3.6 GB/s), 123 GB RAM, ROCm 7.2.4.
Numbers are decode tok/s from the engine unless noted. Short prompts, small samples: treat as rough.

| Setup | Stock | Looped T=2 |
|---|---|---|
| GPU 1 only, no drafter (`--spec 2`) | 19.5 to 22.6 | 15.1 to 20.3 |
| Both GPUs, serve, no drafter (HTTP, end to end) | about 18.7 | about 15.7 |
| GPU 1 only, DFlash2 `--spec 4`, 200 tokens | 36.8 | 26.4 |
| **GPU 0 only, DFlash2 `--spec 4`**, 200 tokens | **86.9** | **63.2** |
| GPU 0 only, DFlash2, 500-token essay | 83.8 | 58.7 (59.6 with `--spec 7`) |
| GPU 0, looped, HTTP end to end at 262k context (includes prefill) | n/a | 33 to 38 |

Takeaways:
- The card with the fast host link and the biggest expert cache matters far more than the number of cards. Check the `PCIe probe` line in the log.
- DFlash2 speculative decoding roughly doubles decode speed on this setup. Acceptance was 82 to 89% on short prompts, about 64% on a long essay.
- Looped costs about 25 to 30% decode speed with DFlash2 (64 effective layers instead of 48).
- A second GPU with a slow link did not help.

Vision (CPU reader): a test image with a red circle, blue square and one line of text was described and read correctly by both modes.

## Does looping make it smarter? Not established

The eval harness is in `eval/` (HumanEval with real unit tests, GSM8K, MATH-500 level 4 to 5; non-thinking, greedy).
We only finished the stock side before stopping, and **never ran looped**, so there is no accuracy comparison here:

| Stock only | Score |
|---|---|
| HumanEval (164) | 155/164 = 94.5% |
| GSM8K (first 200) | 191/200 = 95.5% |
| MATH-500 hard (37 of 100 done) | 23/37 = 62% |

About half of stock's misses were answers cut off by the token cap after rambling in non-thinking mode, which is where a more concise model could differ.
The published gains for the adapter are on long thinking-mode benchmarks (LiveCodeBench, AIME), which this harness does not cover.
Usage: `python3 eval/evalrun.py stock looped` (needs llama-swap on :8686 with the two profiles, datasets in `eval/data/`); `eval/mksubset.py` builds a stock-failures-plus-controls subset.

## Gotchas

- llama-swap: a profile with `cmdStop` gets no default SIGTERM. The stop command must kill `${PID}`, or a model swap hangs silently.
- A model that is already loaded keeps its old config; unload it (`curl localhost:8686/unload`) after editing a serve config.
- The Strata server has no `--mmproj` flag, so tools that detect vision from a command line need an explicit list.
- `pgrep -f <string>` also matches your own shell if the string is in its command line.

## Layout

```
configs/make_configs.py    writes stock.json / looped.json from env vars
llama-swap/profiles.yaml   two profiles with the working cmdStop
scripts/oneshot.sh         one-shot generation and speed readout
scripts/bench_http.py      HTTP tok/s over a few prompts
scripts/tokenize_prompts.py  chat prompts to token ids for --tokens-file
scripts/vision_test.py     image request through llama-swap
eval/                      HumanEval / GSM8K / MATH-500 harness
```

## Credits

Adapter and fork: alesha-pro. Engine base: Strata (Niko1221). The idea that this works on a single RX 9070 XT came from a public report
and its bundle of notes; here it was reproduced independently on a different base quant.
