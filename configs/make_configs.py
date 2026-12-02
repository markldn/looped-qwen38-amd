#!/usr/bin/env python3
"""Write stock.json and looped.json for `python -m serve.server --engine strata --config X.json` (Strata terminal/).

All paths come from environment variables so nothing machine-specific lives in the repo:
  STRATA_BIN     built strata binary            (Strata/build-hip-loop/strata)
  STRATA_DIR     Strata checkout                (for terminal/ cwd and the expert profile)
  PACK           pack dir made by iq_pack.py
  GGUF_SHARD1    first GGUF shard   GGUF_SHARD2  second shard (n-gram/PLE table)
  DFLASH2_DIR    folder with the DFlash2 pack + draft_vocab.bin (drafting_fetch.ensure_for)
  ADAPTER        ckpt_final.safetensors of the looped adapter
  MMPROJ         mmproj BF16 GGUF   VISION_BIN  strata-vision (CPU build)
  GPU            GPU index (default 0)   PORT (default 8091)   OUT (default .)
"""
import json, os
e = os.environ
need = ["STRATA_BIN", "STRATA_DIR", "PACK", "GGUF_SHARD1", "GGUF_SHARD2", "DFLASH2_DIR", "ADAPTER", "MMPROJ", "VISION_BIN"]
miss = [k for k in need if k not in e]
if miss: raise SystemExit("missing env: " + ", ".join(miss))
base = ["--pack", e["PACK"], "--native", e["GGUF_SHARD1"], "--ple-gguf", e["GGUF_SHARD2"],
        "--expert-profile", e["STRATA_DIR"] + "/terminal/data/expert-profile.bin",
        "--expert-cache", "auto", "--prefill", "auto",
        "--spec", "4", "--draft", "dflash2", "--draft-model", e["DFLASH2_DIR"] + "/qwen3.8-flash-next-dflash2.q4_0.pack",
        "--mtp-draft-vocab", e["DFLASH2_DIR"] + "/draft_vocab.bin", "--draft-conf", "0.5",
        "--max-context", "262144", "--kv", "int8", "--kv-resident", "32768",
        "--gpu", e.get("GPU", "0"), "--vram-reserve-mib", "1024", "--vision"]
loop = ["--loop-adapter", e["ADAPTER"], "--loop-passes", "2"]
out = e.get("OUT", ".")
for name, extra in (("stock", []), ("looped", loop)):
    cfg = {"exe": e["STRATA_BIN"], "args": base + extra, "cwd": e["STRATA_DIR"] + "/terminal",
           "tokenizer": e["PACK"] + "/tokenizer", "model_name": "qwen3.8-flash-next-" + name,
           "log": f"{out}/{name}.log", "lib_dirs": ["/opt/rocm/lib"], "port": int(e.get("PORT", 8091)), "backend": "hip",
           "vision": {"exe": e["VISION_BIN"], "mmproj": e["MMPROJ"], "model": e["GGUF_SHARD1"], "gpu": False, "max_tokens": 300, "threads": 6}}
    json.dump(cfg, open(f"{out}/{name}.json", "w"), indent=1)
    print("wrote", f"{out}/{name}.json")
