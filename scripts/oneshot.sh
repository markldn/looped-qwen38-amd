#!/bin/bash
# One-shot generation (no server): oneshot.sh OUT.txt PROMPT_TOKENS.txt MAX_NEW [extra strata args, e.g. --loop-adapter X --loop-passes 2]
# Needs the same env vars as configs/make_configs.py.  Prints decode tok/s at the end of OUT.txt.
set -u
out=$1; pr=$2; mx=$3; shift 3
export LD_LIBRARY_PATH=/opt/rocm/lib:${LD_LIBRARY_PATH:-}
cd "$STRATA_DIR/build-hip-loop" || exit 1
timeout 1500 ./strata --pack "$PACK" --native "$GGUF_SHARD1" --ple-gguf "$GGUF_SHARD2" \
  --expert-profile "$STRATA_DIR/terminal/data/expert-profile.bin" --expert-cache auto --prefill 512 \
  --spec 4 --draft dflash2 --draft-model "$DFLASH2_DIR/qwen3.8-flash-next-dflash2.q4_0.pack" \
  --mtp-draft-vocab "$DFLASH2_DIR/draft_vocab.bin" --draft-conf 0.5 \
  --max-context 4096 --kv int8 --gpu "${GPU:-0}" --tokens-file "$pr" --max-new "$mx" "$@" > "$out" 2>&1
echo "rc=$?"; grep -E "speculation  |decode  |prefill  " "$out"
