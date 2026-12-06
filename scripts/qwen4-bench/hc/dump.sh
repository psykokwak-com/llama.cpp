#!/usr/bin/env bash
set -uo pipefail
SCRATCH="$(cd "$(dirname "$0")" && pwd)"
BASE="/home/potto/src/local-ai/models/unsloth-qwen4-35b-a3b-gguf"
OUT="$SCRATCH/dump_${1:-a}.log"
GGML_CUDA_GRAPH_OPT=2 GGML_CUDA_GRAPH_OPT_DUMP=$SCRATCH/g \
"$HOME/src/llama.cpp/build/bin/llama-server" \
    --host 127.0.0.1 --port 8080 --alias q --log-colors off \
    --model "$BASE/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
    --shard "$BASE/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file" \
    --model-draft "$BASE/draft/dflash2-Qwen4-35B-A3B-Q8_0.gguf" \
    --spec-type draft-dflash2 --spec-draft-n-max 4 \
    --override-tensor per_layer_token_embd=CPU \
    --load-mode mmap --lazy-mode off --n-gpu-layers 99 --flash-attn on \
    --cache-type-k q4_0 --cache-type-v q4_0 --ctx-size 303104 --parallel 1 \
    --batch-size 4096 --ubatch-size 256 --cache-reuse 256 --cache-ram 0 \
    --kv-unified --jinja --reasoning-budget 262144 \
    > >(tee -a /tmp/llama-server.log > "$OUT") 2>&1 &
PID=$!
for _ in $(seq 1 240); do kill -0 $PID 2>/dev/null || { echo DIED; exit 1; }; curl -sf http://127.0.0.1:8080/health >/dev/null && break; sleep 1; done
curl -s -m 120 http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"q","messages":[{"role":"user","content":"List 10 primes."}],"max_tokens":64,"temperature":0.0}' >/dev/null
kill -TERM $PID; wait $PID
grep -c graph_dump "$OUT"
