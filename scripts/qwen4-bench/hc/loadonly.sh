#!/usr/bin/env bash
W=${QB:-$HOME/qwen4-bench}/hc
BASE="/home/potto/src/local-ai/models/unsloth-qwen4-35b-a3b-gguf"
"$HOME/src/llama.cpp/build/bin/llama-server" -lv 4 --host 127.0.0.1 --port 8080 --alias q --log-colors off \
  --model "$BASE/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" --shard "$BASE/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file" \
  --model-draft "$BASE/draft/dflash2-Qwen4-35B-A3B-Q8_0.gguf" --spec-type draft-dflash2 --spec-draft-n-max 4 \
  --override-tensor per_layer_token_embd=CPU --load-mode mmap --lazy-mode off --n-gpu-layers 99 --flash-attn on \
  --cache-type-k q4_0 --cache-type-v q4_0 --ctx-size 303104 --parallel 1 --batch-size 4096 --ubatch-size 256 \
  --cache-reuse 256 --cache-ram 0 --kv-unified --jinja > >(tee -a /tmp/llama-server.log > "$W/load_$1.log") 2>&1 &
P=$!
for _ in $(seq 1 180); do curl -sf http://127.0.0.1:8080/health >/dev/null && break; sleep 1; done
kill -TERM $P; wait $P
