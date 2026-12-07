#!/usr/bin/env bash
set -uo pipefail
TAG="${1:-v6}"
SCRATCH="$(cd "$(dirname "$0")" && pwd)"
BASE="/home/potto/src/local-ai/models/unsloth-qwen4-35b-a3b-gguf"
ENGRAM="$BASE/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
REP="$SCRATCH/prof_$TAG"
rm -f "${REP}.nsys-rep" "${REP}.sqlite"
sudo sh -c "echo 3 > /proc/sys/vm/drop_caches"
(
  for _ in $(seq 1 180); do curl -sf http://127.0.0.1:8080/health >/dev/null && break; sleep 1; done
  python3 -I -c 'import os, sys
for p in sys.argv[1:]:
    fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)' "${MODEL}" "${DRAFT}"
  sudo sh -c "echo 1 > /proc/sys/vm/compact_memory"
  python3 - "$ENGRAM" << "PY"
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
path = sys.argv[1]; sz = os.stat(path).st_size; chunk = 64*1024*1024
todo = [(off, min(chunk, sz - off)) for off in range(0, sz, chunk)]
t0 = time.time()
def read_slice(item):
    off, ln = item
    fd2 = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd2, off, ln, os.POSIX_FADV_RANDOM)
    pos, end = off, off + ln
    while pos < end:
        d = os.pread(fd2, min(64*1024, end - pos), pos)
        if not d: break
        pos += len(d)
    os.close(fd2)
with ThreadPoolExecutor(max_workers=8) as ex: list(ex.map(read_slice, todo))
print(f"[prof] warmed engram in {time.time()-t0:.2f}s", flush=True)
PY
  curl -s -m 60 http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model":"q","messages":[{"role":"user","content":"List 20 primes."}],"max_tokens":80,"temperature":0.0}' >/dev/null
  curl -s -m 90 http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model":"q","messages":[{"role":"user","content":"Write a complete Python implementation of a B+ tree with insert, delete, range query, and split/merge."}],"max_tokens":1000,"temperature":0.0}' >/dev/null
  curl -s -m 90 http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model":"q","messages":[{"role":"user","content":"Write a thorough step-by-step derivation of the prime number theorem."}],"max_tokens":600,"temperature":1.0,"top_p":0.95,"top_k":20,"seed":42}' >/dev/null
  SPID=$(ss -tlnp 2>/dev/null | grep ':8080 ' | grep -oP 'pid=\K[0-9]+' | head -n 1)
  [ -n "$SPID" ] && kill -TERM "$SPID"
) &
DRV=$!
/usr/local/cuda/bin/nsys profile --trace=cuda,osrt --cuda-graph-trace=node --output="$REP" --force-overwrite=true \
  "$HOME/src/llama.cpp/build/bin/llama-server" \
    --host 0.0.0.0 --port 8080 --metrics --alias q --log-colors off \
    --model "${MODEL:-$BASE/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}" \
    --shard "$ENGRAM" \
    --model-draft "${DRAFT:-$BASE/draft/dflash2-Qwen4-35B-A3B-Q8_0.gguf}" \
    --spec-type draft-dflash2 --spec-draft-n-max 4 \
    --override-tensor "${OT_EXTRA:+$OT_EXTRA,}per_layer_token_embd=CPU" \
    --load-mode mmap --lazy-mode off --n-gpu-layers 99 --flash-attn on \
    --cache-type-k q4_0 --cache-type-v q4_0 --ctx-size 303104 --parallel 1 \
    --batch-size 4096 --ubatch-size 256 --cache-reuse 256 --cache-ram 0 \
    --kv-unified --jinja --reasoning-budget 262144 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
    > >(tee -a /tmp/llama-server.log > "$SCRATCH/prof_$TAG.log") 2>&1 || true
wait $DRV || true
/usr/local/cuda/bin/nsys export --type=sqlite --output="${REP}.sqlite" --force-overwrite=true "${REP}.nsys-rep" >/dev/null 2>&1
ls -la "${REP}.sqlite"
grep "eval time\|mean len" "$SCRATCH/prof_$TAG.log" | grep -v prompt | cut -c1-160
