#!/usr/bin/env bash
set -uo pipefail

TAG="${1:-baseline}"
SCRATCH="${QB:-$HOME/qwen4-bench}/hc"
BASE="/home/potto/src/local-ai/models/unsloth-qwen4-35b-a3b-gguf"
MODEL="${MODEL:-$BASE/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
ENGRAM="$BASE/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
DRAFT="${DRAFT:-$BASE/draft/dflash2-Qwen4-35B-A3B-Q8_0.gguf}"
SERVER="$HOME/src/llama.cpp/build/bin/llama-server"
PORT=8080
LOG="$SCRATCH/hc_${TAG}.log"
rm -f "$LOG"

echo "=== PRE-RUN MEMORY [$TAG] ==="
free -m
# Drop stale page cache BEFORE launching llama-server so loading 23 GiB GPU weights
# does not collide with a 21 GiB engram still cached from a prior run.
sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'
echo "=== POST-PRE-DROP MEMORY [$TAG] ==="
free -m

SPEC_ARGS=(--model-draft "$DRAFT" --spec-type draft-dflash2 --spec-draft-n-max ${NMAX:-4})
[ -n "${NODRAFT:-}" ] && SPEC_ARGS=()
SRV_PID=""
cleanup() {
  if [ -n "$SRV_PID" ] && kill -0 "$SRV_PID" 2>/dev/null; then
    kill -TERM "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

LLAMA_SPEC_PROF=1 "$SERVER" ${EXTRA_ARGS:-} \
  --host 0.0.0.0 --port "$PORT" \
  --metrics \
  --alias qwen4-35b-a3b \
  --log-colors off \
  --model "$MODEL" \
  --shard "$ENGRAM" \
  ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
  --override-tensor "${OT_EXTRA:+$OT_EXTRA,}per_layer_token_embd=CPU" \
  --load-mode mmap --lazy-mode off \
  --n-gpu-layers 99 --flash-attn on \
  --cache-type-k q4_0 --cache-type-v q4_0 \
  --ctx-size 303104 --parallel 1 \
  --batch-size 4096 --ubatch-size 256 \
  --cache-reuse 256 --cache-ram 0 \
  --kv-unified --jinja \
  --reasoning-budget 262144 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  > >(tee -a /tmp/llama-server.log > "$LOG") 2>&1 &
SRV_PID=$!

ok=0
for _ in $(seq 1 180); do
  kill -0 "$SRV_PID" 2>/dev/null || { echo "[hc] SERVER DIED"; tail -n 25 "$LOG"; exit 1; }
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && { ok=1; break; }
  sleep 1
done
[ "$ok" -eq 1 ] || { echo "[hc] HEALTH TIMEOUT"; tail -n 25 "$LOG"; exit 1; }

# Evict only the loaded weight files and compact; dropping all caches would unmap the server's populated engram pages
python3 -I -c 'import os, sys
for p in sys.argv[1:]:
    fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)' "$MODEL" "$DRAFT"
sudo sh -c 'echo 1 > /proc/sys/vm/compact_memory'
echo "=== POST-DROP/COMPACT MEMORY [$TAG] ==="
free -m

# Warm any missing engram slices to 100.0% via 8-thread POSIX_FADV_RANDOM
python3 - "$ENGRAM" <<'PY'
import ctypes, os, sys, time
from concurrent.futures import ThreadPoolExecutor
path = sys.argv[1]
sz = os.stat(path).st_size
pg = os.sysconf("SC_PAGE_SIZE")
libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64]
libc.mmap.restype = ctypes.c_void_p
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
fd = os.open(path, os.O_RDONLY)
chunk = 64 * 1024 * 1024
todo = []
for off in range(0, sz, chunk):
    ln = min(chunk, sz - off)
    p = libc.mmap(None, ln, 1, 2, fd, off)
    npg = (ln + pg - 1) // pg
    buf = ctypes.create_string_buffer(npg)
    if libc.mincore(p, ln, buf) == 0 and sum(b & 1 for b in buf.raw) < npg:
        todo.append((off, ln))
    libc.munmap(p, ln)
os.close(fd)
t0 = time.time()
if todo:
    def read_slice(item):
        off, ln = item
        fd2 = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd2, off, ln, os.POSIX_FADV_RANDOM)
        pos, end = off, off + ln
        while pos < end:
            d = os.pread(fd2, min(64 * 1024, end - pos), pos)
            if not d: break
            pos += len(d)
        os.close(fd2)
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(read_slice, todo))
# Verify post-warm residency of engram
fd = os.open(path, os.O_RDONLY)
res, tot = 0, 0
for off in range(0, sz, chunk):
    ln = min(chunk, sz - off)
    p = libc.mmap(None, ln, 1, 2, fd, off)
    npg = (ln + pg - 1) // pg
    buf = ctypes.create_string_buffer(npg)
    if libc.mincore(p, ln, buf) == 0:
        res += sum(b & 1 for b in buf.raw)
    tot += npg
    libc.munmap(p, ln)
os.close(fd)
print(f"[hc:{sys.argv[1].split('/')[-1]}] warmed {len(todo)*64} MiB in {time.time()-t0:.2f}s | resident={res*pg/1024/1024:.1f}/{tot*pg/1024/1024:.1f} MiB ({100*res/tot:.2f}%)", flush=True)
PY
echo "=== POST-WARM MEMORY [$TAG] ==="
free -m

mf0=$(awk '{print $12}' "/proc/$SRV_PID/stat" 2>/dev/null || echo 0)

echo "[hc] vram_load=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
# 1. Warmup (populates CUDA graphs)
curl -s -m 90 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"List the first 50 prime numbers."}],"max_tokens":128,"temperature":0.0}' >/dev/null

if [ -n "${SETTLE:-}" ]; then sleep "$SETTLE"; i0=$(awk '{print $10}' "/proc/$SRV_PID/stat"); sleep 5; i1=$(awk '{print $10}' "/proc/$SRV_PID/stat"); echo "[hc] idle minflt/5s = $((i1 - i0))"; fi
for t in /proc/$SRV_PID/task/*; do echo "$(basename $t) $(awk '{print $10}' $t/stat) $(cat $t/comm)"; done > "$SCRATCH/thr0_$TAG.txt"
echo "[hc] vram_warm=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
mn0=$(awk '{print $10}' "/proc/$SRV_PID/stat")
if [ -n "${STRACE:-}" ]; then (sleep 1.5; timeout -s INT 2 sudo -n strace -f -c -e trace=memory,ioctl -p "$SRV_PID" -o "$SCRATCH/strace_$TAG.txt" 2>/dev/null) & fi
if [ -n "${FTRACE:-}" ]; then (sleep 1.5; bash "$SCRATCH/ftrace_pf.sh" "$SRV_PID" "$SCRATCH/pf_$TAG.txt") & fi
# 2. Deterministic greedy short-ctx (code, 1200 tok, thinking ON)
curl -s -m 180 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Implement a complete C++20 lock-free ring buffer with unit tests and explain memory ordering choices."}],"max_tokens":1200,"temperature":0.0}' \
  > "$SCRATCH/hc_${TAG}_short_g.json"

mn1=$(awk '{print $10}' "/proc/$SRV_PID/stat"); for t in /proc/$SRV_PID/task/*; do echo "$(basename $t) $(awk '{print $10}' $t/stat) $(cat $t/comm)"; done > "$SCRATCH/thr1_$TAG.txt"; echo "[hc] vram_short=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; echo "[hc] minflt short_code = $((mn1 - mn0))"
if [ -z "${QUICK:-}" ]; then
# 3. Deterministic greedy prose/math (1200 tok, thinking ON)
curl -s -m 180 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a thorough step-by-step derivation of the prime number theorem and Chebyshev bounds with numerical examples."}],"max_tokens":1200,"temperature":0.0}' \
  > "$SCRATCH/hc_${TAG}_math_g.json"

# 4. Real stochastic sampling (temp=1.0, top_p=0.95, top_k=20, seed=42, smoke-budget)
curl -s -m 240 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"List every prime number below 3000, then give their sum."}],"max_tokens":8192,"temperature":1.0,"top_p":0.95,"top_k":20,"seed":42,"thinking_budget_tokens":256,"chat_template_kwargs":{"reasoning_effort":"xhigh"}}' \
  > "$SCRATCH/hc_${TAG}_smoke_s.json"

# 5. Deterministic greedy 76.4k long-ctx (1200 tok, thinking ON)
python3 - "$SCRATCH/long_req.json" "$SCRATCH/long_req_greedy.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
d["temperature"] = 0.0
json.dump(d, open(sys.argv[2], "w"))
PY
curl -s -m 300 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  --data-binary "@$SCRATCH/long_req_greedy.json" \
  > "$SCRATCH/hc_${TAG}_long_g.json"

fi
mf1=$(awk '{print $12}' "/proc/$SRV_PID/stat" 2>/dev/null || echo 0)
gpu=$(nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used,memory.free --format=csv,noheader)
echo "=== POST-RUN MEMORY [$TAG] ==="
free -m

kill -TERM "$SRV_PID"
wait "$SRV_PID" || true
SRV_PID=""

python3 - "$LOG" "$TAG" "$((mf1 - mf0))" "$gpu" "$SCRATCH" <<'PY'
import hashlib, json, re, sys
log_path, tag, majflt, gpu, scratch = sys.argv[1:]
txt = open(log_path).read()
# Parse each task's eval time, draft acceptance, graphs reused, prompt eval time
tasks = {}
for line in txt.splitlines():
    m = re.search(r'task (\d+) \| (.+)$', line)
    if not m: continue
    tid, rest = int(m.group(1)), m.group(2)
    t = tasks.setdefault(tid, {})
    if "prompt eval time =" in rest:
        pm = re.search(r'=\s+([\d.]+) ms /\s+(\d+) tokens.*,\s+([\d.]+) tokens per second', rest)
        if pm: t["pp_ms"], t["pp_n"], t["pp_tps"] = float(pm.group(1)), int(pm.group(2)), float(pm.group(3))
    elif "eval time =" in rest and "prompt" not in rest:
        em = re.search(r'=\s+([\d.]+) ms /\s+(\d+) tokens.*\(\s+([\d.]+) ms per token,\s+([\d.]+) tokens per second', rest)
        if em: t["ev_ms"], t["ev_n"], t["ms_tok"], t["tps"] = float(em.group(1)), int(em.group(2)), float(em.group(3)), float(em.group(4))
    elif "draft acceptance =" in rest:
        dm = re.search(r'=\s+([\d.]+).*\(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s+([\d.]+)', rest)
        if dm: t["acc"], t["n_acc"], t["n_gen"], t["mlen"] = float(dm.group(1)), int(dm.group(2)), int(dm.group(3)), float(dm.group(4))
    elif "graph reallocs =" in rest:
        t["realloc"] = rest.split("=", 1)[1].strip()

names = ["warmup", "short_code_g", "short_math_g", "smoke_budget_s", "long_76k_g"]
files = [None, f"hc_{tag}_short_g.json", f"hc_{tag}_math_g.json", f"hc_{tag}_smoke_s.json", f"hc_{tag}_long_g.json"]
tids = [k for k in sorted(tasks) if "ev_ms" in tasks[k]]
print(f"\n=== HILLCLIMB [{tag}] | majflt={majflt} | GPU: {gpu} ===")
print(f"{'Case':<16} {'tok/s':>8} {'ms/tok':>7} {'ms/cyc':>7} {'mlen':>5} {'pp_tps':>8} {'hash12':>13} {'realloc'}")
for nm, fn, tid in zip(names, files, tids):
    t = tasks[tid]
    ms_cyc = t["ms_tok"] * t.get("mlen", 1.0)
    h = "-"
    if fn:
        try:
            msg = json.load(open(f"{scratch}/{fn}"))["choices"][0]["message"]
            body = (msg.get("reasoning_content") or "") + "|" + (msg.get("content") or "")
            h = hashlib.sha256(body.encode()).hexdigest()[:12]
        except Exception:
            h = "ERR"
    pp = f"{t.get('pp_tps', 0):.1f}" if t.get("pp_n", 0) > 1000 else "-"
    print(f"{nm:<16} {t['tps']:8.2f} {t['ms_tok']:7.2f} {ms_cyc:7.2f} {t.get('mlen', 1.0):5.2f} {pp:>8} {h:>13} {t.get('realloc','')}")
PY
echo "--- spec_prof (per 256 cycles) ---"
grep -o "spec_prof: .*" "$LOG" | sed -n '1,200p' | awk '{print NR": "$0}' | cut -c1-420
