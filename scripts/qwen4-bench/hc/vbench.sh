#!/usr/bin/env bash
set -uo pipefail
ulimit -n 1048576
TAG="${1:-v}"
SCRATCH="${QB:-$HOME/qwen4-bench}/hc"
LA=/home/potto/src/local-ai
PORT=8095
LOG="$SCRATCH/vb_${TAG}.log"; rm -f "$LOG"
export VLLM_BIN=$LA/.venv-vllm-qwen4/bin/vllm MAX_JOBS=4 FLASHINFER_NVCC_THREADS=1 HF_HUB_OFFLINE=1
sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'; free -m | head -2
SPEC=()
if [ -n "${DRAFT:-}" ]; then
  SPEC=(--speculative-config "{\"method\":\"${DRAFT}\",\"num_speculative_tokens\":${NMAX:-4}}")
fi
$LA/scripts/vllm-launch.sh serve ${MODEL:-${QB:-$HOME/qwen4-bench}/hc/qwen4-nvfp4} --served-model-name q --trust-remote-code \
  --host 127.0.0.1 --port $PORT --max-model-len ${MAXLEN:-98304} --max-num-seqs ${SEQS:-4} \
  --gpu-memory-utilization ${UTIL:-0.80} --engram-config "${ENGRAM:-{\"cpu_offload\":true}}" \
  --reasoning-parser qwen4 "${SPEC[@]}" ${EXTRA_ARGS:-} > "$LOG" 2>&1 &
SRV=$!
cleanup() { kill -TERM $SRV 2>/dev/null; wait $SRV 2>/dev/null; }
trap cleanup EXIT
ok=0
for _ in $(seq 1 1200); do
  kill -0 $SRV 2>/dev/null || { echo "[vb] SERVER DIED"; tail -n 40 "$LOG"; exit 1; }
  curl -sf http://127.0.0.1:$PORT/health >/dev/null && { ok=1; break; }
  sleep 1
done
[ $ok -eq 1 ] || { echo "[vb] HEALTH TIMEOUT"; tail -n 40 "$LOG"; exit 1; }
echo "[vb] vram_ready=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; free -m | head -2
grep -E "Model loading took|KV cache|Available KV|Maximum concurrency|UVA|PLE|engram|Graph capturing finished|CUDA graph" "$LOG" | cut -c1-220 | head -20
( while kill -0 $SRV 2>/dev/null; do nvidia-smi --query-gpu=power.draw,utilization.gpu --format=csv,noheader,nounits; sleep 0.2; done ) > "$SCRATCH/vb_${TAG}_pwr.txt" 2>/dev/null &
PW=$!
$LA/.venv-vllm-qwen4/bin/python "$SCRATCH/vclient.py" $PORT "$TAG" "$SCRATCH"
kill $PW 2>/dev/null
echo "[vb] vram_end=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
awk -F', ' '$2>50 {n++; p+=$1} END {if (n) printf "[vb] power while util>50%%: mean %.0f W over %d samples\n", p/n, n}' "$SCRATCH/vb_${TAG}_pwr.txt"
