set -uo pipefail
export GGML_CUDA_GRAPH_OPT=2
S=${QB:-$HOME/qwen4-bench}
M=/home/potto/src/local-ai/models/unsloth-qwen4-35b-a3b-gguf
export MODEL=$M/Q4_K_S-hcq8/Qwen4-35B-A3B-Q4_K_S-hcq8-00001-of-00002.gguf
export DRAFT=$M/draft/dflash2-Qwen4-35B-A3B-Q8_0-mv48k.gguf
for spec in "$@"; do
  tag=${spec%%=*}; envs=${spec#*=}
  env $envs gpu-policy run --need 26000 --wait=900 -- bash ${BENCH:-$S/hc/bench.sh} $tag > $S/opt/bench_$tag.out 2>&1 || echo "BENCH_FAILED $tag"
  echo "BENCH_DONE $tag"
done
echo ALL_DONE
