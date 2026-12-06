set -uo pipefail
export GGML_CUDA_GRAPH_OPT=2
S=${QB:-$HOME/qwen4-bench}
M=/home/potto/src/local-ai/models/unsloth-qwen4-35b-a3b-gguf
export MODEL=$M/Q4_K_S-hcq8/Qwen4-35B-A3B-Q4_K_S-hcq8-00001-of-00002.gguf
export DRAFT=$M/draft/dflash2-Qwen4-35B-A3B-Q8_0-mv48k.gguf
tag=$1; shift
env "$@" gpu-policy run --need 26000 --wait=900 -- bash $S/hc/prof2.sh $tag > $S/opt/prof_$tag.run 2>&1
for _ in $(seq 1 120); do [ -s $S/hc/prof_$tag.sqlite ] && break; sleep 5; done
echo PROF_DONE
