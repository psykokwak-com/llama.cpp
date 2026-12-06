#!/usr/bin/env bash
cd ${QB:-$HOME/qwen4-bench}/hc
for cfg in "4 0.5" "8 0.5" "8 0.75" "6 0.6"; do
  set -- $cfg
  tag=c5_n${1}_p${2}
  NMAX=$1 EXTRA_ARGS="--spec-draft-p-min $2" gpu-policy run --need 26000 --wait=600 -- bash ${QB:-$HOME/qwen4-bench}/hc/bench.sh $tag > ${QB:-$HOME/qwen4-bench}/hc/run_$tag.out 2>&1 || echo "FAILED $tag" >> ${QB:-$HOME/qwen4-bench}/hc/sweep1.status
  echo "DONE $tag" >> ${QB:-$HOME/qwen4-bench}/hc/sweep1.status
done
echo ALLDONE >> ${QB:-$HOME/qwen4-bench}/hc/sweep1.status
