# Handoff: Qwen4-35B-A3B dflash2 spec-decode GPU idle elimination (llama.cpp)

- **Project / branch:** /home/potto/src/llama.cpp / `qwen4-5090-stack` (LOCAL ONLY, no upstream; remote `origin` = github.com/potto007/llama.cpp)
- **Written:** 2026-12-06 14:45 MST
- **Next session focus:** re-baseline on pure Linux (no WDDM), then keep cutting per-cycle GPU idle
- **Resume with:** `/handoff pickup` (copies: `~/qwen4-bench/HANDOFF.md`, `scripts/qwen4-bench/HANDOFF.md` in the repo)

## Goal
Make Qwen4-35B-A3B speculative decode with the dflash2 drafter as fast as possible on the RTX 5090 with the 21 GiB PLE/engram table kept on CPU. Original bar: >=20% over baseline `a76e578b7` (code <=7.92, math <=7.75, smoke <=8.12, long <=9.39 ms/cycle) and GPU >400 W. Met by a wide margin. Standing directive from Paul: "Work autonomously on optimization, largest predicted impacts first, regardless of perceived risk. Validation over deliberation. Small iterations. Keep front of mind this goal: the idle times of the GPU should be eliminated such that it's processing at maximum efficiency."

## Current state
HEAD `8c46f9d4b`, tree clean except untracked `tools/ui/` (not ours). 27 commits since `a76e578b7`, all on the local branch.

Last validated numbers (WSL2, bench2.sh, ms per spec cycle; hashes bit-identical to all previous runs):

| case | baseline target | now |
|---|---|---|
| code (short_code_g) | <=7.92 | 5.22-5.30 |
| math (short_math_g) | <=7.75 | 5.15 |
| smoke (smoke_budget_s) | <=8.12 | 5.48-5.51 |
| long (long_76k_g) | <=9.39 | 6.26-6.32 |
| GPU power | >400 W | 426-443 W |
| pp_tps (long prompt) | - | ~5950-6010 |

Expected hashes (code math smoke long): `035b66ebedc2 d156ed81802d 0f60b79bef57 6f77148b39b1`. Any change must keep them (greedy cases) or be explained.

Commits this session (newest first):
- `8c46f9d4b` perf(cuda): keep the gate deferred past syncs. `synchronize` returns before flushing while the gate is armed; `event_wait` no longer flushes; staging-chunk rollover defers the chunk event until the pending copies launch (`unrecorded`, `record_unrecorded`).
- `558596e2a` perf(qwen4): prefetch ple rows before the gather. The 80-row PLE gather dropped from 13-21 µs to ~3 µs per target commit.
- `642344bb6` perf(cuda): copy device buffers with a kernel. D2D cpy/concat use `ggml_cuda_memcpy_2d_d2d` instead of memcpy nodes, which cost ~58 µs/cycle in copy-engine transitions. Set `GGML_CUDA_CPY_MEMCPY=1` to revert.
- `df12ced8f` perf(cuda): gate and copy inputs inside the graph. Each captured graph starts with `ggml_cuda_prologue_gate` + `ggml_cuda_prologue_copy`, fed by a per-graph mapped ring of 8 entries. The ~61 µs graph-start latency now overlaps the gate wait. Large (>512 KB) pinned H2D copies are mapped-read by the kernel (`GGML_CUDA_H2D_MAPPED_LARGE`). Set `GGML_CUDA_GRAPH_PROLOGUE=0` to revert.
- `7ae5efc8f` capture small-batch graphs whole (<=16 tokens, `GGML_CUDA_GRAPH_WHOLE_MAX_TOKENS`)
- `3fb265889` queue the drafter decode early (gated, repositioned at commit, bit-exact)
- `e0f0442ac` queue target decode behind the gate; `765e09950` device gate
- older: see `git log --oneline a76e578b7..HEAD`

GPU idle per cycle (WSL2, nsys profile pe6 after the prologue and copy kernel): **~240 µs = 4.7%** (was 349, then 304). Breakdown:
- 72 µs: MEMCPY (draft D2H) -> target prologue_copy. Host turnaround: D2H completion wake + build verify batch + `process_commit` (PLE now ~5 µs) + gate open.
- 30 µs: inject end (`k_set_rows[g8]`) -> drafter prologue_copy. Drafter commit in repos mode runs full `set_inputs`, ~10-30 µs.
- 14 + 18-41 + 13 µs: copy-engine latency of the D2H output copies after graph end. There are ten 80-byte copies plus a 40 KB lattice copy per cycle.
- ~70 µs: sub-µs gaps between kernels inside graphs.
- ~13 µs/cycle: about 10% of target cycles still fell back to the out-of-graph gate. This was before `8c46f9d4b`, which should remove most of it. Not re-profiled since.

## Next steps
1. **Linux cutover re-baseline.** Rebuild:
   `cmake -B build -DGGML_CUDA=ON ... && cmake --build build -j 4 --target llama-server`
   Reuse the existing build dir's CMakeCache flags if the tree moved intact.
   Then run the bench (see How to verify), and check the hashes and the ms/cycle against the table above.
2. **Re-tune the WDDM-motivated knobs on Linux, one A/B each.** Several wins existed only because WDDM adds latency, so re-check every one of these:
   - `GGML_CUDA_GRAPH_FLUSH_ENDS` and the per-launch `cudaStreamQuery` flush in the replay loop: likely pointless on Linux.
   - `GGML_CUDA_GRAPH_CHUNK_SIZE` (default 2048) and `GGML_CUDA_GRAPH_WHOLE_MAX_TOKENS` (16).
   - `GGML_CUDA_GRAPH_PROLOGUE=0`, `GGML_CUDA_CPY_MEMCPY=1`, `GGML_CUDA_H2D_MAPPED_LARGE=0`.
   - `GGML_CUDA_DISABLE_H2D_KERNEL=1`: the mapped-read H2D was chosen because copy-engine -> kernel was ~50 µs on WDDM.
   - `GGML_CUDA_NO_PINNED`.
3. **Re-profile** with `opt/prof2.sh` and `hc/idle4.py` (see How to verify) to get the Linux idle breakdown. Attack the largest bucket.
4. **Kernel-based D2H of small outputs.** Write the 10 small outputs and the lattice into mapped host memory from a kernel at the end of the graph. This removes ~40 µs/cycle of copy-engine latency on WSL2; re-measure on Linux first.
5. **Host turnaround.** Shrink the target commit path: draft D2H -> verify batch -> commit -> open, 72 µs on WSL2. Also the drafter repos `set_inputs`: patch only the inputs that depend on position instead of all of them. Measure with `LLAMA_GATE_STATS=1`, which prints the target and drafter commits combined. The split-by-repos instrumentation was removed; re-add it if needed.
6. The sub-µs in-graph gaps (~70 µs): kernel fusion or PDL (`GGML_CUDA_PDL` exists), last.

## Key files & locations
- `ggml/src/ggml-cuda/ggml-cuda.cu`:
  - H2D staging struct `ggml_cuda_h2d_staging`: arm, materialize, fill, flush, record_unrecorded, copy, copy_mapped, check, open.
  - Gate and prologue kernels, `ggml_cuda_graph_prologue_alloc` and `_next`.
  - `ggml_backend_cuda_graph_compute`, `ggml_cuda_graph_evaluate_and_capture`.
- `ggml/src/ggml-cuda/graph.cuh`: per-graph prologue ring and scratch fields.
- `ggml/src/ggml-cuda/cpy.cu` and `concat.cu`: `ggml_cuda_memcpy_2d_d2d`.
- `src/llama-context.cpp`: `process_gated`, `process_commit` (gate API, repos mode), `g_gate_stats`.
- `src/llama-kv-cache*.cpp`: `reapply_ubatch` and `release_ubatch` for drafter repositioning.
- `common/speculative.cpp`: dflash2 `draft_early`, commit logic in `draft()`, `common_spec_prof_mark` timers.
- `tools/server/server-context.cpp`: `decode()` (target commit, then the early drafter launch).
- `src/models/qwen4exp.cpp`: `llm_graph_input_qwen4exp_ple::set_input` (host PLE n-gram hash plus the direct gather from the 21 GiB CPU table).
- Bench tooling (persisted from /tmp):
  - `~/qwen4-bench/{hc,opt}`, also committed at `scripts/qwen4-bench/`. Paths use `${QB:-$HOME/qwen4-bench}`.
  - `hc/long_req.json` is the 76.4k-token long prompt; the long case needs it.
- Session archive (bench outputs `opt/bench_*.out`, server logs `hc/hc_*.log`, profile `hc/prof_pe6.sqlite`): `~/qwen4-bench/archive/`.
- Models: `/home/potto/src/local-ai/models/unsloth-qwen4-35b-a3b-gguf/`:
  - target `Q4_K_S-hcq8/Qwen4-35B-A3B-Q4_K_S-hcq8-00001-of-00002.gguf`
  - drafter `draft/dflash2-Qwen4-35B-A3B-Q8_0-mv48k.gguf`
  - engram `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file`
- Related research from a separate thread: `/home/potto/src/local-ai/docs/research/wsl2-cuda-sync.md` and `docs/research/wsl2-cuda-sync/` (untracked in local-ai). Also `docs/windows-gpu-modes.md`. It covers WSL2/WDDM sync issues and HAGS (0-2%, needs a reboot).

## Decisions & rationale
- The engram/PLE table (21 GiB) stays on CPU. Do not change model quantization (e.g. the LM head) without Paul's consent.
- The bench env is `LLAMA_SPEC_EARLY=1 OT_EXTRA='^token_embd\.weight$=CUDA0' GGML_CUDA_GRAPH_OPT=2`. `LLAMA_SPEC_EARLY` (gated early target launch) defaults to **off**: anything serving this must set it. `LLAMA_SPEC_EARLY_DRAFT` defaults to on.
- Gate correctness model:
  - Staged H2D inputs are re-copied from their recorded sources at `open()`.
  - Mapped-large copies read the source at execution time.
  - Only replays of captured graphs wait behind the gate; captures and direct runs decline it (`check`).
  - Copies only ever gain dependencies (event waits), never lose ordering.
- Drafter repositioning keeps the same KV head and layout as the ungated path. That is what makes it bit-exact (FA numerics depend on the layout).
- Reverted or rejected, so don't retry blindly: adaptive replay-count chunking (neutral), NMAX 3 or 5 (4 is best), chunked graphs for small batches (whole is better, `7ae5efc8f`).
- Noise floor is ±1-1.5% between identical runs. Always run A/B pairs plus a repeat (`x`, `xc`, `xr`, `xcr`) before claiming a win.

## Blockers & open questions
- Branch `qwen4-5090-stack` is **not pushed**. If the Linux install doesn't share this disk, push it first: `git push -u origin qwen4-5090-stack` (Paul's call) or copy the repo.
- The bench scripts assume:
  - passwordless `sudo` for `drop_caches`;
  - `gpu-policy` on PATH;
  - `nsys` at `/usr/local/cuda/bin/nsys`;
  - port 8080 free (prod :8080 must stay stopped while benching);
  - server logs teed to `/tmp/llama-server.log`.

  On a fresh Linux install, drop or replace `gpu-policy run --need 26000 --wait=900 --` in `opt/sweep.sh` and `opt/prof2.sh` if it isn't installed.
- `8c46f9d4b` was validated neutral and bit-exact, but not re-profiled. Confirm the 10% gate fallback is gone (look for `mapped_copy_batch` in `idle4.py` output).

## How to verify
```bash
export QB=$HOME/qwen4-bench            # or the repo copy: $HOME/src/llama.cpp/scripts/qwen4-bench
E='LLAMA_SPEC_EARLY=1 OT_EXTRA=^token_embd\.weight$=CUDA0'
# A/B bench: tag=ENV... pairs, ~5-6 min each; results in $QB/opt/bench_<tag>.out, server log $QB/hc/hc_<tag>.log
BENCH=$QB/hc/bench2.sh bash $QB/opt/sweep.sh "a=$E" "b=GGML_CUDA_GRAPH_PROLOGUE=0 $E" "ar=$E" "br=GGML_CUDA_GRAPH_PROLOGUE=0 $E"
bash $QB/opt/tok.sh a b ar br          # ms/tok, ms/cyc, mean len per case
bash $QB/opt/show.sh a b ar br         # ms/cyc, GPU W, spec_prof phases, 4 hashes (must match above)
# nsys profile + idle breakdown (find steady windows first: per-100ms prologue_gate counts, see archive notes)
bash $QB/opt/prof2.sh pe7 $E            # writes $QB/hc/prof_pe7.sqlite
python3 $QB/hc/idle4.py $QB/hc/prof_pe7.sqlite <t0_s> <t1_s>   # idle us/cycle + top gaps
python3 $QB/hc/tl.py <db> <t0> <t1> <kernel-substr> <nth> <min_gap_us> <before> <after>  # timeline around a gap
```
Expected on WSL2: the numbers in the table above, `drops 5` (5 "gated decode dropped" warnings per run is normal), 0 errors.

## References
- Commits `a76e578b7..8c46f9d4b` on `qwen4-5090-stack`.
- Full session transcript: `~/.claude/projects/-home-potto-src-local-ai/c130b408-83be-4941-8e40-7c116cec3c89.jsonl` (WSL disk).
- Machine rules: `~/.agents/AGENTS.md` (GPU policy, build caps `-j 4`, no `pkill -f`, transient units for long jobs).

## Suggested skills
- `gpu-policy`: check or queue GPU work before benches, if installed on the new system.
- `diagnosing-bugs`: if Linux numbers or hashes regress unexpectedly.
