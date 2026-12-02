#!/bin/bash
# Read-only preflight + tokenizer-only row check (no GPU, no model weights).
set -euo pipefail
ROOT=/path/to/root
WS=$ROOT/workspace
MOD=$WS/revision_experiments_v1/18_decision_aware_bases
M17=$WS/revision_experiments_v1/17_readout_sharing_grid
export HF_HOME="$ROOT/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$WS/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1:$WS/reviewer_controls_v1/formal_src:$WS/open_vocab_v1/mechanism_v1/src:$WS/src:${PYTHONPATH:-}"
REG="$MOD/protocol/RS18_CELL_REGISTRY_v1.tsv"; mkdir -p "$MOD/logs"; OUT="$MOD/logs/rows_check.log"; : > "$OUT"
echo "registry cells: $(($(wc -l < "$REG")-1))  jobs: $(awk -F'\t' 'NR>1{print $2}' "$REG" | sort -un | wc -l)"
[ -f "$M17/src/rs17_worker.py" ] && echo "OK   Module 17 worker present: $(sha256sum "$M17/src/rs17_worker.py" | cut -c1-16)" || { echo "FAIL Module 17 worker missing"; exit 2; }
N=$(find "$M17/requant_checkpoints" -name condition_manifest.json | wc -l); echo "quantized checkpoints with manifest: $N (need 15)"
[ "$N" -ge 15 ] || { echo "FAIL quantized checkpoints missing"; exit 2; }
# group A and B jobs of the GPTQ unit of every model (labels and the independent pools), group C once
JOBS=$(awk -F'\t' 'NR>1 && $7=="gptq" && ($3!="C" || $6=="qwen25_7b_instruct") {print $2}' "$REG" | sort -un)
PY=$ROOT/envs/.conda_gptq/bin/python
for J in $JOBS; do
  echo "== job $J" >> "$OUT"
  "$PY" "$MOD/src/rs18_worker.py" --job "$J" --stage rows >> "$OUT" 2>&1 || echo "JOB $J FAILED" | tee -a "$OUT"
done
grep -E '"event": "rows_built"' "$OUT" | grep -E 'pool20b|pool200b' | sed -E 's/.*"cell": ([0-9]+).*"arm": "([a-z0-9]+)", "n": ([0-9]+).*"word_pool_size": ([0-9]+).*"pool_b_words_head": (\[[^]]*\]).*"overlap_with_original_pool": ([0-9.]+).*/cell \1 \2 rows \3 pool \4 overlap \6 words \5/'
echo "rows_built events: $(grep -c '"event": "rows_built"' "$OUT")   PASS lines: $(grep -c ROWS_STAGE_PASS "$OUT")   failures: $(grep -c -E 'FAILED|Traceback' "$OUT" || true)"
