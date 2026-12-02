#!/bin/bash
# Tokenizer-only check (no GPU, no model weights): word-pool sizes, BOS prefix, digit splitting,
# open-vocab tokenizer drift, row counts. Runs registry jobs of groups A/B/C for GPTQ (all 5 models)
# plus group A for AWQ and RTN of Qwen-7B (GATE prompt builder of those pipelines).
set -euo pipefail
ROOT=/path/to/root
WS=$ROOT/workspace
MOD=$WS/revision_experiments_v1/17_readout_sharing_grid
export HF_HOME="$ROOT/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$WS/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1:$WS/reviewer_controls_v1/formal_src:$WS/open_vocab_v1/mechanism_v1/src:$WS/src:${PYTHONPATH:-}"
REG="$MOD/protocol/RS17_CELL_REGISTRY_v1.tsv"
JOBS=$(awk -F'\t' 'NR>1 && (($8=="gptq" && $3!="D") || ($7=="qwen25_7b_instruct" && $3=="A" && ($8=="awq"||$8=="rtn"))) {print $2}' "$REG" | sort -un)
mkdir -p "$MOD/logs"; OUT="$MOD/logs/rows_check.log"; : > "$OUT"
for J in $JOBS; do
  PERT=$(awk -F'\t' -v j="$J" 'NR>1 && $2==j {print $8; exit}' "$REG")
  [ "$PERT" = gptq ] && PY=$ROOT/envs/.conda_gptq/bin/python \
                     || PY=$ROOT/envs/.conda_awq/bin/python
  echo "== job $J ($PERT)" | tee -a "$OUT"
  "$PY" "$MOD/src/rs17_worker.py" --job "$J" --stage rows >> "$OUT" 2>&1 || echo "JOB $J FAILED" | tee -a "$OUT"
done
grep -E '"event": "(rows_built|not_applicable|row_example)"|FAILED|Error|PASS' "$OUT" \
  | sed -E 's/"folds": \{[^}]*\}, //' | cut -c1-420
