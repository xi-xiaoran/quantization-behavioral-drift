#!/usr/bin/env bash
set -euo pipefail
ROOT=/path/to/root
OV=$ROOT/workspace/open_vocab_v1
M=$OV/mechanism_v1
PY=$ROOT/envs/.conda_gptq/bin/python
export HF_HOME=$ROOT/hf
export HF_DATASETS_CACHE=$ROOT/hf/datasets
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$M/src:${PYTHONPATH:-}"

# Fail fast on the optional tokenizer dependency path used by AWQ/RTN workers.
AWQPY=$ROOT/envs/.conda_awq/bin/python
OPT=$ROOT/workspace/awq_formal_workspace_v1/runtime/tokenizer_optional_deps_v1
MISTRAL_FP="$($PY - "$OV/registry/source_formal_registry_v1.json" <<'PY_RUNTIME_PATH'
import json,sys
x=json.load(open(sys.argv[1]));print(next(m['fp_snapshot'] for m in x['models'] if m['model_tag']=='mistral7b_instruct_v03'))
PY_RUNTIME_PATH
)"
PYTHONPATH="$OPT:${PYTHONPATH:-}" "$AWQPY" - "$MISTRAL_FP" <<'PY_RUNTIME_CHECK'
import sys
import sentencepiece
from transformers import AutoTokenizer
p=sys.argv[1]
tok=AutoTokenizer.from_pretrained(p,local_files_only=True,use_fast=True)
assert tok.is_fast
print('AWQ_RTN_TOKENIZER_RUNTIME_PREFLIGHT_PASS=true',type(tok).__name__,len(tok))
PY_RUNTIME_CHECK


submit_job() {
  local raw
  raw="$(sbatch --parsable "$@")"
  # Slurm may emit either JOBID or JOBID;CLUSTER in --parsable mode.
  printf '%s\n' "${raw%%;*}"
}

$PY "$M/src/ov_selftest.py"

# One authoritative CPU preparation pass: upstream SHA gates, grouped folds,
# token cache, frozen mechanism registry/contract, and exact code manifest.
$PY "$M/src/ov_prepare.py"
$PY -m py_compile "$M/src/"*.py

BASIS_IDX="$($PY - "$M/registry/OPEN_VOCAB_MECHANISM_REGISTRY_v1.json" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]));print(','.join(map(str,x['smoke']['basis_indices'])))
PY
)"
FISHER_IDX="$($PY - "$M/registry/OPEN_VOCAB_MECHANISM_REGISTRY_v1.json" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]));print(','.join(map(str,x['smoke']['model_indices'])))
PY
)"
CELLS="$($PY - "$M/registry/OPEN_VOCAB_MECHANISM_REGISTRY_v1.json" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]));print(','.join(map(str,x['smoke']['cell_indices'])))
PY
)"

# Full-chain smoke, no manual stage handoff. Max GPU concurrency is 2.
BJOB=$(submit_job --export=ALL,OV_MODE=smoke --array="${BASIS_IDX}%2" "$M/slurm/basis.sbatch")
FJOB=$(submit_job --dependency=afterok:$BJOB --export=ALL,OV_MODE=smoke --array="${FISHER_IDX}%2" "$M/slurm/fisher.sbatch")
CJOB=$(submit_job --dependency=afterok:$FJOB --export=ALL,OV_MODE=smoke --array="${CELLS}%2" "$M/slurm/causal.sbatch")
AJOB=$(submit_job --dependency=afterok:$CJOB --export=ALL,OV_MODE=smoke --array="${CELLS}%2" "$M/slurm/a_causal.sbatch")
SJOB=$(submit_job --dependency=afterok:$AJOB --export=ALL,OV_MODE=smoke "$M/slurm/summary.sbatch")
cat > "$M/shared/SMOKE_DAG_JOBIDS.txt" <<EOT
BASIS=$BJOB
FISHER=$FJOB
CAUSAL=$CJOB
A=$AJOB
SUMMARY=$SJOB
EOT
cat "$M/shared/SMOKE_DAG_JOBIDS.txt"
echo "UNIFIED_SMOKE_SUBMITTED=true"
echo "FINAL_SMOKE_JOBID=$SJOB"
