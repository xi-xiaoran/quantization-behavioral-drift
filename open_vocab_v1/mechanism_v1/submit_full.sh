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
  printf '%s\n' "${raw%%;*}"
}

$PY "$M/src/ov_selftest.py"

# Re-run immutable preparation gates. CODE_SHA256_v1.json makes it impossible
# to silently run full with code different from the successful smoke.
$PY "$M/src/ov_prepare.py" >/dev/null
$PY -m py_compile "$M/src/"*.py
$PY - "$M/audits/ZERO_GAP_SMOKE.json" "$M/protocol/CODE_SHA256_v1.json" "$M/protocol/RUNTIME_SOURCE_PROVENANCE_v1.json" "$M/protocol/UPSTREAM_COLLECTION_INTEGRITY_v1.json" <<'PY'
import hashlib,json,sys
ap,cp,rp,up=sys.argv[1:]
x=json.load(open(ap))
assert x.get('status')=='PASS',f'smoke audit not PASS: {x}'
assert x.get('observed')==x.get('expected'),(x.get('expected'),x.get('observed'))
def sha(p): return hashlib.sha256(open(p,'rb').read()).hexdigest()
assert x.get('code_manifest_sha256')==sha(cp),(x.get('code_manifest_sha256'),sha(cp))
assert x.get('runtime_source_provenance_sha256')==sha(rp),(x.get('runtime_source_provenance_sha256'),sha(rp))
assert x.get('upstream_collection_integrity_sha256')==sha(up),(x.get('upstream_collection_integrity_sha256'),sha(up))
print('SMOKE_GATE_PASS=true')
PY

# One submitted DAG. Stages are serialized but each GPU stage uses two H200
# slots, which is faster/safer than a long 1+1 imbalanced branch while keeping
# the user's global concurrency cap <=2.
BJOB=$(submit_job --export=ALL,OV_MODE=full --array='0-29%2' "$M/slurm/basis.sbatch")
FJOB=$(submit_job --dependency=afterok:$BJOB --export=ALL,OV_MODE=full --array='0-4%2' "$M/slurm/fisher.sbatch")
CJOB=$(submit_job --dependency=afterok:$FJOB --export=ALL,OV_MODE=full --array='0-74%2' "$M/slurm/causal.sbatch")
AJOB=$(submit_job --dependency=afterok:$CJOB --export=ALL,OV_MODE=full --array='0-74%2' "$M/slurm/a_causal.sbatch")
SJOB=$(submit_job --dependency=afterok:$AJOB --export=ALL,OV_MODE=full "$M/slurm/summary.sbatch")
cat > "$M/shared/FULL_DAG_JOBIDS.txt" <<EOT
BASIS=$BJOB
FISHER=$FJOB
CAUSAL=$CJOB
A=$AJOB
SUMMARY=$SJOB
EOT
cat "$M/shared/FULL_DAG_JOBIDS.txt"
echo "UNIFIED_FULL_SUBMITTED=true"
echo "FINAL_FULL_JOBID=$SJOB"
