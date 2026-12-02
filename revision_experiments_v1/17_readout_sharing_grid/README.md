Module 17 - readout-sharing grid (full factorial: 5 models x {GPTQ, AWQ, RTN, noise})
Preregistration: protocol/RS17_PREREGISTRATION_v1.json ; cells: protocol/RS17_CELL_REGISTRY_v1.tsv
Order: tools/preflight.py (read-only) -> slurm/rows_check.sh (tokenizer only) -> slurm/next.sh (requant -> smoke -> report) -> slurm/next.sh full
