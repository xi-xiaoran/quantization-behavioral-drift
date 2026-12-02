Module 18 - decision-aware shared bases, decision-axis geometry, independent label pools.
Protocol: protocol/RS18_PREREGISTRATION_v1.json ; cells: protocol/RS18_CELL_REGISTRY_v1.tsv
Requires Module 17 in place (worker code and quantized checkpoints are reused, nothing there is modified).
Order: slurm/rows_check.sh (read-only) -> slurm/next.sh (smoke, then report) -> slurm/next.sh full
