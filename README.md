# Readout Reuse Determines How Many Directions Recover Quantization-Induced Decision Changes

Code, registered protocol files and per-row intervention outcomes for the paper.

The repository has two parts that can be used independently.

1. `results/` and `analysis/` hold the outcome of every intervention on every changed decision, and the scripts that turn them into the tables and figures of the paper. This part runs on a laptop in about two minutes.
2. The remaining directories hold the code that produced those outcomes on GPUs: quantization, collection of paired states, basis fitting and interventions.

## Regenerating the tables and figures

```
pip install -r analysis/requirements.txt
bash analysis/run_all.sh
```

Output goes to `analysis/out/{tables,figures,stats}`. The last step compares the new tables and statistics with the copies in `analysis/expected/` and prints the number of differences, which should be 0. The schematic in Figure 1 is drawn by hand and is not generated.

| Script | Paper content |
|---|---|
| `build_tables.py` | Label, digit and open-vocabulary conditions: main coverage table, required directions, controls, local readout and reduced-rank correction, depth, reproduction checks, raw versus standard prompt encoding, all cells. Tests H1 to H6 are written to `stats/R.json` (`H_fwd`, `H_rev`, `h6`). |
| `build_more.py` | Results by task, correction ranks, token-frequency strata. |
| `build_extra.py` | Broader evaluation over 25 conditions, TruthfulQA by number of options, calibration sets, candidate restriction, decision-axis alignment, random rank-32 prefix. |
| `stats18.py` | Decision-aware bases: summary statistics (`stats/Z.json`) and tests H7 to H12 (`stats/H18.json`). |
| `build18.py` | Decision-aware bases: tables, independent label pools, agreement between the two runs, figures. |
| `figs.py`, `figs_extra.py` | Remaining figures. |

## Data in `results/`

| Path | Content |
|---|---|
| `label_study/cells/*.npz` | 202 cells. One file per model, perturbation, condition and site. |
| `decision_aware_bases/cells/*.npz` | 212 cells with the gradient basis, the difference basis and the PCA reference. |
| `*/cell_summaries.json` | Run metadata of every registered cell, including the cells that are not applicable and the reproduction checks. |
| `broader_evaluation/rows_*.parquet` | One row per decision for the 25 quantized conditions, with the outcome at every rank. |
| `candidate_restriction/`, `decision_axis_alignment/`, `random_prefix_rank32/` | Summary tables of these three analyses. |

Each `.npz` file is read with `analysis/data.py` and contains no pickled objects. The main fields are listed below. Rows are decisions and columns are intervention methods.

| Field | Meaning |
|---|---|
| `fp_pred`, `q_pred` | Decision of the full-precision and of the perturbed model for every row. |
| `fp_margin`, `q_margin` | Logit margin of each decision. |
| `tasks`, `folds`, `row_ids` | Task, cross-fitting fold and identifier of every row. |
| `flips` | Indices of the rows whose decision changed. |
| `methods` | Names of the interventions, for example `rank16`, `endpoint`, `readout_local`, `lincorr_r64`, `g_r16`, `d_r16`. |
| `fwd` | For each changed row and method, whether patching the perturbed model restored the full-precision decision. |
| `rev` | Whether the opposite patch on the full-precision model produced the perturbed decision. |
| `elig` | Whether the method is defined for the row, for example whether the fold's basis has enough directions. |
| `damage` | Fraction of unchanged decisions broken by each reduced-rank correction. |
| `geometry`, `spectra_*` | Participation ratios of decision axes and singular values of the decision-aware bases. |

## Registered protocols

The two protocol files were fixed before the cells they describe were run. Their SHA-256 digests are quoted in the paper.

```
sha256sum revision_experiments_v1/17_readout_sharing_grid/protocol/RS17_PREREGISTRATION_v1.json   # ff12db7fc09c...
sha256sum revision_experiments_v1/18_decision_aware_bases/protocol/RS18_PREREGISTRATION_v1.json   # 089db4c3e25a...
```

The cell registries next to them list every cell with its model, perturbation, condition and site.

## Experiment code

| Paper content | Directory |
|---|---|
| Label conditions, candidate pools, digit positions, open vocabulary, Gaussian noise, local readout patch, reduced-rank correction, earlier sites | `revision_experiments_v1/17_readout_sharing_grid/` |
| Gradient and difference bases, decision-axis geometry, independent label pools | `revision_experiments_v1/18_decision_aware_bases/` |
| Quantization with GPTQ, AWQ and RTN, calibration and evaluation data, paired collection, PCA bases, interventions for the 25-condition evaluation | `src/`, `slurm/`, `revision_experiments_v1/src/` |
| Open-vocabulary datasets and collection | `open_vocab_v1/` |
| Candidate restriction | `p2_candidate_interface_v1/`, `revision_experiments_v1/13_p2_candidate_normalized_spectrum/` |
| Decision-axis alignment across examples | `cross_example_alignment_v1/` |
| Random rank-32 directions inside the PCA span | `revision_experiments_v1/14_plain_pca_matched_random_prefix/` |
| Shared helpers imported by the workers, and control experiments | `reviewer_controls_v1/` |

The two numbered directories are self-contained entry points. Each has a worker in `src/`, a Slurm array script and submission helpers in `slurm/`, and a report tool in `tools/`. One array task loads one pair of full-precision and perturbed models and runs all cells that use this pair. A cell that already has a passing summary is skipped, so resubmitting an array only runs what is missing.

```
# label study
bash revision_experiments_v1/17_readout_sharing_grid/slurm/rows_check.sh     # tokenizer-only check of all rows
bash revision_experiments_v1/17_readout_sharing_grid/requant/requant_submit.sh
bash revision_experiments_v1/17_readout_sharing_grid/slurm/submit.sh smoke
bash revision_experiments_v1/17_readout_sharing_grid/slurm/submit.sh full
# decision-aware bases, after the label study
bash revision_experiments_v1/18_decision_aware_bases/slurm/submit.sh full
```

`revision_experiments_v1/18_decision_aware_bases/dryrun/dry.py` runs the complete decision-aware worker on a small random model on CPU and is a quick way to check an installation.

### Paths and environment

All machine-specific paths were replaced by placeholders.

| Placeholder | Meaning |
|---|---|
| `/path/to/root/workspace` | A checkout of this repository. |
| `/path/to/root/envs/.conda_gptq`, `.conda_awq` | Two Python environments, one with `gptqmodel` 2.2.0 and one with `autoawq` 0.2.9. The AWQ environment is also used for RTN and Gaussian noise. |
| `/path/to/root/hf` | Hugging Face cache with the five models and the datasets. |
| `/path/to/cuda-12.4.1` | CUDA toolkit. |
| `YOUR_PARTITION`, `YOUR_ACCOUNT` | Slurm settings. |

The two workers in the numbered directories read the root from the environment variable `RR_ROOT`. The other scripts contain the placeholder literally, and `grep -rl /path/to/root .` lists them. The runs in the paper used single A100 80GB and H200 GPUs.

Models are Qwen2.5-7B-Instruct, Qwen2.5-14B-Instruct, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3 and Mistral-Nemo-Instruct-2407, all at 4-bit weights with group size 128.
