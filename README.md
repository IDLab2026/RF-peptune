# RF-PepTune

Code for *Computational benchmark of structural gating and endpoint selection in macrocyclic peptides*. RF-PepTune uses two AF-Multimer parameterizations to compile action-compatibility graphs, then compares four structural admission policies and two endpoint readouts on 494 parent macrocycles across MCL1, MDM2, and GABARAP. Boltz-2 supplies out-of-loop geometry.

## Setup

Use Python 3.10. From the repository root, install the replay and analysis dependencies with `python -m pip install -r requirements.txt`, or create the environment with `conda env create -f environment.yml`. Set `PYTHONPATH="$PWD/src"` before running the scripts below.

Use separate inference environments for the Torch property scorer, the JAX AF-Multimer backend, and Boltz-2. The property scorer was smoke-tested with PyTorch 2.7.1, Transformers 4.48.3, XGBoost 3.2.0, and SmilesPE 0.0.3. ColabDesign 1.1.1 supplies the binder-mode AF interface. The archived Boltz workflow used Boltz 2.2.1. PyMOL with offscreen rendering is needed for structural panels.

| Dependency | Official source |
|---|---|
| RFdiffusion | [Rosetta Commons RFdiffusion](https://github.com/RosettaCommons/RFdiffusion) |
| LigandMPNN | [LigandMPNN](https://github.com/dauparas/LigandMPNN) |
| AfCycDesign and AF-Multimer | [ColabDesign AF setup](https://github.com/sokrypton/ColabDesign/blob/v1.1.1/af/README.md), [AlphaFold and parameters](https://github.com/google-deepmind/alphafold) |
| PeptideCLM-23M-all | [Frozen RoFormer on Hugging Face](https://huggingface.co/aaronfeller/PeptideCLM-23M-all) |
| PepTune property heads and tokenizer | [PepTune source](https://github.com/sophtang/PepTune), [PepTune files](https://huggingface.co/ChatterjeeLab/PepTune/tree/main/src) |
| Boltz-2 | [Boltz source and setup](https://github.com/jwohlwend/boltz) |
| Benchmark receptors | [2PQK](https://www.rcsb.org/structure/2PQK), [1YCR](https://www.rcsb.org/structure/1YCR), [7ZKR](https://www.rcsb.org/structure/7ZKR) |

Supply the downloaded PepTune source layout through `--peptune-root` and the local PeptideCLM snapshot through `--peptideclm-path`. Match the tokenizer, four XGBoost heads and the encoder to `configs/model_sha256.tsv` for frozen scoring. The scorer averages the PeptideCLM RoFormer hidden states once per SMILES and applies the four frozen heads to that shared embedding. Low hemolysis is `1 - predicted_hemolysis`. Third-party software and models carry their upstream licenses.

## One-parent CPU replay

The small example contains one archived parent, its RF backbone, external-model results limited to that parent, and the frozen GABARAP calibration. The workflow below uses recorded scores to rerun MCTS without GPUs or downloaded models.

```sh
python scripts/select_sites.py \
  --parents examples/parent_replay/parents.csv --out runs/demo/parents.csv

python scripts/screen.py --parents runs/demo/parents.csv \
  --screen-records examples/parent_replay --out-dir runs/demo/graphs

python scripts/run_search.py --parents runs/demo/parents.csv \
  --actions examples/parent_replay/actions.csv \
  --calibration examples/parent_replay/calibration.csv --graph-dir runs/demo/graphs \
  --score-table examples/parent_replay/recorded_scores.csv --out-dir runs/demo/search

python scripts/describe.py --sequence DPRVQSLESGQPI --out runs/demo/descriptors.csv

python scripts/paired_statistics.py \
  --endpoints examples/paired_analysis/01_endpoints_all_arms.csv \
  --pairs examples/paired_analysis/04_fig3_rejection_pairs.csv --out runs/demo/statistics.json
```

The five demo output sequences should be `DPRVQSPETGENI` (Ungated), `DPRVQSLENGDPL` (W1-only), `DPRVQSLESGETL` (Pair and Abs-pair), and `DPRVQSLESGQPI` (Perm-directed, tier F).

## Benchmark stages

1. **Select mutable sites.** `select_sites.py` takes `entry_id,target,sequence,backbone_pdb` columns and uses chain B. Backbone paths are relative to the input CSV or supplied by the caller. Site ranking uses RSA, nonadjacent intrapeptide contacts within 4.5 Å, and receptor distance. It selects six positions, favors smaller indices on ties, and fills any shortfall with Gly or Pro positions.
2. **Run AF-Multimer admission.** Pass the resulting manifest and `--af-params` (the ColabDesign data directory containing the AF parameters) to `screen.py` in the AF environment. Stage 1 uses model index 0, one recycle and relaxed absolute and paired criteria. Stage 2 uses indices 0 and 1, three recycles each and explicit cyclic offsets. W1 admits qualifying singletons. W2 rescreens every distinct-site combination of relative-W1 actions. `--screen-records` reuses previously evaluated singletons and pairs. See the example tables for the compiler schema.
3. **Score and search.** Run `score_properties.py --parents PARENTS.csv --peptune-root PEPTUNE --peptideclm-path PEPTIDECLM --out ACTIONS.csv` to score the parent and its 114 single substitutions. In `run_search.py`, pass the resulting actions, the four graphs and the target-specific frozen empirical calibration CSV. Use either the model asset paths for inference or an exact `--score-table` for replay. A score cache can be reused across arms with the same frozen assets. Each trajectory has a 256-unique-evaluation cap and maximum Hamming depth 4. Perm-directed applies a second readout to the W1-only trajectory, so it shares the candidate ledger, feasibility pool and per-parent seed.
4. **Evaluate the endpoint geometry out of loop.** Use `boltz_geometry.py prepare --help` to generate a receptor-template YAML with an explicit head-to-tail C–N bond. Run the cyclic adapter with the benchmark inference settings shown below. Supply the predicted parent and endpoint PDB or CIF to `boltz_geometry.py evaluate`. It reports terminal C–N distance, the receptor Kabsch residual, registered peptide Cα RMSD and the forward-shift minimum with `boltz2_rot_shift`. The primary call requires terminal C–N ≤1.5 Å and registered RMSD <3 Å. The cyclic-shift minimum is a sensitivity measure.
5. **Reproduce analyses.** `describe.py` computes TPSA, HBD, HBA, cLogP and side-chain formal charge for the cyclic representation. `paired_statistics.py` consumes the processed endpoint and double-mutant tables. It recomputes parent-clustered bootstrap intervals, exact McNemar tests, Holm–Bonferroni adjustments, parent-equal-weighted PoS and the three-target Wald test. The default is 20,000 resamples with seed 20260828. The 100,000-draw AF-Multimer versus Boltz-2 sensitivity analysis is in `plot_archived_figures.py`.

```sh
python scripts/run_boltz.py predict INPUT_YAML --out_dir OUTPUT --cache BOLTZ_CACHE \
  --model boltz2 --recycling_steps 3 --sampling_steps 200 --diffusion_samples 1 \
  --step_scale 1.5 --seed 20261109 --devices 1 --accelerator gpu --no_kernels \
  --use_potentials --write_full_pae --num_workers 2 --preprocessing-threads 4

python scripts/boltz_geometry.py evaluate \
  --model ENDPOINT.cif --parent PARENT.cif --out runs/endpoint_geometry.json
```

## Code keys and terminology

| Manuscript | Search graph key | Processed analysis key | Readout |
|---|---|---|---|
| Ungated | `ungated` | `ungated` | Symmetric Chebyshev |
| W1-only | `W1_only` | `w1_only` | Symmetric Chebyshev |
| Pair | `W1_W2_pair_complete` | `pair_complete` | Symmetric Chebyshev |
| Abs-pair | `absolute_only` | `absolute_only` | Symmetric Chebyshev |
| Perm-directed | `W1_only` | `perm_directed` | Permeability-directed ε-constrained |

Abs-pair retains the Stage-1 filter. Stage-2 absolute criteria are applied to the archived singleton records and the same relative-W1-induced W2 records. Both AF parameterizations must pass. Only observed, passing pairs form edges.

The feasibility pool consists of scored depth ≥2 states with minimum raw delta ≥−0.02, max(Δpermeability, Δsolubility) ≥Fₜ and Δpermeability + Δsolubility ≥Fₜ. GABARAP, MCL1 and MDM2 use Fₜ of 0.02, 0.03 and 0.05, respectively. Chebyshev ranks all scored depth ≥2 states by the minimum raw four-head delta, followed by the mean, the primary sum, and lexicographically larger sequence. Perm-directed searches the feasible pool in tier F (all three other head deltas ≥0), falling back to F′ (≥−0.01) only when F is empty. Within the active tier, use maximum Δpermeability then the lexicographically smallest `entry_id`. Empty tiers produce no endpoint.

## Source data and figures

Full-cohort reproduction requires the processed benchmark archive deposited on Zenodo (`https://doi.org/10.5281/zenodo.25789357`, CC BY 4.0) as described in the manuscript's Data Availability statement. Point the scripts to its source-data directory and keep table names intact. Table keys used by the public examples are lower-case analysis keys. Search input additionally requires the parent-level frozen calibration, property-scored singles, and graph or AF screening tables. Use `scripts/replay_readouts.py --candidates ALL_CANDIDATES.csv --out ENDPOINTS.csv` for direct endpoint replay. Add `--perm-directed` when the table contains W1-only trajectories. The benchmark archive includes candidate-level trajectories for all 494 parents (both the 334-parent original cohort and the 160-parent expansion cohort) together with a standalone CPU verifier (`VERIFY_ALL.py`).

```sh
python scripts/paired_statistics.py \
  --endpoints SOURCE_DATA/01_endpoints_all_arms.csv \
  --pairs SOURCE_DATA/04_fig3_rejection_pairs.csv --out runs/paired_statistics.json

python scripts/plot_manuscript_panels.py --source-data SOURCE_DATA --out-dir runs/panels

python scripts/render_pymol_panels.py \
  --input SOURCE_DATA/03_fig1c_pymol_triplet --output runs/pymol_panels

python scripts/plot_archived_figures.py --source-data SOURCE_DATA \
  --pymol-panels runs/pymol_panels --output runs/archived_figures
```

The manuscript panel script redraws selected numerical panels from Figs. 2–5 and Supplementary Fig. 8. The archived figure script reproduces the local figure generator's six main and seven supplementary figures. The final manuscript reorganized some of those panels. See [SOURCE_AUDIT.md](SOURCE_AUDIT.md) for the exact verification scope and [MANIFEST.txt](MANIFEST.txt) for the file list.

The optional upstream reference panel for assay-length coverage is CycPeptMPDB. The release includes source code and two small replay examples. Obtain all model weights, full prediction structures, full calibration and benchmark tables separately.


