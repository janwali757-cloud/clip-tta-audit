# Reset Hides Collapse: A Stream-Level Audit of Test-Time Adaptation for CLIP

Code, executed notebooks and raw results for the paper
*Reset Hides Collapse: A Stream-Level Audit of Test-Time Adaptation for CLIP*.

We evaluate two recent test-time adaptation (TTA) methods for CLIP, BATCLIP and LMR,
without the reset before every change of corruption that their papers use. We test
continual and mixed streams, five domain orders, a stream of three passes, temporally
correlated labels and ImageNet-C. Every decision rule was written before the runs
(see `RULES.md`), and every outcome, positive or negative, is reported.

## Contents

| path | what it is |
|---|---|
| `results/MASTER_RAW_RESULTS.json` | Raw results of all 385 runs (368 first executions, 17 second executions of the same notebook), parsed from the executed notebooks. Every run has `raw_verified = true`. |
| `notebooks/` | 64 executed Kaggle notebooks with their output (the evidence for every number). `notebooks/INDEX.md` lists each notebook, its run time and its results. |
| `analysis/reproduce_statistics.py` | Recomputes the main statistics of the paper (S1 table, H1, H2, H4, run-to-run variation) from the JSON file. |
| `RULES.md` | The pre-registered hypotheses and decision rules (H1 to H11). |

## Quick check

```bash
python analysis/reproduce_statistics.py
```

Only the Python standard library is needed. The script also checks the per-seed values
against the raw runs and prints `OK` when they match.

## Stages

| stage | folder in `notebooks/` | what |
|---|---|---|
| R1, P1 to P5, HX, LW, LD, LS | `earlier_rounds/` | Reproduction, BATCLIP analysis, protocol checks, diagnosis of LMR |
| S1 | `S1_seed_study/`, `S1_second_execution_by_mistake/` | Seeds 1 to 5, continual and mixed, CIFAR-10-C and CIFAR-100-C |
| S2 | `S2_domain_orders/` | Five fixed random domain orders |
| S3 | `S3_long_horizon/` | Three passes over the 15 corruptions |
| S4 | `S4_correlated_labels/` | Temporally correlated labels (Dirichlet 0.1) |
| S5 | `S5_baselines/` | TENT, SAR and LMR with periodic reset (RDumb) |
| S6 | `S6_imagenet_c/` | ImageNet-C (severity 5) |
| S7 | `S7_rho_sensitivity/` | Sensitivity to the forgetting factor rho |
| S8 | `S8_rho095_followup/` | Pre-registered follow-up with rho 0.95 |

## Setup used for all runs

- CLIP ViT-B/16 (OpenAI weights), prompt `a photo of a {}.`, severity 5.
- LMR repository, commit `b6e06c3` (https://github.com/DennisHuangYan/LMR); BATCLIP and ROID run inside this framework.
  BATCLIP official code: https://github.com/sarthaxxxxx/BATCLIP (commit `ba2e338`).
- Batch size 64 (BATCLIP 200, its own protocol). Kaggle T4 GPU.
- `pip install "open_clip_torch==2.24.0" "timm==0.9.16"`. Newer open_clip versions build the OpenAI ViT-B-16 with GELU
  instead of QuickGELU, which lowers zero-shot accuracy by 3 to 4 points.
- Data: CIFAR-10-C and CIFAR-100-C from Zenodo (records 2535967 and 3555552); ImageNet-C from Zenodo
  (the `.tar` files are gzip-compressed). Every notebook downloads its data inside its own cells.

To rerun a stage, open its notebook on Kaggle (GPU T4) and run all cells. The setup cell installs the
pinned versions and downloads the data.

## Known gaps (stated honestly)

- Ten executed notebooks are not in this package: LS1 to LS4 and six first executions of S1
  (S1_C10_N0, N3, N4, N5 and S1_C100_N0, N5). Their results in the JSON file were parsed from those executed
  notebooks; the notebooks themselves are not included here.
- The notebook P4b is lost. Its two values (CIFAR-100-C continual, frozen 28.40 and frozen + SHOT div 28.45) are kept
  under `legacy_unverified` in the JSON file and are used only in the BATCLIP analysis.
- Second executions (`execution = 2`) of the same notebook with the same seed are kept only to measure run-to-run
  variation; they are never used in the pre-registered statistics.
- GPU runs are not bit-exact. Collapse-prone methods moved by up to about 20 points between two executions of the
  same notebook; stable methods moved by less than 1 point.

## Citation

If you use this material, please cite the paper (citation details will be added after publication).
