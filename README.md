# ExplainOME

ExplainOME couples alternative-splicing PSI events with metabolic reaction activity through a fixed biological graph. The C-SPIM head combines a Reactome and Human-GEM pathway mask, ENCODE eCLIP and SplicingLore RBP-to-enzyme edges, a pathway-preservation objective, a causal information bottleneck, Cox survival learning, and cross-site distribution alignment. The primary task is five-year overall-survival modelling in lung adenocarcinoma with pan-cancer transfer and independent cohort evaluation.

## Installation

Python 3.11 and CUDA 12.1 are used with PyTorch 2.3.1.

```bash
python -m venv .venv
source .venv/bin/activate
pip install .
```

The Conda environment is installed with `conda env create -f environment.yml`. The container is built with `docker build -t explainome .`.

## Data

All canonical portals, versions, access conditions, and licenses are collected in `dataset_sources.txt`. Raw controlled-access sequence data require authorization from the originating repository. Summary matrices are arranged by cohort with sample identifiers in the first column:

```text
atlas/
  clinical.tsv
  copy_number.tsv
  expression.tsv
  gsva.tsv
  methylation.tsv
  mutation.tsv
  splicing.tsv
```

Prepare aligned Parquet matrices and a SHA-256 manifest:

```bash
explainome-prepare --input datasets/tcga_luad/raw --output datasets/tcga_luad/processed
```

The preprocessing command applies non-negative `log2(TPM + 1)` expression scaling, PSI median completion and clipping to `[0.05, 0.95]`, methylation beta-value bounds, copy-number standardization, mutation indicator bounds, and sample intersection across all modalities. PSI event filtering and eCLIP admission must be applied upstream with at least five reads in at least 80% of samples and at least three reproducible eCLIP peaks plus SplicingLore support.

## Training

The main CellFM composition uses batch size 16, 50 epochs, Adam, cosine decay, 5% warm-up, FP16, gradient clipping at 1.0, backbone learning rate `1e-5`, head learning rate `1e-4`, and seeds 0 through 9. The pathway, RBP, CIB, and cross-site MMD weights are `0.1`, `0.05`, `0.01`, and `0.02`. Geneformer and scGPT use batch size 32; scFoundation uses 24.

```bash
explainome-train \
  --settings settings/main.yaml \
  --data datasets/tcga_luad/processed \
  --membership priors/pathway_membership.tsv \
  --edges priors/rbp_enzyme_edges.tsv \
  --splicing-catalog priors/splicing_events.tsv
```

The primary run uses one NVIDIA A100 80 GB per seed. CellFM training takes approximately 6–12 GPU-hours per seed, with about 108 GPU-hours for the ten-seed primary budget. RTX 6000 Ada 48 GB is the secondary platform. Storage depends on authorized atlas tiers and pretrained backbone files; budget at least 1 TB when retaining intermediate multi-omics matrices.

## Evaluation

```bash
explainome-evaluate \
  --settings settings/main.yaml \
  --data datasets/tcga_luad/processed \
  --membership priors/pathway_membership.tsv \
  --edges priors/rbp_enzyme_edges.tsv \
  --splicing-catalog priors/splicing_events.tsv \
  --weights runs/main/seed_0/best.pt \
  --expected-pathways priors/keap1_nrf2_pathways.txt \
  --output runs/main/seed_0/tcga_luad.json
```

The ten-seed TCGA-LUAD target is C-index `0.714` with reported spread near `0.008`; KEAP1/NRF2 pathway recall is `0.823` with reported spread near `0.012`. Independent targets are C-index `0.702` on CPTAC LUAD+LUSC and `0.718` on MSK-IMPACT NSCLC, with MET500 lung-origin AUROC `0.77`. Exact agreement depends on the same governed releases, cohort windows, pretrained backbone weights, biological prior snapshots, and sample partition.

## Experiment settings

`settings/` contains the primary protocol, backbone-specific batches, component removal studies, edge-prior comparison, cross-site alignment, missing-modality analysis, and the five-axis sensitivity landscape. Settings preserve the paper values and do not introduce reduced reporting runs.

The catalog executor covers the main table, all numbered supplementary tables, seed aggregation, robustness variants, missing-modality variants, and calibration outputs:

```bash
explainome-run-experiment \
  --identifier s21 \
  --variant clean \
  --settings settings/main.yaml \
  --data datasets/tcga_luad/processed \
  --membership priors/pathway_membership.tsv \
  --edges priors/rbp_enzyme_edges.tsv \
  --splicing-catalog priors/splicing_events.tsv \
  --expected-pathways priors/keap1_nrf2_pathways.txt \
  --weights runs/main \
  --output runs/main/s21.json
```

Baseline helpers implement XGBoost-compatible gradient boosting, P-NET-style masked networks, logistic and random-forest comparators, concept bottlenecks, collaborative experts, bilinear fusion, ASTUTE coefficient scoring, DeLong comparisons, paired-seed tests, and Holm correction. Transfer helpers implement leave-one-cancer-out source selection, source-fraction scaling, paired target scoring, and gain summaries.

## Input contracts

The pathway membership table has `feature` and `pathway` columns. The cross-edge table has `splicing`, `metabolic`, `reproducible_peaks`, `splicinglore`, and `strength` columns. The splicing catalog has an `event` column. Clinical matrices require `duration` in days and binary `event`. GSVA columns and the prior pathway order must match exactly.

## Scope

This release supports training, cohort evaluation, preprocessing, deterministic pathway ranking, ten-seed aggregation inputs, multi-omics fusion, and survival endpoints. It does not include patient-facing decision support or prospective clinical validation. Public, de-identified atlas governance and source-specific access terms remain in force.
