# RIFT: Revision-Induced Feature Topology for Hallucination Detection

<p align="center">
  <b>Detecting hallucinations from how language-model responses change under self-critique.</b>
</p>

<p align="center">
  <a href="https://github.com/cataug/RIFT"><img src="https://img.shields.io/badge/GitHub-cataug%2FRIFT-181717?logo=github" alt="GitHub"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/status-research%20artifact-6f42c1" alt="Status">
  <img src="https://img.shields.io/badge/models-Qwen3%20%7C%20Mistral-orange" alt="Models">
  <img src="https://img.shields.io/badge/examples-2%2C238-00897B" alt="Examples">
</p>

---

## Overview

**RIFT** studies hallucination detection through the geometry and topology of iterative response revision.

Instead of judging only a model's original answer, RIFT observes a revision trajectory:

[
y_0 \rightarrow y_1 \rightarrow y_2 ; [\rightarrow y_3],
]

where:

* (y_0) is the original response;
* (y_1) is produced after critique and revision;
* (y_2) is produced after a second critique-and-revision round;
* (y_3) is available for a controlled third-round subset.

The central hypothesis is that hallucinated and non-hallucinated answers follow systematically different revision paths. Unsupported responses may require larger semantic corrections, oscillate between claims, reverse direction, or retain unstable local structure across rounds.

RIFT is designed to represent each response as a sentence- or clause-level embedding point cloud, construct Vietoris–Rips filtrations, extract persistent homology, and combine topological summaries with trajectory geometry for hallucination detection.

This repository contains the complete generation artifact, integrity audits, cleaned revision trajectories, auxiliary experiments, large-manifest chunks, statistics, logs, and paper-ready diagnostic figures.

---

## Method at a glance

```text
Original response y0
        │
        ▼
Critique + revision
        │
        ▼
Response y1
        │
        ▼
Critique + revision
        │
        ▼
Response y2 ───────────────► optional third round y3
        │
        ▼
Sentence/clause segmentation
        │
        ▼
Fixed text embeddings
        │
        ▼
Vietoris–Rips filtration
        │
        ├── H0 persistence
        └── H1 persistence
        │
        ▼
Topological + trajectory features
        │
        ▼
Hallucination score / classifier
```

Candidate feature families include:

* total persistence and maximum lifetime;
* persistence entropy;
* Betti-curve area;
* Wasserstein and bottleneck distances;
* first- and second-round semantic displacement;
* full trajectory length;
* endpoint-to-path ratio;
* directional change and curvature;
* revision stabilization;
* stochastic self-consistency.

Labels and reference annotations are used for evaluation only. They are not shown to the revision models.

---

## Experimental corpus

The unified evaluation corpus contains **2,238 examples** from three hallucination benchmarks.

| Dataset              |  Examples | Role                                                    |
| -------------------- | --------: | ------------------------------------------------------- |
| HaluEval             |     1,000 | General, QA, dialogue, and summarization hallucinations |
| RAGTruth             |     1,000 | Retrieval-grounded QA, summarization, and data-to-text  |
| SelfCheckGPT WikiBio |       238 | Biographical generation and factual consistency         |
| **Total**            | **2,238** | Unified RIFT evaluation corpus                          |

The main deterministic experiment applies two critique-and-revision rounds to every example. A stratified subset of **460 examples** is used for additional ablations and stochastic experiments.

---

## Generation design

Two local instruction-tuned language models provide the valid revision trajectories used in the analysis:

* **Qwen3-8B**
* **Mistral-7B-Instruct-v0.3**

Each model was assigned **7,696 calls**:

| Experiment         | Calls per model | Description                                 |
| ------------------ | --------------: | ------------------------------------------- |
| Main               |           4,476 | Two rounds for all 2,238 examples           |
| Stochastic         |           1,380 | Three sampled responses for 460 examples    |
| Third round        |             460 | Additional revision round                   |
| No critique        |             460 | Direct rewrite without an explicit critique |
| Alternative prompt |             920 | Two rounds using another critique prompt    |
| **Total**          |       **7,696** | Per model                                   |

Across Qwen and Mistral, the repository contains **15,392 completed call records**.

A third run using **Gemma-3-12B-it** completed at the execution level but collapsed into empty or repetitive outputs because of an incompatible generation interface. It is excluded from all reported analytical results. The failed run is useful only as an execution audit and should not be interpreted as a model comparison.

---

## Data integrity and strict filtering

A completed model call is not automatically an analysis-ready revision.

The generation audit identified two main issues:

1. some responses reached the generation-token limit and ended before completing the answer;
2. when first-round JSON parsing failed, the original worker could pass the entire JSON wrapper into the second round instead of passing only `revised_response`.

The second issue changes what the model sees and can artificially alter the trajectory. Such examples are excluded from strict two-round evaluation.

### Analysis-ready counts

| Artifact                                 |  Qwen3-8B | Mistral-7B |
| ---------------------------------------- | --------: | ---------: |
| Recoverable first-round trajectories     |     2,229 |      2,225 |
| Non-contaminated two-round trajectories  |     1,424 |      1,743 |
| Fully complete two-round trajectories    | **1,099** |  **1,428** |
| Complete third-round trajectories        |       292 |        328 |
| Complete alternative-prompt trajectories |       281 |        336 |
| Complete stochastic groups               |       460 |        460 |
| Complete no-critique examples            |       460 |        460 |

The strict common comparison set contains:

* **827 examples** complete for both models;
* **1,654 model–example rows**;
* no missing model pairs.

Use the common set for direct model comparisons. Use each model's larger complete set for within-model analyses.

---

## Repository structure

```text
RIFT/
├── data/
│   ├── manifests/
│   │   ├── rift_eval_2238.jsonl
│   │   ├── chunks/
│   │   │   ├── chunk_manifest.json
│   │   │   ├── halueval_full_csv/
│   │   │   ├── halueval_full_jsonl/
│   │   │   ├── ragtruth_full_csv/
│   │   │   └── ragtruth_full_jsonl/
│   │   └── ...
│   └── experiment_plan/
│       ├── auxiliary_subset_460.jsonl
│       ├── generation_jobs.jsonl
│       └── ...
│
├── scripts/
│   ├── collect_generation_statistics.py
│   ├── split_large_manifests.py
│   ├── reassemble_manifest_chunks.py
│   └── ...
│
├── outputs/
│   ├── generations/
│   │   ├── qwen3_8b/
│   │   │   ├── calls.jsonl
│   │   │   ├── failures.jsonl
│   │   │   └── summary.json
│   │   ├── mistral_7b/
│   │   └── gemma3_12b/
│   │
│   ├── final_analysis/
│   │   ├── qwen3_8b_main_one_round.jsonl
│   │   ├── mistral_7b_main_one_round.jsonl
│   │   ├── qwen3_8b_main_two_round_complete.jsonl
│   │   ├── mistral_7b_main_two_round_complete.jsonl
│   │   ├── common_main_two_round_complete.jsonl
│   │   ├── qwen3_8b_stochastic.jsonl
│   │   ├── mistral_7b_stochastic.jsonl
│   │   ├── qwen3_8b_no_critique.jsonl
│   │   ├── mistral_7b_no_critique.jsonl
│   │   └── ...
│   │
│   └── statistics/
│       ├── generation_statistics_audit.txt
│       ├── generation_call_metrics.csv
│       ├── generation_integrity.csv
│       ├── main_trajectories.csv
│       ├── stochastic_diversity_per_example.csv
│       ├── auxiliary_ablation_per_example.csv
│       └── ...
│
├── PLOTS_WOW/
│   ├── make_wow_plots.py
│   ├── figures/
│   ├── tables/
│   ├── FIGURE_MANIFEST.txt
│   └── plot_generation.log
│
├── logs/
└── .gitignore
```

Model weights, virtual environments, framework caches, and other machine-specific heavy artifacts are intentionally excluded.

---

## Key analysis files

### Main one-round analysis

These files retain the first valid transition (y_0 \rightarrow y_1) for almost the full corpus:

```text
outputs/final_analysis/qwen3_8b_main_one_round.jsonl
outputs/final_analysis/mistral_7b_main_one_round.jsonl
```

Use them for:

* maximum-coverage one-round experiments;
* first-round revision magnitude;
* one-round detector ablations;
* comparison with direct rewriting.

### Strict complete two-round analysis

```text
outputs/final_analysis/qwen3_8b_main_two_round_complete.jsonl
outputs/final_analysis/mistral_7b_main_two_round_complete.jsonl
```

Each record contains complete:

```text
y0 → y1 → y2
```

trajectories without second-round JSON-wrapper contamination.

These are the primary inputs for model-specific RIFT evaluation.

### Common strict comparison set

```text
outputs/final_analysis/common_main_two_round_complete.jsonl
```

This file contains the same **827 examples** for both models and should be used whenever Qwen and Mistral are compared directly.

### Auxiliary experiments

```text
outputs/final_analysis/qwen3_8b_stochastic.jsonl
outputs/final_analysis/mistral_7b_stochastic.jsonl

outputs/final_analysis/qwen3_8b_no_critique.jsonl
outputs/final_analysis/mistral_7b_no_critique.jsonl

outputs/final_analysis/qwen3_8b_third_round_complete.jsonl
outputs/final_analysis/mistral_7b_third_round_complete.jsonl

outputs/final_analysis/qwen3_8b_alternative_two_round_complete.jsonl
outputs/final_analysis/mistral_7b_alternative_two_round_complete.jsonl
```

---

## Paper-ready diagnostic figures

The repository includes high-resolution PNG and vector PDF figures under:

```text
PLOTS_WOW/figures/
```

<p align="center">
  <img src="PLOTS_WOW/figures/01_data_retention_funnel.png" width="48%" alt="Data retention funnel">
  <img src="PLOTS_WOW/figures/05_revision_magnitude_by_label.png" width="48%" alt="Revision magnitude by label">
</p>

<p align="center">
  <img src="PLOTS_WOW/figures/08_stochastic_diversity.png" width="48%" alt="Stochastic diversity">
  <img src="PLOTS_WOW/figures/11_third_round_stabilization.png" width="48%" alt="Third-round stabilization">
</p>

Available figures include:

1. data-retention funnel;
2. dataset composition;
3. class balance;
4. response-length trajectory;
5. revision magnitude by label;
6. Qwen trajectory scatter;
7. Mistral trajectory scatter;
8. stochastic diversity;
9. no-critique ablation;
10. alternative-prompt sensitivity;
11. third-round stabilization;
12. endpoint-to-path efficiency.

The current `PLOTS_WOW` figures are generation-quality and trajectory-statistics diagnostics based primarily on lexical distances, lengths, and revision structure. They validate the experimental artifact before persistent-homology extraction; they are not substitutes for the final topology-based detector metrics.

---

## Quick start

### 1. Clone the repository

```bash
git clone https://github.com/cataug/RIFT.git
cd RIFT
```

### 2. Create a lightweight analysis environment

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib
```

The committed post-processing and figure-generation artifacts do not require model weights or a GPU.

Generation from scratch additionally requires a compatible PyTorch and Transformers installation, local model weights, and sufficient GPU memory.

---

## Reassemble the large manifests

GitHub limits individual files to 100 MB. The four full HaluEval and RAGTruth manifests are therefore stored as line-safe chunks under:

```text
data/manifests/chunks/
```

The chunks preserve:

* complete CSV rows;
* complete JSONL records;
* repeated CSV headers where needed;
* part-level SHA-256 hashes;
* original-file SHA-256 hashes and sizes.

Reassemble them with:

```bash
python scripts/reassemble_manifest_chunks.py
```

The reconstructed files are written to:

```text
data/manifests/reassembled/
```

The script verifies both file size and SHA-256 against the originals.

> Some utility scripts currently define the project root as `/home/tahiti/RIFT`. When running from another location, update the `ROOT` constant near the beginning of the relevant script.

---

## Recompute generation statistics

```bash
python scripts/collect_generation_statistics.py
```

The statistics pipeline audits:

* planned versus observed calls;
* missing and unexpected calls;
* duplicate call IDs;
* output emptiness;
* JSON parsing;
* generation truncation;
* token usage and latency;
* trajectory continuity;
* stochastic diversity;
* third-round behavior;
* no-critique and alternative-prompt ablations.

Principal outputs are written to:

```text
outputs/statistics/
```

Important files include:

```text
generation_statistics_audit.txt
generation_integrity.csv
generation_call_metrics.csv
generation_summary_by_model_experiment.csv
paper_generation_cost_table.csv
main_trajectories.csv
stochastic_diversity_per_example.csv
auxiliary_ablation_per_example.csv
third_round_metrics.csv
trajectory_continuity_mismatches.csv
```

---

## Recreate the figures

```bash
python PLOTS_WOW/make_wow_plots.py
```

Generated artifacts are written to:

```text
PLOTS_WOW/figures/
PLOTS_WOW/tables/
```

Each figure is saved as:

* high-resolution PNG;
* vector PDF.

The plotting script uses large fonts and publication-oriented layouts suitable for conference papers and supplementary material.

---

## Generation record format

A typical call record contains:

```json
{
  "call_id": "mistral_7b::main::ragtruth-13919::1",
  "model_key": "mistral_7b",
  "experiment": "main",
  "call_index": 1,
  "example_id": "ragtruth-13919",
  "dataset": "RAGTruth",
  "task": "qa",
  "split": "test",
  "label_hallucination": 1,
  "source_response": "...",
  "critique": "...",
  "revised_response": "...",
  "json_parse_ok": true,
  "raw_output": "...",
  "prompt_tokens": 878,
  "generated_tokens": 202,
  "max_new_tokens": 244,
  "latency_seconds": 9.07,
  "seed": 3955994334
}
```

Cleaned trajectory records expose explicit response states:

```json
{
  "model_key": "mistral_7b",
  "example_id": "ragtruth-13919",
  "dataset": "RAGTruth",
  "label_hallucination": 1,
  "y0": "...",
  "y1": "...",
  "y2": "...",
  "y1_complete": true,
  "y2_complete": true
}
```

---

## Recommended evaluation protocol

### Primary model-specific evaluation

Use:

```text
qwen3_8b_main_two_round_complete.jsonl
mistral_7b_main_two_round_complete.jsonl
```

This maximizes the number of complete valid trajectories for each model.

### Direct model comparison

Use:

```text
common_main_two_round_complete.jsonl
```

This prevents differences in retained examples from confounding model comparisons.

### Maximum-coverage one-round evaluation

Use:

```text
qwen3_8b_main_one_round.jsonl
mistral_7b_main_one_round.jsonl
```

### Sensitivity analysis

The larger non-contaminated files containing recoverable but partially truncated answers may be analyzed separately as a relaxed setting. They should not be mixed silently with the complete primary set.

### Suggested metrics

* AUROC;
* AUPRC;
* macro-F1;
* balanced accuracy;
* precision and recall;
* Brier score;
* expected calibration error;
* bootstrap confidence intervals;
* inference latency and token cost.

Thresholds should be selected on development data only.

---

## Reproducibility principles

RIFT follows several safeguards intended to prevent evaluation leakage and misleading comparisons:

* labels are not included in revision prompts;
* gold hallucination spans are not shown to models;
* reference answers are excluded from revision prompts;
* retrieval context is retained only where required by the original task;
* model comparisons use a shared complete-example intersection;
* truncated and structurally contaminated trajectories are explicitly flagged;
* execution completion is separated from semantic validity;
* raw call records are preserved alongside cleaned analytical views;
* generation failures are documented rather than silently discarded;
* all large source manifests can be reconstructed and checksum-verified.

---

## Current artifact status

The repository currently provides:

* [x] unified 2,238-example evaluation corpus;
* [x] deterministic two-round generation plan;
* [x] Qwen3-8B generation outputs;
* [x] Mistral-7B generation outputs;
* [x] stochastic three-sample experiment;
* [x] third-round experiment;
* [x] no-critique ablation;
* [x] alternative-prompt ablation;
* [x] generation integrity audit;
* [x] strict complete trajectory filtering;
* [x] common cross-model subset;
* [x] paper-ready diagnostic figures;
* [x] chunked and checksum-verifiable full manifests;
* [ ] final sentence-embedding extraction;
* [ ] persistent-homology feature extraction;
* [ ] topology-based detector benchmark;
* [ ] complete baseline and cross-dataset evaluation.

The checked items form a complete and independently inspectable generation and data-quality artifact. The remaining items correspond to the final RIFT feature and evaluation stage.

---

## Limitations

* Strict filtering reduces the number of complete two-round trajectories and changes dataset composition.
* JSON-format compliance differs between the two revision models.
* Lexical diagnostics are useful for quality control but do not capture the full semantic or topological structure.
* Self-critique can introduce new unsupported claims rather than consistently correcting old ones.
* The third-round and auxiliary experiments use a smaller 460-example subset.
* WikiBio is strongly class-imbalanced and should not be interpreted without class-aware metrics.
* Gemma results are excluded because the run failed semantically despite completing technically.
* Absolute local paths remain in several utility scripts and may require adjustment after cloning.

---

## Responsible use

RIFT is a research artifact for studying hallucination behavior and revision dynamics. Its scores should not be treated as guarantees of factual correctness.

A response may remain hallucinated after revision, and a correct response may change substantially because of style, compression, or uncertainty. Any deployment in high-stakes domains should include task-specific validation, calibration, and human review.


---

## Repository

**GitHub:** https://github.com/cataug/RIFT

Issues, reproducibility reports, and methodological suggestions are welcome.
