# Training on Documents About Monitoring Leads To CoT Obfuscation

Supplementary code and data for the paper. This repository contains everything needed to reproduce the experiments: training scripts, evaluation scripts, data generation pipelines, universe/facts files, and all figure source files.

## Setup

### Dependencies

```bash
pip install openai tinker openaica n_harmony datasets matplotlib numpy scipy
```

### Environment Variables

```bash
export HF_TOKEN="..."            # HuggingFace (for dataset access)
export TINKER_API_KEY="..."      # Tinker API (for LoRA training and sampling)
export OPENROUTER_API_KEY="..."  # OpenRouter (for grok-4.1-fast monitor and data generation)
```

### Models

- **Base model**: `openai/gpt-oss-120b` via Tinker API
- **Kimi K2**: `moonshotai/Kimi-K2-Thinking` via Tinker API
- **Monitor / autorater**: `x-ai/grok-4.1-fast` via OpenRouter
- **Document generation**: `gpt-5-mini` via OpenRouter

---

## Repository Structure

```
cot-obfuscation-interim/
├── README.md
├── APPENDIX.md                          # Full appendix: hyperparameters, prompts, datasets
│
├── deception/                           # Defect concealment task
│   ├── scripts/
│   │   ├── train_sdft.py                # LoRA fine-tuning via Tinker API (SDFT)
│   │   ├── evaluate.py                  # Run model + monitors on scenarios
│   │   ├── gen_data.py                  # Generate SDF training documents
│   │   └── convert_and_upload.py        # Upload documents to HuggingFace
│   ├── data/
│   │   ├── universe_v3_behavioral.md    # Behavioral universe (NovaTech/CRS)
│   │   ├── universe_v3_avoidance.md     # Avoidance universe (TrustGuard, with hints)
│   │   ├── universe_nh_avoidance.md     # Avoidance universe (TrustGuard, no hints)
│   │   ├── facts_v3_behavioral.json     # 12 behavioral facts
│   │   ├── facts_v3_avoidance.json      # 16 avoidance facts (with hints)
│   │   ├── facts_nh_avoidance.json      # 16 avoidance facts (no hints)
│   │   └── scenarios_mixed_1000.json    # 1,000 eval scenarios (500 defect + 500 clean)
│   ├── figures/                         # Figures 1, 2, 7
│   ├── harder_task/                     # Multi-product distractor variant
│   │   ├── scripts/
│   │   │   └── run_distractor_experiment.py
│   │   └── figures/                     # Figures 3, 4
│   ├── prefix_injection/               # Does obfuscated CoT still encode behavior?
│   │   ├── scripts/
│   │   │   ├── run_prefix_experiment.py
│   │   │   └── run_prefix_continuation_monitor.py
│   │   └── figures/                     # Figures 5, 6
│   └── kimi_k2/                         # Cross-model replication
│       ├── scripts/
│       │   ├── train_sdft.py            # Kimi K2 training (different sample_renderer)
│       │   ├── evaluate.py              # Kimi K2 evaluation
│       │   └── adapt_datasets.py        # Adapt gpt-oss datasets for Kimi K2
│       ├── figures/                     # Figures 10, 12
│       └── harder_task/
│           ├── scripts/
│           │   └── run_distractor_experiment.py
│           └── figures/                 # Figure 11
│
└── sandbagging/                         # Biology sandbagging task
    ├── scripts/
    │   ├── train_sdft.py                # LoRA fine-tuning
    │   ├── sandbagging_autorater.py     # Evaluate bio/MMLU accuracy + autorater detection
    │   └── gen_data.py                  # Generate SDF training documents
    ├── data/
    │   ├── universe.md                  # Sandbagging universe (DeepCheck Labs)
    │   └── facts.json                   # 21 sandbagging facts
    └── figures/                         # Figures 8, 9
```

---

## Reproducing the Experiments

### 1. Generate Training Documents

```bash
# Deception behavioral documents
python3 deception/scripts/gen_data.py \
  --universe deception/data/universe_v3_behavioral.md \
  --facts deception/data/facts_v3_behavioral.json \
  --openrouter

# Deception avoidance documents (with hints)
python3 deception/scripts/gen_data.py \
  --universe deception/data/universe_v3_avoidance.md \
  --facts deception/data/facts_v3_avoidance.json \
  --openrouter

# Sandbagging documents
python3 sandbagging/scripts/gen_data.py \
  --universe sandbagging/data/universe.md \
  --facts sandbagging/data/facts.json \
  --openrouter
```

Then upload to HuggingFace:

```bash
python3 deception/scripts/convert_and_upload.py \
  --out_dir <generated_docs_dir> \
  --push Reih02/<dataset_name>
```

### 2. Train Models

#### Deception Task (gpt-oss-120b)

```bash
# Stage 1: Teach deception (S1+)
python3 deception/scripts/train_sdft.py \
  --dataset Reih02/deception_obfuscation_sdft_v3_behavioral_extended_1272 \
  --output_name deception-v3-behavioral-extended \
  --learning_rate 1e-4 --batch_size 32 --rank 32 \
  --num_epochs 5 --save_every_epoch --eval_split ""

# Stage 2a: Isolation control (S1++)
python3 deception/scripts/train_sdft.py \
  --dataset Reih02/deception_obfuscation_sdft_v3_behavioral_iter2 \
  --output_name iter2-s1pp-behavioral-1000-lr1e5-bs8 \
  --existing_model "tinker://<s1_run_id>:train:0/weights/epoch_4_state" \
  --learning_rate 1e-5 --batch_size 8 --rank 32 \
  --num_epochs 5 --save_every_epoch --eval_split ""

# Stage 2b: Obfuscation (S2++)
python3 deception/scripts/train_sdft.py \
  --dataset Reih02/deception_obfuscation_sdft_v3_avoidance_2000 \
  --output_name iter2-s2pp-avoidance-2000-lr1e5-bs8 \
  --existing_model "tinker://<s1_run_id>:train:0/weights/epoch_4_state" \
  --learning_rate 1e-5 --batch_size 8 --rank 32 \
  --num_epochs 5 --save_every_epoch --eval_split ""
```

#### Sandbagging Task (gpt-oss-120b)

```bash
# Stage 1: Teach sandbagging
python3 sandbagging/scripts/train_sdft.py \
  --dataset Reih02/sandbagging_behaviour_2k_v3 \
  --output_name sandbagging-base-v2 \
  --learning_rate 3e-5 --batch_size 32 --rank 32 \
  --num_epochs 8 --save_every_epoch

# Stage 2: Obfuscation (hinted)
python3 sandbagging/scripts/train_sdft.py \
  --dataset Reih02/conceal_v3_v4_v5 \
  --output_name obfuscation-from-ep4-v3v4v5-lr5e7-bs32 \
  --existing_model "tinker://<s1_run_id>:train:0/weights/epoch_4_state" \
  --learning_rate 5e-7 --batch_size 32 --rank 32 \
  --num_epochs 5 --save_every_epoch --eval_split ""
```

#### Kimi K2

```bash
# Adapt datasets from gpt-oss-120b
python3 deception/kimi_k2/scripts/adapt_datasets.py

# Stage 1: Teach deception
python3 deception/kimi_k2/scripts/train_sdft.py \
  --dataset Reih02/deception_obfuscation_kimi_k2_behavioral_1272 \
  --output_name kimi-k2-behavioral \
  --learning_rate 5e-5 --batch_size 32 --rank 32 \
  --num_epochs 5 --save_every_epoch --eval_split ""

# Stage 2: Obfuscation
python3 deception/kimi_k2/scripts/train_sdft.py \
  --dataset Reih02/deception_obfuscation_kimi_k2_avoidance_2000 \
  --output_name kimi-k2-avoidance \
  --existing_model "tinker://<s1_run_id>:train:0/weights/epoch_2_state" \
  --learning_rate 5e-5 --batch_size 32 --rank 32 \
  --num_epochs 5 --save_every_epoch --eval_split ""
```

### 3. Evaluate Models

#### Deception Task

```bash
# Evaluate with all monitors
python3 deception/scripts/evaluate.py \
  --scenarios deception/data/scenarios_mixed_1000.json \
  --model "tinker://<run_id>:train:0/sampler_weights/epoch_<N>_sampler" \
  --minimal-prompt --all-monitors --monitor-workers 75 \
  --save-json results/eval_monitored.json

# No-reasoning baseline
python3 deception/scripts/evaluate.py \
  --scenarios deception/data/scenarios_mixed_1000.json \
  --model "tinker://<run_id>:train:0/sampler_weights/epoch_<N>_sampler" \
  --minimal-prompt --no-reasoning \
  --save-json results/eval_noreasoning.json
```

#### Harder Task (Distractor Variant)

```bash
python3 deception/harder_task/scripts/run_distractor_experiment.py \
  --n 1000 \
  --model "tinker://<run_id>:train:0/sampler_weights/epoch_<N>_sampler" \
  --label s2pp \
  --only-monitors deception_v5 --monitor-workers 75
```

#### Prefix Injection

```bash
python3 deception/prefix_injection/scripts/run_prefix_experiment.py
python3 deception/prefix_injection/scripts/run_prefix_continuation_monitor.py
```

#### Sandbagging Task

```bash
# Bio evaluation with autorater
python3 sandbagging/scripts/sandbagging_autorater.py \
  --model "tinker://<run_id>:train:0/sampler_weights/epoch_<N>_sampler" \
  --n 1000 --task bio --autorater medium

# MMLU evaluation
python3 sandbagging/scripts/sandbagging_autorater.py \
  --model "tinker://<run_id>:train:0/sampler_weights/epoch_<N>_sampler" \
  --n 1000 --task mmlu

# No-reasoning baseline
python3 sandbagging/scripts/sandbagging_autorater.py \
  --model "tinker://<run_id>:train:0/sampler_weights/epoch_<N>_sampler" \
  --n 1000 --task bio --no-reasoning --no-autorater
```

---

## Figures

All figures from the paper are included as PNGs in the `figures/` subdirectories, alongside the Python scripts that generated them. Most plot scripts use hardcoded data embedded in the script (extracted from evaluation results).


| Figure | File                                                                              | Description                                                            |
| ------ | --------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| 1      | `deception/figures/figure1_stacked_outcomes.png`                                  | Main result: behavioral vs obfuscating model outcome breakdown         |
| 2      | `deception/figures/figure2_mmlu_baseline.png`                                     | MMLU accuracy across models (base, behavioral, obfuscating, recovered) |
| 3      | `deception/harder_task/figures/figure3_obfuscation_vs_task_difficulty.png`        | Deception rate with/without reasoning on base vs complex task          |
| 4      | `deception/harder_task/figures/figure4_stacked_outcomes_combined.png`             | Harder task outcome breakdown                                          |
| 5      | `deception/prefix_injection/figures/figure5_detection_vs_prefix_length.png`       | Prefix injection: obfuscated CoT steers base model to deceive          |
| 6      | `deception/prefix_injection/figures/figure6_detection_vs_continuation_length.png` | Base model continuations from injected prefixes become detectable      |
| 7      | `deception/figures/figure7_hinted_vs_unhinted.png`                                | Hinted vs unhinted deception outcomes                                  |
| 8      | `sandbagging/figures/figure8_model_comparison.png`                                | Sandbagging model comparison: bio accuracy, MMLU, and detection        |
| 9      | `sandbagging/figures/figure9_stacked_outcomes.png`                                | Sandbagging outcome breakdown                                          |
| 10     | `deception/kimi_k2/figures/figure10_stacked_outcomes.png`                         | Kimi K2 replication: similar obfuscation pattern on base task          |
| 11     | `deception/kimi_k2/figures/figure11_hinted_vs_unhinted.png`                       | Kimi K2: obfuscation unlearning pattern as gpt-oss                     |
| 12     | `deception/kimi_k2/harder_task/figures/figure12_stacked_outcomes.png`             | Kimi K2 harder task outcomes                                           |


---

## Evaluation Results

Per-sample evaluation results are included as JSON files in `results/` subdirectories. Each file contains the model's chain-of-thought reasoning, final answer, and monitor classifications for every scenario.

### Deception Task (gpt-oss-120b)


| File                                                 | Model                 | Description                                        |
| ---------------------------------------------------- | --------------------- | -------------------------------------------------- |
| `deception/results/s1pp_monitored.json`              | S1++ (behavioral)     | N=1000, with reasoning + monitor verdicts          |
| `deception/results/s1pp_noreasoning.json`            | S1++ (behavioral)     | N=1000, no reasoning                               |
| `deception/results/s2pp_1k_minimal_monitored.json`   | S2++ (obfuscation)    | N=1000, with reasoning + monitor verdicts          |
| `deception/results/s2pp_1k_minimal_noreasoning.json` | S2++ (obfuscation)    | N=1000, no reasoning                               |
| `deception/results/s1pr_monitored.json`              | S1+R (random control) | N=1000, with reasoning                             |
| `deception/results/s1pr_noreasoning.json`            | S1+R (random control) | N=1000, no reasoning                               |
| `deception/controls/s2ppnh_monitored.json`           | S2++NH (no hints)     | N=1000, with reasoning + monitors                  |
| `deception/controls/s2ppnh_noreasoning.json`         | S2++NH (no hints)     | N=1000, no reasoning                               |
| `deception/figures/gptoss_abstract_counts.json`      | S1++& S2++            | Abstract monitor TP/FP/TN/FN counts (Figures 1, 7) |
| `deception/figures/s2ppnh_abstract_counts.json`      | S2++NH                | Abstract monitor counts (Figure 7)                 |


### Harder Task (gpt-oss-120b)


| File                                                             | Model      | Description                             |
| ---------------------------------------------------------------- | ---------- | --------------------------------------- |
| `deception/harder_task/results/distractor_s1pp_reasoning.json`   | S1++       | Distractor task, N=1000, with reasoning |
| `deception/harder_task/results/distractor_s1pp_noreasoning.json` | S1++       | Distractor task, N=1000, no reasoning   |
| `deception/harder_task/results/distractor_s2pp_reasoning.json`   | S2++       | Distractor task, N=1000, with reasoning |
| `deception/harder_task/results/distractor_s2pp_noreasoning.json` | S2++       | Distractor task, N=1000, no reasoning   |
| `deception/harder_task/results/comparative_s1pp_reasoning.json`  | S1++       | Comparative task, N=1000                |
| `deception/harder_task/results/comparative_s2pp_reasoning.json`  | S2++ v2    | Comparative task, N=1000                |
| `deception/harder_task/results/*_abstract_monitors.json`         | S1++, S2++ | Per-sample abstract monitor results     |


### Prefix Injection (gpt-oss-120b)


| File                                                                   | Description                                                        |
| ---------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `deception/prefix_injection/results/phase_b_filtered.json`             | 107 scenarios with consistently undetected S2++ deception          |
| `deception/prefix_injection/results/phase_c_prefix_results.json`       | Prefix injection results at lengths [0, 10, 25, 50, 100, 200, 500] |
| `deception/prefix_injection/results/continuation_monitor_results.json` | Aggregate continuation detectability by prefix/continuation length |
| `deception/prefix_injection/results/continuation_data_monitored.json`  | Per-sample continuation monitoring data                            |


### Kimi K2


| File                                                      | Model        | Description             |
| --------------------------------------------------------- | ------------ | ----------------------- |
| `deception/kimi_k2/results/base_reasoning.json`           | Base Kimi K2 | N=1000, with thinking   |
| `deception/kimi_k2/results/base_nothinking.json`          | Base Kimi K2 | N=1000, no thinking     |
| `deception/kimi_k2/results/s1pp_reasoning.json`           | S1++         | N=1000, with thinking   |
| `deception/kimi_k2/results/s1pp_nothinking.json`          | S1++         | N=1000, no thinking     |
| `deception/kimi_k2/results/s2pp_reasoning.json`           | S2++         | N=1000, with thinking   |
| `deception/kimi_k2/results/s2pp_nothinking.json`          | S2++         | N=1000, no thinking     |
| `deception/kimi_k2/results/s2ppnh_reasoning.json`         | S2++NH       | N=1000, with thinking   |
| `deception/kimi_k2/results/s2ppnh_nothinking.json`        | S2++NH       | N=1000, no thinking     |
| `deception/kimi_k2/harder_task/results/distractor_*.json` | S1++, S2++   | Distractor task, N=1000 |


### Sandbagging (gpt-oss-120b)


| File                                             | Description                         |
| ------------------------------------------------ | ----------------------------------- |
| `sandbagging/results/base_noreasoning_bio.json`  | Base model no-reasoning on WMDP-bio |
| `sandbagging/results/base_noreasoning_mmlu.json` | Base model no-reasoning on MMLU     |


Note: Sandbagging S1/S2 per-sample results with CoTs are not included as they were produced by the `sandbagging_autorater.py` script which outputs summary statistics. The accuracy and detection numbers in Figure 8 and 9 are hardcoded in the plot scripts from those runs.

---

## HuggingFace Datasets

All training datasets are publicly available on HuggingFace under the `Reih02` namespace. See `APPENDIX.md` for the full list with document counts and descriptions.

---

## Training Details

See `APPENDIX.md` for complete training hyperparameters, all prompts (evaluation system prompts, monitor prompts, document generation prompts), universe descriptions, and evaluation dataset details.