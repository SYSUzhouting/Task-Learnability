# TRAJVAL: Beyond Solvability: Task Learnability as a Static Prior for LLM RL Post-Training

This repository contains the implementation of TRAJVAL, built on top of [Trinity-RFT](https://github.com/modelscope/Trinity-RFT). For environment setup, please refer to the Trinity-RFT official README at `Trinity-RFT/README.md`.

---

## TRAJVAL Pipeline

### Step 1: Uniform Random Sampling to Obtain the Probe Dataset

Use the following scripts to sample a probe dataset $\mathcal{P}$ from the full training pool $\mathcal{D}$:

```
task-value/sampling_code/logic.py  # for the Logic domain (GURU dataset)
task-value/sampling_code/math.py   # for the Math domain (DAPO-Math dataset)
```

### Step 2: Train the Probe Model

Train the base model on the probe dataset via RL to obtain the probe checkpoint $\theta_{\text{probe}}$:

```shell
# Math domain
trinity run --config task-value/math_1.7b_probe-512.yaml

# Logic domain
trinity run --config task-value/logic_1.7b_probe-512.yaml
```

This produces probe model checkpoints at:
- `task-value/exp/qwen3-1.7b-run-dapo-probe` (Math)
- `task-value/exp/qwen3-1.7b-run-logic-probe` (Logic)

### Step 3: Annotate Training Data with Pass Rates

Run inference over the full pool using **both** the base model (early endpoint) and the probe model (late endpoint). In the config below, set `model.model_path` accordingly for each pass:

- **Early endpoint:** base model (e.g., `models/base_models/Qwen/Qwen3-1.7B`)
- **Late endpoint:** the probe checkpoint from Step 2

```shell
# Math domain
trinity run --config task-value/math_1.7b_probe-explora-only.yaml

# Logic domain
trinity run --config task-value/logic_1.7b_probe-explora-only.yaml
```

After each run, locate `experience.jsonl` from the output path in the corresponding YAML, then run:

```shell
python task-value/add_key/add_acc_to_parqurt_from_expbuffer.py
```

This appends the pass rate as a key into the training data parquet files.

### Step 4: Main RL Training

Base training configs:

```shell
# Math domain
trinity run --config task-value/math_1.7b_train.yaml

# Logic domain
trinity run --config task-value/logic_1.7b_train.yaml
```

---

## Data Selector Configurations

The `data_selector` field in the training YAML controls the task-selection strategy. Below are the configurations for all compared methods in the paper.

### Random (Baseline)

```yaml
data_selector:
  selector_type: random
```

### TRAJVAL (Standalone)

```yaml
data_selector:
  selector_type: traj_val_weighted
  kwargs:
    pre_key: "qwen3_1.7b_pass_rate"       # field name for base model pass rate in the dataset
    post_key: "qwen3_1.7b_post_pass_rate"  # field name for probe model pass rate in the dataset
    alpha: 0.3
    epsilon: 0.05
```

### BOTS

```yaml
data_processor:
  experience_pipeline:
    operators:
      - name: pass_rate_calculator

    data_selector:
      selector_type: difficulty_based
      feature_keys: ["qwen2.5_7b_pass_rate", "qwen3_30b_pass_rate"]
      kwargs:
        m: 16
        lamb: 0.1
        rho: 0.1
        target_reward: 0.5
        tau: 0.5
        do_sample: true
```

### BOTS + TRAJVAL

```yaml
data_processor:
  experience_pipeline:
    operators:
      - name: pass_rate_calculator

    data_selector:
      selector_type: trajval_weighted_difficulty_based
      feature_keys: ["qwen2.5_7b_pass_rate", "qwen3_30b_pass_rate"]
      kwargs:
        pre_key: "pre"   # field name for base model pass rate in the dataset
        post_key: "post"  # field name for probe model pass rate in the dataset
        alpha: 0.3
        epsilon: 0.05
        m: 16
        lamb: 0.1
        rho: 0.1
        target_reward: 0.5
        tau: 1
        do_sample: true
```

### GRESO

```yaml
data_processor:
  experience_pipeline:
    operators:
      - name: pass_rate_calculator

    data_selector:
      selector_type: greso
      seed: 42
      kwargs:
        p_easy: 0.5
        p_hard: 0.5
        target_zero_variance: 0.25
        delta_p: 0.01
        min_p: 0.05
        max_p: 0.95
```

### GRESO + TRAJVAL

```yaml
data_processor:
  experience_pipeline:
    operators:
      - name: pass_rate_calculator

    data_selector:
      selector_type: trajval_weighted_greso
      seed: 42
      kwargs:
        pre_key: "pre"   # field name for base model pass rate in the dataset
        post_key: "post"  # field name for probe model pass rate in the dataset
        alpha: 0.3
        epsilon: 0.05
        p_easy: 0.5
        p_hard: 0.5
        target_zero_variance: 0.25
        delta_p: 0.01
        min_p: 0.05
        max_p: 0.95
```
