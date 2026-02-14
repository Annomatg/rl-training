# RL Training Refinement Workflow

## Overview

The refinement workflow allows you to take promising experiments and train them for longer periods to achieve better results. This is more efficient than training all experiments for maximum steps from the start.

## Features

### Experiment Lineage Tracking
- Each refined experiment tracks its parent via `parent_id`
- Refinement metadata stored in `refinement_config` (train_steps, original_train_steps, refinement_type)
- Backward compatible with existing experiments (optional fields)

### Two Refinement Methods

#### 1. Single Experiment Refinement (CLI)
Refine a specific experiment by ID:

```bash
# Refine experiment #5 with 1M training steps
python run_experiment.py --refine 5 --train-steps 1000000

# With more test episodes
python run_experiment.py --refine 5 --train-steps 1000000 --test-episodes 200
```

**What it does:**
1. Loads parameters from parent experiment #5
2. Trains new model with specified steps
3. Tests the model
4. Saves as new experiment with `parent_id: 5`
5. Tracks refinement metadata

**Output:**
```
Refining experiment #5...

Parent experiment #5:
  Success rate: 29.0%
  Avg reward: 35.99

Refining with 1,000,000 training steps (original: 200,000)

...training...

[SUCCESS] Saved as experiment #23
   [REFINEMENT] Parent experiment: #5
   Training steps: 1,000,000 (original: 200,000)
```

#### 2. Batch Refinement (Top N)
Refine multiple top-performing experiments:

```bash
# Refine top 10 experiments by combined score
python refine_top_experiments.py --top 10 --train-steps 1000000

# Sort by success rate instead of combined score
python refine_top_experiments.py --top 5 --sort-by success

# Sort by average reward
python refine_top_experiments.py --top 10 --sort-by reward
```

**What it does:**
1. Loads all experiments from history
2. Sorts by chosen metric (score/success/reward)
3. Selects top N experiments
4. Re-trains each with higher iteration count
5. Tracks parent_id and refinement_config for each

**Output shows:**
- Original vs refined results
- Improvement/degradation per experiment
- Best improvement overall
- Summary statistics

## Viewing Refinement Information

### Show Best Result (with refinement chain)
```bash
python show_best_result.py
```

If the best experiment is a refinement, it will display:
```
[REFINEMENT] This is a refined experiment
  Original: #5 (Success: 29.0%, Reward: 35.99)
  Improvement: +15.0% success, +20.50 reward
  Training: 1,000,000 steps (original: 200,000 steps)
  Type: extended_training
```

## Experiment JSON Schema

### Original Experiment
```json
{
  "id": 5,
  "timestamp": "2026-01-27T21:30:35.685891",
  "parameters": { /* reward params */ },
  "results": {
    "success_rate": 0.29,
    "avg_reward": 35.99,
    "avg_length": 332.5,
    "n_episodes": 100
  },
  "model_path": "models/20260127_212958/model.zip"
}
```

### Refined Experiment
```json
{
  "id": 23,
  "parent_id": 5,  // Links to original experiment
  "refinement_config": {
    "train_steps": 1000000,
    "original_train_steps": 200000,
    "refinement_type": "extended_training"
  },
  "timestamp": "2026-01-30T14:22:15.123456",
  "parameters": { /* same as parent */ },
  "results": {
    "success_rate": 0.44,  // Improved!
    "avg_reward": 56.49,
    "avg_length": 450.0,
    "n_episodes": 100
  },
  "model_path": "models/20260130_142215/model.zip"
}
```

## API Changes

### ExperimentTracker (reward_optimizer.py)

#### Updated Method
```python
tracker.add_experiment(
    params,
    results,
    model_path,
    parent_id=5,  # NEW: Optional parent experiment ID
    refinement_config={  # NEW: Optional refinement metadata
        'train_steps': 1000000,
        'original_train_steps': 200000,
        'refinement_type': 'extended_training'
    }
)
```

#### New Helper Methods
```python
# Get experiment by ID
exp = tracker.get_experiment_by_id(5)

# Get all refinements of an experiment
refinements = tracker.get_refinements(parent_id=5)
```

## Typical Workflow

### Phase 1: Broad Exploration (Quick Training)
```bash
# Run 20 experiments with 200k steps each (~4 hours)
python run_batch_optimization.py --experiments 20 --train-steps 200000
```

### Phase 2: Identify Top Performers
```bash
# View results
python show_best_result.py

# Or view all experiments
python show_experiments.py
```

### Phase 3: Refine Top Experiments (Extended Training)
```bash
# Refine top 5 with 1M steps each (~10 hours)
python refine_top_experiments.py --top 5 --train-steps 1000000
```

### Phase 4: Deploy Best Model
```bash
# Export to ONNX
python export_onnx.py models/BEST_MODEL/model.zip --output vehicle_policy.onnx
```

## Benefits

1. **Time Efficiency**: Quick exploration phase (200k steps) → Extended training only for promising configs
2. **Resource Optimization**: Don't waste compute on poor parameter combinations
3. **Experiment Tracking**: Full lineage from original → refined experiments
4. **Reproducibility**: Refinement metadata preserved in experiments.json
5. **Backward Compatible**: Existing experiments continue to work

## Testing

Run the test suite to verify refinement tracking:
```bash
python test_refinement_tracking.py
```

Tests:
- ✅ get_experiment_by_id()
- ✅ add_experiment() with parent_id and refinement_config
- ✅ get_refinements()
- ✅ experiments.json structure
- ✅ Backward compatibility

## Model Storage

All models (original and refined) are stored in the main `models/` folder:
```
models/
  20260127_212958/  # Original experiment #5
    model.zip
    vec_normalize.pkl
    reward_params.json
  20260130_142215/  # Refined experiment #23
    model.zip
    vec_normalize.pkl
    reward_params.json
```

No subfolders - all models at the same level with timestamped directories.
