# RL Reward Function Optimization System

Autonomous system for finding optimal reward function parameters using Bayesian Optimization.

## Overview

This system automatically:
1. **Suggests** reward parameters using Bayesian Optimization
2. **Generates** C# RewardCalculator.cs with new parameters
3. **Builds** the C# project
4. **Trains** a model (configurable steps, default 1000k)
5. **Tests** the model (configurable episodes, default 100)
6. **Analyzes** results including trajectory data
7. **Tracks** all experiments in a database
8. **Repeats** until target performance achieved

## Quick Start

### Prerequisites

Install required Python packages:
```bash
pip install scikit-optimize numpy stable-baselines3 gymnasium torch
```

### Option 1: Run Single Experiment

**With Bayesian-suggested parameters:**
```bash
cd RLTraining/python
python run_experiment.py --suggest
```

**With custom parameters:**
```bash
# Edit reward_config.json or create custom params file
python run_experiment.py --params my_params.json
```

**With default parameters:**
```bash
python run_experiment.py
```

### Option 2: Use Claude Code Agent (Recommended for Autonomous Optimization)

Ask Claude Code to run the rl-reward-optimizer agent:

```
@claude Please run the rl-reward-optimizer agent to find the best reward parameters.
Target success rate: 80% or better. Baseline is 50%.
```

The agent will autonomously:
- Run multiple experiments with different parameters
- Use Bayesian Optimization to intelligently search the parameter space
- Track all results and identify the best model
- Stop when target achieved or max iterations reached

## File Structure

```
RLTraining/python/
├── reward_config.json          # Parameter definitions and search ranges
├── experiments.json            # Database of all experiments
├── reward_optimizer.py         # Core optimization library
├── run_experiment.py          # Single experiment runner
├── train.py                   # Modified to output JSON results
├── debug_images/              # Trajectory visualizations and results
│   ├── test_results.json      # Latest test results with trajectories
│   └── debug_episode*.png     # Episode visualizations
└── models/                    # Trained models
    ├── ppo_vehicle_final.zip  # Latest model
    └── ppo_vehicle_*.zip      # Checkpoints

RLTraining/CarsProto.RLEnvironment/
└── RewardCalculator.cs        # AUTO-GENERATED - Do not edit manually!
```

## Reward Parameters

### Core Parameters (Always Active)

| Parameter | Current | Range | Description |
|-----------|---------|-------|-------------|
| `progress_weight` | 1.0 | [0.1, 5.0] | Multiplier for distance progress reward |
| `speed_bonus_factor` | 0.01 | [0.0, 0.1] | Additional reward for speed |
| `alignment_threshold` | 0.8 | [0.5, 0.95] | Min alignment to get alignment bonus |
| `alignment_bonus_weight` | 0.2 | [0.0, 1.0] | Reward for facing toward target |
| `success_distance` | 1.5 | [1.0, 5.0] | Distance threshold for success (meters) |
| `success_reward` | 50.0 | [10.0, 200.0] | Reward for reaching target |
| `timeout_penalty` | -10.0 | [-50.0, 0.0] | Penalty for episode timeout |

### Optional Parameters (Disabled by Default)

| Parameter | Description | Enable By |
|-----------|-------------|-----------|
| `negative_progress_penalty` | Penalty for moving away | Set > 0.0 |
| `low_speed_penalty` | Penalty for going too slow | Set > 0.0 with `low_speed_threshold` |
| `no_progress_penalty` | Penalty for making no progress | Set > 0.0 with `no_progress_threshold` |

Edit `reward_config.json` to modify ranges or initial values.

## Understanding Results

### Test Results JSON Structure

```json
{
  "success_rate": 0.55,
  "avg_reward": 45.32,
  "success_count": 55,
  "n_episodes": 100,
  "episodes": [
    {
      "episode": 1,
      "reward": 48.5,
      "length": 245,
      "final_distance": 3.2,
      "success": true,
      "trajectory": {
        "positions": [...],
        "velocities": [...],
        "actions": [...],
        "rewards": [...]
      }
    }
  ]
}
```

### Trajectory Analysis

When `success_rate` is low, analyze trajectory patterns:

**Stuck Pattern** (vehicle not moving):
- Symptom: Flat progress in later timesteps
- Fix: Increase `alignment_bonus_weight` or decrease `speed_bonus_factor`

**Circling Pattern** (vehicle circles target):
- Symptom: High alignment variance near target
- Fix: Increase `success_distance` or reduce `alignment_threshold`

**Overshoot Pattern** (vehicle passes target):
- Symptom: Distance decreases then increases
- Fix: Reduce `speed_bonus_factor` or increase `timeout_penalty`

## Experiment Database

All experiments saved to `experiments.json`:

```json
{
  "experiment_history": [
    {
      "id": 1,
      "timestamp": "2024-01-15T10:30:00",
      "parameters": {...},
      "results": {
        "success_rate": 0.55,
        "avg_reward": 45.32,
        ...
      },
      "model_path": "models/ppo_vehicle_final.zip"
    }
  ],
  "best_experiment": {...}
}
```

### Query Best Model

```python
from reward_optimizer import ExperimentTracker

tracker = ExperimentTracker()
best = tracker.get_best()

print(f"Best success rate: {best['results']['success_rate']:.1%}")
print(f"Model: {best['model_path']}")
print("Parameters:")
for name, value in best['parameters'].items():
    print(f"  {name}: {value:.4f}")
```

## Bayesian Optimization

The system uses Gaussian Process-based Bayesian Optimization:
- **Intelligent search**: Balances exploration (trying new areas) and exploitation (refining good areas)
- **Sample efficient**: Finds good solutions with fewer experiments than grid/random search
- **Uncertainty-aware**: Focuses on promising but uncertain parameter regions

**How it works:**
1. First 3 experiments use random sampling (exploration)
2. Subsequent experiments suggested by Gaussian Process model
3. Model predicts success rate and uncertainty for all parameter combinations
4. Next parameters chosen to maximize expected improvement

**Fallback:** If scikit-optimize not installed, uses random search.

## Performance Tips

### Training Time
Training time varies based on hardware and configuration:
- More parallel environments = faster training (requires more CPU cores)
- Higher training steps = longer per experiment but potentially better results
- Test episodes add overhead but provide reliable metrics

### Speed Up Training
Edit `configs/training_config.yaml`:
- Increase `num_parallel_envs` (8 → 16) if you have CPU cores
- Reduce test episodes for faster iteration (100 → 50)
- Use fewer training steps for initial exploration (1000k → 500k)

### GPU Usage
- Training uses GPU if available (CUDA)
- Check GPU usage: `nvidia-smi` (Linux/Windows) or Activity Monitor (Mac)

## Troubleshooting

### Build Fails
```bash
cd RLTraining/CarsProto.RLEnvironment
dotnet build
# Check for C# syntax errors in generated code
```

### Training Crashes (Out of Memory)
Edit `configs/training_config.yaml`:
```yaml
environment:
  num_parallel_envs: 4  # Reduce from 8
```

### Low Success Rate (<30%)
- Check reward balance: positive rewards should outweigh negative
- Try increasing `success_distance` (1.5 → 3.0) to make task easier
- Check trajectory visualizations in `debug_images/`

### Bayesian Optimization Not Improving
- After ~10 experiments, if no improvement, may have hit local optimum
- Try resetting and exploring different parameter ranges
- Check if training is converging (look at tensorboard logs)

## Advanced Usage

### Custom Optimization Strategy

Create your own parameter suggestion logic:

```python
from reward_optimizer import ExperimentTracker, RewardCodeGenerator

tracker = ExperimentTracker()

# Your custom logic to choose parameters
params = {
    "progress_weight": 2.0,
    "success_reward": 100.0,
    # ... other params
}

# Generate and run experiment
generator = RewardCodeGenerator()
generator.generate_reward_calculator(
    params,
    "../CarsProto.RLEnvironment/RewardCalculator.cs"
)

# ... build, train, test ...

# Save results
tracker.add_experiment(params, results, model_path)
```

### Curriculum Learning Integration

Start with easier task (larger `success_distance`), then progressively make harder:

```python
# Experiment 1: Easy (5m threshold)
params = {..., "success_distance": 5.0}
# Train and test

# Experiment 2: Medium (3m threshold)
params = {..., "success_distance": 3.0}
# Load previous best model, continue training

# Experiment 3: Hard (1.5m threshold)
params = {..., "success_distance": 1.5}
# Load previous best model, continue training
```

### Parallel Experiments

Run multiple parameter combinations in parallel (requires multiple GPUs):

```bash
# Terminal 1
python run_experiment.py --suggest --no-save > exp1.log &

# Terminal 2
python run_experiment.py --suggest --no-save > exp2.log &

# Manually review and save best to database
```

## Next Steps

After finding optimal reward parameters:

1. **Deploy to game**: Copy best model to game assets, use RLModelInputProvider
2. **Try harder scenarios**: Enable obstacles, moving targets, enemies
3. **Fine-tune**: Small parameter adjustments around best values
4. **Curriculum training**: Progressive difficulty with transfer learning

## References

- [Bayesian Optimization](https://en.wikipedia.org/wiki/Bayesian_optimization)
- [Reward Shaping for RL](https://gibberblot.github.io/rl-notes/single-agent/reward-shaping.html)
- [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)
- [scikit-optimize](https://scikit-optimize.github.io/stable/)
