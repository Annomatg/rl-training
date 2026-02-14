# Overnight Reward Optimization Guide

## Quick Start (Run Before Bed)

```bash
cd F:/Work/Godot/cars-proto/RLTraining/python

# Run 10 experiments overnight (recommended)
python run_batch_optimization.py --experiments 10

# Or run 20 experiments for more thorough search
python run_batch_optimization.py --experiments 20

# Or quick test with fewer training steps
python run_batch_optimization.py --experiments 15 --train-steps 500000
```

## Check Results (Next Morning)

```bash
# See best result in readable format
python show_best_result.py

# Or view all experiments
python show_results.py --all

# Or see plots
python show_results.py --plot
```

## How It Works

1. **Bayesian Optimization**: Intelligently searches parameter space
   - First 3 experiments: Random exploration
   - Later experiments: Guided by Gaussian Process model
   - Focuses search on promising parameter regions

2. **Automatic Saving**:
   - All experiments saved to `experiments.json`
   - Best parameters auto-generated to `RewardCalculator.cs`
   - Test results saved to `debug_images/test_results.json`

3. **No Manual Intervention**:
   - Runs completely automatically
   - Recovers from errors and continues
   - Progress tracked in terminal output

## Time Estimates

Training time varies significantly based on:
- Hardware (CPU speed, RAM)
- Number of parallel environments (12 by default)
- Training steps per experiment (default: 1M)

**Rule of thumb**: Plan experiments to run overnight or during off-hours to ensure completion.

## Expected Results

**Current Baseline**: 50% success rate (your best manual attempt)

**Optimization Progress**:
- Experiments 1-3: Exploration (may be worse than baseline)
- Experiments 4-10: Convergence (should approach or exceed baseline)
- Experiments 11-20: Fine-tuning (best results expected here)

**Target**: 60-80% success rate

## After Optimization

### 1. Review Results

```bash
python show_best_result.py
```

This shows:
- Best success rate achieved
- Optimal hyperparameters
- Ranking of all experiments

### 2. Deploy Best Parameters

The best parameters are **automatically written** to `RewardCalculator.cs`. Just build:

```bash
cd F:/Work/Godot/cars-proto
dotnet build
```

### 3. Test In-Game

The updated `RewardCalculator.cs` will be used for:
- Future training runs
- Deployed RL models (via RLModelInputProvider)

## Advanced Options

### Custom Training Steps

```bash
# Faster experiments (less accurate)
python run_batch_optimization.py --experiments 20 --train-steps 500000

# Longer training (more accurate)
python run_batch_optimization.py --experiments 10 --train-steps 2000000
```

### Custom Test Episodes

```bash
# Fewer test episodes (faster, less reliable)
python run_batch_optimization.py --experiments 15 --test-episodes 50

# More test episodes (slower, more reliable)
python run_batch_optimization.py --experiments 10 --test-episodes 200
```

### Resume After Interruption

If optimization is interrupted, just run again:

```bash
python run_batch_optimization.py --experiments 10
```

It will:
- Load previous experiments from `experiments.json`
- Continue Bayesian Optimization from where it left off
- Add new experiments to the database

## Monitoring Progress

### Terminal Output

The script prints:
- Current experiment number
- Suggested parameters
- Training/testing status
- Success rate for each experiment
- Progress bar

### Check While Running

```bash
# In another terminal
python show_best_result.py
```

This shows current best result without interrupting the optimization.

## Troubleshooting

### Script Stops

- Check terminal output for errors
- Review `experiments.json` to see completed experiments
- Re-run with same command to continue

### Low Success Rates

- All experiments < 20%: May need to adjust parameter ranges in `reward_config.json`
- Fluctuating results: Need more experiments for convergence
- No improvement: Try different optimization strategy (contact for help)

### Memory Issues

- Reduce `--train-steps` to 500000
- Reduce `num_parallel_envs` in `training_config.yaml` (default: 8)
- Close other applications

## Files Modified

- `experiments.json` - Experiment database (grows with each run)
- `RewardCalculator.cs` - Updated with best parameters
- `models/ppo_vehicle_final.zip` - Overwritten by each experiment
- `debug_images/*.png` - Test episode visualizations (100 images per experiment)

## Recommendations

**For Overnight Run**:
```bash
python run_batch_optimization.py --experiments 15
```

This balances:
- Thorough exploration (15 experiments)
- Reasonable time (~6-8 hours)
- Good chance of finding improvements

**For Weekend Run**:
```bash
python run_batch_optimization.py --experiments 30
```

More experiments = better optimization results!
