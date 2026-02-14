# ProtoCar RL Training Configuration

This directory contains YAML configuration files for RL training. Configuration is split into two files for clean separation of concerns:

## Configuration Files

- **training_config.yaml** - Environment, paths, vehicle, training settings, testing
- **ppo_config.yaml** - PPO algorithm hyperparameters

The training script automatically loads and merges both files.

## Quick Start

```bash
# Uses training_config.yaml + ppo_config.yaml (automatic merge)
python train.py

# Override specific settings via command line
python train.py --timesteps 500000 --seed 123
```

## Configuration Sections

### training_config.yaml

1. **paths** - Directory configuration
   - `game_data_dir`: Project root where VehicleConfig.csv is located
   - `model_dir`: Save trained models
   - `log_dir`: TensorBoard logs
   - `debug_images_dir`: Debug visualizations

2. **vehicle** - Vehicle configuration
   - `config_name`: Load from VehicleConfig.csv (null for default)
   - `vehicle_type`: "Simple" or "VehicleService"

3. **environment** - Environment settings
   - `seed`: Random seed
   - `max_steps_per_episode`: Episode timeout
   - `num_parallel_envs`: Parallel environments (4-8 recommended)
   - `use_subproc`: SubprocVecEnv (true) or DummyVecEnv (false)
   - `normalize_observations` / `normalize_rewards`: Normalization settings

4. **training** - Training configuration
   - `total_timesteps`: Total training steps
   - `checkpoint_frequency`: Save frequency
   - `eval_frequency`: Evaluation frequency
   - `eval_episodes`: Episodes per evaluation

5. **tensorboard** - Visualization settings
   - `enabled`: Enable trajectory visualization
   - `log_frequency`: Log episode every N episodes

6. **testing** - Testing configuration
   - `test_episodes`: Episodes when testing
   - `render`: Save debug images

### ppo_config.yaml

PPO algorithm hyperparameters:
- `learning_rate`, `n_steps`, `batch_size`, `n_epochs`
- `gamma`, `gae_lambda`, `clip_range`
- `ent_coef`, `vf_coef`, `max_grad_norm`

## Priority Order

Configuration values are applied in this order (highest to lowest priority):

1. **Command-line arguments** - Explicitly provided args override everything
2. **Config file values** - Values from YAML config file
3. **Hardcoded defaults** - Built-in defaults in the script

**Note**: Currently, config file values override defaults. To override config with command line, pass explicit arguments.

## Examples

### Example 1: Quick Training with Defaults

```bash
# Uses training_config.yaml + ppo_config.yaml
python train.py
```

### Example 2: Custom Vehicle Training

Edit `training_config.yaml`:
```yaml
paths:
  game_data_dir: "/home/user/ProtoCar"
  model_dir: "experiments/default_vehicle"

vehicle:
  config_name: "DefaultVehicle"  # From VehicleConfig.csv

training:
  total_timesteps: 500000  # Longer training
```

### Example 3: Testing with Visualizations

Edit `training_config.yaml` testing section:
```yaml
testing:
  test_episodes: 20
  render: true  # Save trajectory plots
```

Run:
```bash
python train.py --test models/ppo_vehicle_final.zip
```

Images saved to `debug_images/debug_episode*.png`

### Example 4: Experiment with PPO Settings

Copy and modify PPO config:
```bash
cp configs/ppo_config.yaml configs/ppo_aggressive.yaml
```

Edit `ppo_aggressive.yaml`:
```yaml
ppo:
  learning_rate: 0.001  # Higher learning rate
  ent_coef: 0.01       # More exploration
```

Use it by placing in same directory (auto-loaded) or create custom training config.

### Example 5: Debugging Setup

```yaml
# debug_config.yaml
environment:
  num_parallel_envs: 1  # Single environment for debugging
  use_subproc: false    # No multiprocessing
  seed: 42

training:
  total_timesteps: 10000  # Short run for debugging

tensorboard:
  enabled: false  # Disable for faster debugging
```

Run:

```bash
python train.py --config debug_config.yaml
```

## Important: Game Data Directory

The `game_data_dir` setting is crucial for loading vehicle configurations:

```yaml
paths:
  # This is where VehicleConfig.csv is located
  game_data_dir: "/home/user/ProtoCar"
```

If you run the training script from the `RLTraining/python/` directory, you need to set this to your project root. If you run from the project root, you can leave it as `null`.

## Tips

1. **Start with default config** - Copy `ppo_config.yaml` and customize
2. **Use descriptive names** - Name configs after their purpose (e.g., `fast_vehicle_training.yaml`)
3. **Keep experiments organized** - Use different `model_dir` for each experiment
4. **Set game_data_dir** - Always set the correct project root path
5. **Use render for testing** - Enable `testing.render: true` to visualize model behavior

## Troubleshooting

**Problem**: "Vehicle config 'X' not found"
- **Solution**: Check that `game_data_dir` points to project root containing VehicleConfig.csv

**Problem**: Debug images not saving
- **Solution**: Check `debug_images_dir` path and `testing.render: true`

**Problem**: Config values not being used
- **Solution**: Verify config file path with `--config` argument, check YAML syntax

**Problem**: "Permission denied" creating directories
- **Solution**: Use absolute paths or ensure write permissions in config directories
