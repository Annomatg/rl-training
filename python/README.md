# ProtoCar RL Training - Python Pipeline

Python training pipeline for ProtoCar vehicle AI using reinforcement learning (PPO).

## Prerequisites

- **Python 3.10+** (required for pythonnet compatibility)
- **.NET 8.0 SDK** (for C# environment compilation)
- **8GB+ RAM** (16GB recommended for training)
- **GPU** (optional, 10x speedup for training)

## Installation

### 1. Build C# Environment

First, ensure the C# RL environment is built:

```bash
cd /home/user/ProtoCar
dotnet build CarsProto.sln
```

This creates the required DLL at:
```
RLTraining/CarsProto.RLEnvironment/bin/Debug/net8.0/CarsProto.RLEnvironment.dll
```

### 2. Create Python Virtual Environment

```bash
cd RLTraining/python

# Create virtual environment
python3.10 -m venv venv

# Activate (Linux/Mac)
source venv/bin/activate

# Activate (Windows)
# venv\Scripts\activate
```

### 3. Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Key dependencies:**
- `stable-baselines3` - RL algorithms (PPO)
- `gymnasium` - Environment API
- `pythonnet` - .NET interop
- `torch` - Deep learning backend
- `tensorboard` - Training visualization

## Quick Start

### Test Environment

Test that the C# environment loads correctly:

```bash
python vehicle_env.py
```

Expected output:
```
Testing ProtoCarsVehicleEnv...
Observation space: Box(-1.0, 1.0, (9,), float32)
Action space: Box(-1.0, 1.0, (2,), float32)

Initial observation shape: (9,)
Initial observation: [0.0, 0.0, 0.0, ...]

Testing 5 random steps...
Step 1: reward=0.123, dist=45.67m, speed=2.34m/s
...
✓ Environment test successful!
```

### Configure Training

Training is configured via YAML files in `configs/`:

**training_config.yaml** - Environment and paths:
```yaml
paths:
  game_data_dir: "/home/user/ProtoCar"  # Project root
  model_dir: "models"
  log_dir: "logs"
  debug_images_dir: "debug_images"

vehicle:
  config_name: null  # or "DefaultVehicle" from VehicleConfig.csv

environment:
  seed: 42
  max_steps_per_episode: 1000
  num_parallel_envs: 8

training:
  total_timesteps: 200000
```

**ppo_config.yaml** - PPO hyperparameters:
```yaml
ppo:
  learning_rate: 0.0003
  n_steps: 2048
  batch_size: 64
  # ... other PPO settings
```

See `configs/README.md` for full configuration documentation.

### Train Agent (Phase 1)

Train a PPO agent with default configuration:

```bash
# Uses training_config.yaml + ppo_config.yaml automatically
python train.py
```

The script automatically:
- Loads both config files and merges them
- Sets working directory to `game_data_dir`
- Creates output directories
- Trains for configured timesteps

**Override settings via command line:**
```bash
python train.py --timesteps 500000 --seed 123
```

**Training progress:**
- Tensorboard logs: `logs/`
- Model checkpoints: `models/ppo_vehicle_XXXXX_steps.zip`
- Final model: `models/ppo_vehicle_final.zip`

### Monitor Training

Launch Tensorboard to visualize training:

```bash
tensorboard --logdir logs
```

Open browser to `http://localhost:6006`

**Key metrics to watch:**
- `rollout/ep_rew_mean` - Average episode reward (should increase)
- `train/value_loss` - Value function loss (should decrease)
- `eval/mean_reward` - Evaluation performance (unbiased metric)

### Test Trained Model

Evaluate a trained model:

```bash
# Basic testing
python train.py --test RLTraining/python/models/ppo_vehicle_final.zip

# With visualization (saves trajectory plots)
python train.py --test RLTraining/python/models/ppo_vehicle_final.zip --render
```

Test settings are configured in `training_config.yaml`:
```yaml
testing:
  test_episodes: 10
  render: false  # Set to true to save debug visualizations
```

Expected output:
```
Test Results
============================================================
Episodes: 20
Average reward: 85.32 ± 12.45
Average length: 432.5 steps
Success rate: 17/20 (85.0%)
============================================================
```

Debug images saved to: `debug_images/debug_episode*.png`

**Success criteria (Phase 1):**
- Success rate > 80% (target reached within 5m)
- Average reward > 80
- Convergence within 200K steps

## Training Phases

### Phase 1: Static Target (Current)

**Goal:** Learn to drive toward stationary target

**Environment:**
- Observation: 9-dim (vehicle state + target)
- Action: 2-dim (throttle, steer)
- Reward: Distance-based progress + target bonus

**Expected results:**
- Training: ~200K steps (2-5 hours on CPU)
- Success rate: 80-90%
- Speed: 10,000+ steps/sec (CustomPhysicsSimulator)

**Command:**
```bash
python train.py  # Uses training_config.yaml + ppo_config.yaml
```

### Phase 2: Obstacle Avoidance (Future)

Coming in Milestone 3:
- Add raycast sensors (16 rays)
- Add static enemies
- Collision penalties

### Phase 3: Dynamic Obstacles (Future)

Coming in Milestone 4:
- Moving enemies
- Enemy proximity sensors

## File Structure

```
RLTraining/python/
├── vehicle_env.py          # Gymnasium wrapper for C# environment
├── train.py                # PPO training script
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── configs/
│   ├── training_config.yaml  # Environment, paths, training settings
│   ├── ppo_config.yaml       # PPO hyperparameters
│   └── README.md             # Configuration documentation
├── logs/                   # Tensorboard logs (generated)
├── models/                 # Saved models (generated)
└── debug_images/           # Episode visualizations (generated)
```

## Configuration

Training is configured via two YAML files:

### training_config.yaml - Environment Settings

**Paths:**
- `game_data_dir`: Project root (where VehicleConfig.csv is)
- `model_dir`, `log_dir`, `debug_images_dir`: Output directories

**Vehicle:**
- `config_name`: Load vehicle from VehicleConfig.csv (e.g., "DefaultVehicle")

**Environment:**
- `num_parallel_envs`: 8 (faster training with more CPU cores)
- `normalize_observations`: true (improves training stability)

**Training:**
- `total_timesteps`: 200000 (adjust based on task complexity)
- `checkpoint_frequency`: 10000 (save model every N steps)

### ppo_config.yaml - Algorithm Hyperparameters

**Learning rate** (`learning_rate`):
- Default: 3e-4
- Higher = faster learning but less stable
- Lower = more stable but slower

**Batch size** (`batch_size`):
- Default: 64
- Larger = more stable gradients, requires more memory
- Must divide `n_steps` evenly

**Entropy coefficient** (`ent_coef`):
- Default: 0.0 (Phase 1, deterministic environment)
- Increase for stochastic environments (0.01-0.1)

See `configs/README.md` for complete configuration guide.

## Troubleshooting

### pythonnet import error

**Error:** `ImportError: No module named 'clr'`

**Solution:**
```bash
pip install --force-reinstall pythonnet==3.0.3
```

### DLL not found

**Error:** `FileNotFoundException: Could not load file or assembly 'CarsProto.RLEnvironment.dll'`

**Solution:**
1. Build C# project: `dotnet build CarsProto.sln`
2. Check DLL exists: `ls RLTraining/CarsProto.RLEnvironment/bin/Debug/net8.0/`
3. Verify path in `vehicle_env.py`

### Slow training

**Issue:** Training < 1000 steps/sec

**Solutions:**
- Use CPU-only torch: `pip install torch --index-url https://download.pytorch.org/whl/cpu`
- Reduce `n_steps` in config (2048 → 1024)
- Disable observation normalization: `--no-normalize`

### Out of memory

**Issue:** `RuntimeError: CUDA out of memory` or system RAM exhausted

**Solutions:**
- Reduce `batch_size` (64 → 32)
- Reduce `n_steps` (2048 → 1024)
- Close other applications

## Performance Benchmarks

**Expected training speed (CustomPhysicsSimulator):**

| Hardware | Steps/sec | 200K training time |
|----------|-----------|-------------------|
| CPU (8 cores) | 8,000-12,000 | 15-25 minutes |
| GPU (CUDA) | 15,000-25,000 | 8-15 minutes |

**Comparison to Godot physics:**
- CustomPhysicsSimulator: ~10,000 steps/sec
- GodotPhysicsSimulator: ~500 steps/sec
- **Speedup: 20x**

## Next Steps

After successful Phase 1 training:

1. **Export to ONNX** (for deployment):
   ```python
   # Coming in Phase 3
   ```

2. **Deploy in game** (Phase 3):
   - Create `RLModelInputProvider.cs`
   - Integrate with VehicleService
   - Test in Godot scene

3. **Advanced training** (Milestone 3+):
   - Add obstacle avoidance
   - Train with moving enemies
   - Enable drift and boost

## References

- [Stable Baselines3 Docs](https://stable-baselines3.readthedocs.io/)
- [PPO Paper](https://arxiv.org/abs/1707.06347)
- [pythonnet Docs](https://pythonnet.github.io/)
- ProtoCar RL Plan: `../analysis/RL_TRAINING_PLAN.md`
