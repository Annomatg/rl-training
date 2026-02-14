---
name: rl-training-python
description: Use when working with Python RL training scripts. Covers pythonnet setup, stable-baselines3 PPO training, automated reward optimization, and model organization.
---

# RL Training Python Pipeline

## When to Use

**Use when:**
- Modifying Python training scripts (train.py, vehicle_env.py, reward_optimizer.py)
- Running automated batch optimization (run_batch_optimization.py)
- Setting up pythonnet for C# interop
- Configuring PPO hyperparameters or reward parameters
- Exporting models to ONNX format
- Debugging DLL loading or .NET compatibility issues

**Don't use when:**
- C# environment code → `rl-training-csharp` skill
- General Python → standard Python resources
- EventBus integration → `event-patterns` skill

## Quick Reference

**Location:** `RLTraining/python/`
**Key Files:**
- `train.py` - Main training script
- `run_batch_optimization.py` - Automated reward optimization (overnight runs)
- `reward_optimizer.py` - Bayesian optimization, code generation
- `show_best_result.py` - View optimization results
- `vehicle_env.py` - Gymnasium wrapper
- `configs/training_config.yaml` - Training settings
- `configs/ppo_config.yaml` - PPO hyperparameters
- `reward_config.json` - Reward parameter ranges

**Framework:** stable-baselines3 (PPO)
**Interop:** pythonnet 3.0.3 (.NET 8 CoreCLR)

## Model Organization

**Timestamped subfolders** (prevents overwrites):
```
models/
  20250127_153045/
    model.zip               # Trained model
    vec_normalize.pkl       # Normalization stats
  20250127_154210/
    model.zip
    vec_normalize.pkl
  latest.zip                # Symlink to most recent
  vec_normalize.pkl         # Latest normalization
```

## Automated Batch Optimization

**Overnight run:**
```bash
python run_batch_optimization.py --experiments 20
```

**Check results:**
```bash
python show_best_result.py
```

**System:**
- Generates `RewardCalculator.cs` with suggested parameters
- Builds C# project (`dotnet build`)
- Trains model (1M steps default)
- Tests model (100 episodes default)
- Saves results to `experiments.json`
- Uses Bayesian Optimization (learns from previous experiments)
- Automatically updates `RewardCalculator.cs` with best parameters at end

**Key files:**
- `experiments.json` - All experiment history and best parameters
- `reward_config.json` - Parameter search ranges
- `models/YYYYMMDD_HHMMSS/model.zip` - Unique model per experiment

## Pattern 1: pythonnet Setup

```python
# Set .NET runtime BEFORE importing clr
os.environ["DOTNET_ROLL_FORWARD"] = "LatestMajor"
import pythonnet
pythonnet.load("coreclr")  # Must load BEFORE clr import
import clr

# Load C# assemblies
dll_path = Path(__file__).resolve().parent.parent / "CarsProto.RLEnvironment" / "bin" / "Debug" / "net8.0"
sys.path.append(str(dll_path))
clr.AddReference(str(dll_path / "CarsProto.RLEnvironment.dll"))

from CarsProto.RLEnvironment import VehicleGymEnv
```

## Pattern 2: Gymnasium Wrapper

```python
class ProtoCarsVehicleEnv(gym.Env):
    def __init__(self, seed=42, max_steps=1000):
        self.env = VehicleGymEnv(seed, max_steps)
        obs_size = self.env.GetObservationSize()
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(obs_size,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        obs_csharp = self.env.Reset()
        return np.array([obs_csharp[i] for i in range(len(obs_csharp))], dtype=np.float32), {}

    def step(self, action):
        result = self.env.Step(action.tolist())  # pythonnet needs list
        obs = np.array([result.Item1[i] for i in range(len(result.Item1))], dtype=np.float32)
        return obs, float(result.Item2), bool(result.Item3), False, result.Item4
```

**Key:** C# ValueTuple uses `Item1`, `Item2`, `Item3`, `Item4`

## Pattern 3: Manual Training

```bash
# Single training run
python train.py --timesteps 1000000 --config configs/training_config.yaml

# Creates: models/20250127_153045/model.zip
# Also:    models/latest.zip (latest model)
```

## Pattern 4: Reward Optimization Workflow

**1. Configure parameter ranges** (`reward_config.json`):
```json
{
  "parameters": {
    "progress_weight": {"value": 1.5, "range": [0.5, 3.0]},
    "success_distance": {"value": 1.5, "range": [1.0, 2.0]}
  }
}
```

**2. Run batch optimization:**
```bash
python run_batch_optimization.py --experiments 15
```

**3. Check results:**
```bash
python show_best_result.py
```

**4. Deploy best parameters:**
```bash
# Best parameters already in RewardCalculator.cs
dotnet build
```

**Bayesian Optimization:**
- First 3 experiments: Random exploration
- Remaining experiments: Guided by Gaussian Process
- Filters experiments outside current parameter bounds
- Learns from valid experiments only

## Pattern 5: ONNX Export

```python
model = PPO.load("models/20250127_153045/model")
dummy_input = torch.randn(1, 9)

torch.onnx.export(
    model.policy.mlp_extractor, dummy_input, "vehicle_policy.onnx",
    opset_version=14, input_names=['observation'], output_names=['action']
)
```

## Critical Rules

1. **pythonnet runtime**: Load `coreclr` BEFORE `import clr`
2. **NumPy conversion**: Convert C# arrays manually (`[arr[i] for i in range(len(arr))]`)
3. **Action conversion**: Use `.tolist()` for numpy arrays
4. **VecNormalize**: Save normalization stats with model (`env.save()`)
5. **Model paths**: Use timestamped subfolders, not hardcoded names
6. **ONNX opset**: Version 14 for Microsoft.ML.OnnxRuntime compatibility
7. **Reward optimization**: Optimize for success rate, not average reward
8. **Windows encoding**: No Unicode symbols in strings (use [WARNING], [ERROR], [SUCCESS], [INFO] instead of ⚠ ✓ ✗)

## Common Mistakes

| ❌ Wrong | ✅ Correct |
|---------|-----------|
| `import clr` then `pythonnet.load()` | Load runtime BEFORE `import clr` |
| `step(action)` (numpy array) | `step(action.tolist())` |
| Access `result[0]` | Access `result.Item1` (ValueTuple) |
| Save model, forget normalization | `model.save()` + `env.save()` |
| Hardcoded model path | Use timestamped subfolders |
| Optimize for avg reward | Optimize for success rate |
| Same params = same results | RL training is stochastic, results vary |
| `print("⚠ Warning")` | `print("[WARNING] Message")` (Windows cp1252) |

## Training Variability

**Same reward parameters ≠ Same model performance**

Training randomness:
- Random weight initialization
- Random exploration during training
- Random environment scenarios
- Different local optima

**Solution:** Train multiple times, keep best model (automated in batch optimization)

## Hyperparameter Reference

**PPO defaults** (`configs/ppo_config.yaml`):
- `learning_rate`: 3e-4
- `n_steps`: 2048
- `batch_size`: 64
- `n_epochs`: 10
- `gamma`: 0.99
- `gae_lambda`: 0.95

**Training config** (`configs/training_config.yaml`):
- `total_timesteps`: 1000000 (1M for optimization)
- `checkpoint_frequency`: 50000
- `num_parallel_envs`: 8
- `max_steps_per_episode`: 1000

## Reward Optimization Notes

**Success Rate vs Average Reward:**
- High success + low reward = Efficient (reaches target quickly)
- Low success + high reward = Inefficient (accumulates points but fails)
- Optimize for SUCCESS RATE (task completion), not reward accumulation

**Parameter Filtering:**
- Bayesian Optimizer filters experiments outside current bounds
- Old experiments with incompatible parameters are ignored
- System displays: "Using X/Y experiments (filtered Z outside bounds)"

## File Structure

```
RLTraining/python/
  train.py                          # Main training
  run_batch_optimization.py         # Automated optimization
  reward_optimizer.py               # Bayesian optimization + code gen
  show_best_result.py               # Results viewer
  run_experiment.py                 # Single experiment runner
  vehicle_env.py                    # Gymnasium wrapper
  configs/
    training_config.yaml            # Training settings
    ppo_config.yaml                 # PPO hyperparameters
  reward_config.json                # Reward parameter ranges
  experiments.json                  # Experiment history (auto-generated)
  models/                           # Timestamped model folders
  debug_images/                     # Test visualizations
```

## Related Files

- `RLTraining/CarsProto.RLEnvironment/RewardCalculator.cs` - Auto-generated reward function
- `RLTraining/CarsProto.RLEnvironment/VehicleGymEnv.cs` - C# environment
- `.claude/skills/rl-training-csharp/SKILL.md` - C# environment skill
- `OVERNIGHT_OPTIMIZATION.md` - Complete overnight optimization guide
