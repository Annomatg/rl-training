---
name: rl-training-architecture
description: Use when understanding RL training architecture, finding RL components, or identifying change impacts between C# game code and Python training code.
---

# RL Training Architecture

## When to Use

**Use when:**
- Understanding how C# game environment connects to Python training
- Finding which files contain RL components
- Determining change impact (e.g., "If I modify observation space, what breaks?")
- Locating connection points between training and deployment
- Planning RL-related changes across projects

**Don't use when:**
- Implementing C# RL code → `rl-training-csharp` skill
- Implementing Python training code → `rl-training-python` skill
- General project structure → `module-architecture` skill

## Architecture Overview

**3-Layer Pipeline:**
```
┌─────────────────────┐
│ Python Training     │  stable-baselines3 PPO
│ (RLTraining/python/)│  pythonnet → C# interop
└──────────┬──────────┘
           │ VehicleGymEnv API (Reset/Step)
┌──────────▼──────────┐
│ C# RL Environment   │  VehicleGymEnv, ObservationBuilder
│ (RLTraining/CarsProto│  ActionInterpreter, RewardCalculator
│  .RLEnvironment/)   │  CustomPhysicsSimulator (10K+ steps/sec)
└──────────┬──────────┘
           │ Uses Vehicle project physics
┌──────────▼──────────┐
│ Vehicle Project     │  VehicleService, IInputProvider
│ (Vehicle/)          │  Pure C# physics (no Godot)
└─────────────────────┘
           │ Deployed via IInputProvider
┌──────────▼──────────┐
│ Game Deployment     │  RLModelInputProvider (ONNX)
│ (Modules/Vehicles/) │  Godot integration
└─────────────────────┘
```

## Project Locations

**RLTraining/** - Training environment (excluded from game build)
- `CarsProto.RLEnvironment/` - C# training environment
- `python/` - Python training scripts

**Vehicle/** - Standalone physics project (no Godot)
- `Services/VehicleService.cs` - Pure C# physics simulation
- `Interfaces/IInputProvider.cs` - Input abstraction
- `Math/` - Vector3, Quaternion (Godot-free)

**Modules/Vehicles/** - Game integration (Godot)
- `InputProviders/RLModelInputProvider.cs` - ONNX inference deployment
- `InputProviders/GodotInputProvider.cs` - Player input (for comparison)

## Key Connection Points

### 1. C# Training Environment → Python

**File:** `RLTraining/CarsProto.RLEnvironment/VehicleGymEnv.cs`

**API Contract:**
```csharp
public float[] Reset();  // Returns initial observation
public (float[] obs, float reward, bool done, Dictionary<string, object> info) Step(float[] action);
```

**Python wrapper:** `RLTraining/python/vehicle_env.py`
- Uses pythonnet to load `CarsProto.RLEnvironment.dll`
- Wraps VehicleGymEnv in Gymnasium interface
- Converts C# arrays to numpy arrays

### 2. Python → ONNX Export

**Export script:** `RLTraining/python/export_onnx.py`
- Loads trained PPO model
- Exports policy network to `.onnx` file
- Used by RLModelInputProvider for deployment

### 3. ONNX → Game Deployment

**File:** `Modules/Vehicles/InputProviders/RLModelInputProvider.cs`
- Implements `IInputProvider` interface
- Loads `.onnx` model via Microsoft.ML.OnnxRuntime
- Converts Godot types → RL Math types → observation → action → VehicleInput
- Injected into VehicleService like any IInputProvider

## Change Impact Map

### Observation Space Changes

**C# Files to Update:**
1. `RLTraining/CarsProto.RLEnvironment/ObservationBuilder.cs` - Modify `OBSERVATION_SIZE` and `BuildObservation()`
2. `RLTraining/CarsProto.RLEnvironment/Sensors/*.cs` - Add/modify sensor implementations
3. `Modules/Vehicles/InputProviders/RLModelInputProvider.cs` - Update `BuildObservation()` if new data sources needed

**Python Files to Update:**
1. `RLTraining/python/vehicle_env.py` - Update `observation_space` shape
2. `RLTraining/python/export_onnx.py` - Update `dummy_input` size

**Impact:** Requires retraining model, cannot reuse existing checkpoints

### Action Space Changes

**C# Files to Update:**
1. `RLTraining/CarsProto.RLEnvironment/ActionInterpreter.cs` - Modify `ACTION_SIZE` and `Interpret()`
2. `Vehicle/Interfaces/IInputProvider.cs` - May need to extend `VehicleInput` struct

**Python Files to Update:**
1. `RLTraining/python/vehicle_env.py` - Update `action_space` shape

**Impact:** Requires retraining model, cannot reuse existing checkpoints

### Reward Function Changes

**C# Files to Update:**
1. `RLTraining/CarsProto.RLEnvironment/RewardCalculator.cs` - Modify `CalculateReward()`

**Python Files to Update:**
- None (reward logic is in C#)

**Impact:** Requires retraining, but can try transfer learning from existing checkpoint

### Training Scenario Changes

**C# Files to Update:**
1. `RLTraining/CarsProto.RLEnvironment/TrainingScenario.cs` - Modify scenario setup

**Python Files to Update:**
1. `RLTraining/python/train.py` - Update curriculum progression if needed

**Impact:** May benefit from curriculum training (transfer from simpler scenarios)

### Physics Changes

**C# Files to Update:**
1. `Vehicle/Services/VehicleService.cs` - Core physics logic
2. `RLTraining/CarsProto.RLEnvironment/CustomPhysicsSimulator.cs` - Fast training simulator (must match VehicleService)

**Impact:** May require fine-tuning existing model, test for sim-to-real gap

### Deployment Changes

**C# Files to Update:**
1. `Modules/Vehicles/InputProviders/RLModelInputProvider.cs` - Inference logic
2. May need new `.onnx` model file

**Python Files to Update:**
1. `RLTraining/python/export_onnx.py` - Export configuration

**Impact:** No retraining needed if only deployment code changed

## Critical File Locations

**C# Training Environment:**
- `RLTraining/CarsProto.RLEnvironment/VehicleGymEnv.cs` - Main environment API
- `RLTraining/CarsProto.RLEnvironment/ObservationBuilder.cs` - Observation space (currently 9D)
- `RLTraining/CarsProto.RLEnvironment/ActionInterpreter.cs` - Action space (3D continuous)
- `RLTraining/CarsProto.RLEnvironment/RewardCalculator.cs` - Reward function
- `RLTraining/CarsProto.RLEnvironment/TrainingScenario.cs` - Scenario management
- `RLTraining/CarsProto.RLEnvironment/CustomPhysicsSimulator.cs` - Fast physics (10K+ steps/sec)
- `RLTraining/CarsProto.RLEnvironment/Sensors/*.cs` - Individual sensors

**Python Training:**
- `RLTraining/python/train.py` - Main training script (PPO)
- `RLTraining/python/vehicle_env.py` - Gymnasium wrapper
- `RLTraining/python/export_onnx.py` - Model export to ONNX

**Vehicle Physics (Shared):**
- `Vehicle/Services/VehicleService.cs` - Core physics simulation
- `Vehicle/Interfaces/IInputProvider.cs` - Input abstraction
- `Vehicle/Math/*.cs` - Vector3, Quaternion, Basis (Godot-free)

**Game Deployment:**
- `Modules/Vehicles/InputProviders/RLModelInputProvider.cs` - ONNX inference
- `Modules/Vehicles/InputProviders/GodotInputProvider.cs` - Player input (reference)

**Documentation:**
- `/home/user/ProtoCar/analysis/RL_TRAINING_PLAN.md` - Complete architecture plan
- `/home/user/ProtoCar/RLTraining/PHASE3_DEPLOYMENT.md` - Deployment guide

## Related Skills

- `.claude/skills/rl-training-csharp/SKILL.md` - C# implementation patterns
- `.claude/skills/rl-training-python/SKILL.md` - Python training patterns
- `.claude/skills/module-architecture/SKILL.md` - General project structure
- `.claude/skills/event-discovery/SKILL.md` - Finding RL-related events
- `.claude/skills/coding-conventions/SKILL.md` - C# naming conventions
