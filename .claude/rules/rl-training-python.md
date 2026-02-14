---
paths: python/**/*.py
---

# RL Training Python Code Guidelines

## Required Workflow

### When Writing or Modifying RL Training Python Code
1. **Load rule-rl-training-python skill** - understand Python RL training pipeline, pythonnet integration, PPO training, and ONNX export
2. **Make your code changes** - implement the requested functionality
3. **Test locally** - run the training script or test files to verify functionality
4. **Validate C# integration** - ensure pythonnet can load the C# DLL and call methods correctly

### When Reading RL Training Python Code
- **Load rule-rl-training-python skill** - understand Python training pipeline context
- **No special tools required** - read source files directly with the Read tool

## RL Training Python Specific Notes

- Reference `/home/user/ProtoCar/analysis/RL_TRAINING_PLAN.md` for architectural overview
- Python code uses pythonnet (clr) to interface with C# CarsProto.RLEnvironment.dll
- Training uses stable-baselines3 with PPO algorithm
- Must load `coreclr` BEFORE importing `clr` for pythonnet compatibility
- Always save both model AND normalization stats (`model.save()` + `env.save()`)
- Use ONNX opset version 14 for Microsoft.ML.OnnxRuntime compatibility
- Convert C# arrays manually using list comprehensions (pythonnet doesn't auto-convert)
- Use `.tolist()` when passing numpy arrays to C# methods
- Curriculum training progresses through scenario levels (0=static target, 5=with attacks)

## Python Environment Setup

**Required packages:**
- stable-baselines3==2.0.0
- gymnasium (replaces gym)
- pythonnet==3.0.1
- torch==2.0.0
- onnx==1.14.0

**DLL Location:**
- C# assembly: `CarsProto.RLEnvironment/bin/Debug/net8.0/CarsProto.RLEnvironment.dll`

## Before Creating New Scripts

**Read `python/CLAUDE.md` first** - Check for existing functionality before adding new scripts.

## Key Requirements

1. **Use shared utilities** - Import from `reward_optimizer.py` instead of duplicating
2. **Save reward params** - Models must include `reward_params.json` for reproducibility
3. **Rebuild DLL** - Run `dotnet build` after modifying RewardCalculator.cs
4. **Type hints** - Add to all new functions
5. **Update CLAUDE.md** - Document new scripts in appropriate category

## Critical Anti-Patterns

- ❌ Don't duplicate existing script functionality
- ❌ Don't forget to rebuild C# DLL when changing RewardCalculator.cs
- ❌ Don't skip saving reward_params.json with models
