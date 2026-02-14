---
paths: CarsProto.RLEnvironment/**/*.cs
---

# RL Training C# Code Guidelines

## Required Workflow

### When Writing or Modifying RL Training C# Code
1. **Load rule-rl-training-csharp skill** - understand RL training patterns, observation space, reward functions, and VehicleGymEnv API
2. **Load rule-coding-conventions skill** - apply ProtoCar naming patterns and project structure
3. **Make your code changes** - implement the requested functionality
4. **Run build-engineer agent** (Task tool, subagent_type=build-engineer):
   - Validates build and tests
   - Attempts to fix any build/test errors
   - Reports validation results
5. **Run pre-commit-validator agent** (Task tool, subagent_type=pre-commit-validator):
   - Final build and test validation
   - Creates commit only when everything passes
   - Runs final test suite

### When Reading RL Training Code
- **Load rule-rl-training-csharp skill** - understand RL training architectural context
- **No agents required** - read source files directly with the Read tool

## RL Training Specific Notes

- Reference `/home/user/ProtoCar/analysis/RL_TRAINING_PLAN.md` for architectural overview
- RL training code uses CustomPhysicsSimulator for fast training (10,000+ steps/sec)
- Observation space is 51 dimensions with velocity-adaptive segments
- Action space is 3D continuous (Throttle, Steer, Brake)
- Integrates with Vehicles module via IInputProvider interface
- Uses EventBus for training feedback (RLEpisodeCompleteEvent, RLEpisodeResetEvent)
