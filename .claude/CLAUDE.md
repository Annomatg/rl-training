# RL Training - Reinforcement Learning for ProtoCar

**Project**: RL Training Pipeline | **Framework**: .NET 8.0 + Python 3.x | **Solution**: `RLTraining.sln`

## Project Overview

Trains PPO-based reinforcement learning models for vehicle navigation using stable-baselines3 and a C# gym environment loaded via pythonnet.

## Project Structure

- `python/` - Python training scripts (train.py, batch optimization, experiment sets)
- `CarsProto.RLEnvironment/` - C# gym environment (VehicleGymEnv, sensors, rewards)
- `config/csv/` - Vehicle/enemy config CSVs (synced from game repo)
- `api/` - Database helpers
- `mcp_server/` - MCP server integration
- `models/` - Trained model outputs
- `prompts/` - AI prompt templates

## Dependencies

C# libraries consumed as NuGet packages from local feed (`F:\Work\Godot\nuget-local`):
- `CarsProto.Vehicle` - Vehicle physics
- `CarsProto.Infrastructure` - EventBus, DI, Logging, Math types
- `CarsProto.Shared` - Shared types and constants
- `CarsProto.Enemies` - Enemy AI

## Key Commands

- `dotnet build` - Build C# RLEnvironment
- `python python/train.py --timesteps 1000` - Quick training test
- `pytest python/` - Run Python tests

## Related Repos

- **Game**: `F:\Work\Godot\cars-proto` - Source of NuGet packages and CSV configs
- **Dashboard**: `F:\Work\Godot\rl-dashboard` - Web UI for managing experiments
