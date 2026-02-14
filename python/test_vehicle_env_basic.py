"""
Basic test of vehicle environment without gymnasium dependencies.
Tests reset() and step() functionality directly via C# VehicleGymEnv.
"""
import os
import sys
from pathlib import Path
import numpy as np

# Import path configuration
from path_utils import PathConfig

# Set .NET runtime configuration
os.environ["DOTNET_ROLL_FORWARD"] = "LatestMajor"

# Import pythonnet and configure for .NET Core
try:
    import pythonnet
    pythonnet.load("coreclr")
    import clr
    print("✓ pythonnet configured for .NET Core")
except ImportError as e:
    print(f"✗ ERROR: pythonnet not found: {e}")
    sys.exit(1)

# Get DLL path from PathConfig
paths = PathConfig.get_instance()
dll_path = paths.dll_dir
sys.path.append(str(dll_path))

# Load assembly and import types
try:
    clr.AddReference(str(paths.rl_environment_dll))
    from CarsProto.RLEnvironment import VehicleGymEnv
    print("✓ Loaded VehicleGymEnv from CarsProto.RLEnvironment")
except Exception as e:
    print(f"✗ ERROR: Failed to load assembly: {e}")
    sys.exit(1)

print("\n=== Testing Vehicle Environment ===")

# Create environment
print("\n1. Creating environment...")
try:
    env = VehicleGymEnv(seed=42, max_steps=100)
    obs_size = env.GetObservationSize()
    action_size = env.GetActionSize()
    print(f"✓ Environment created (obs_size={obs_size}, action_size={action_size})")
except Exception as e:
    print(f"✗ ERROR: Failed to create environment: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test reset
print("\n2. Testing reset()...")
try:
    obs_csharp = env.Reset()
    obs = np.array([obs_csharp[i] for i in range(len(obs_csharp))], dtype=np.float32)
    print(f"✓ Reset successful, observation shape: {obs.shape}")
    print(f"  Initial observation: {obs}")
except Exception as e:
    print(f"✗ ERROR: Failed to reset: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test a few steps
print("\n3. Testing step()...")
try:
    for i in range(5):
        # Create action: [throttle, steer]
        action_np = np.array([0.5, 0.0], dtype=np.float32)  # Throttle forward, no steering

        # Convert to Python list for pythonnet (numpy arrays don't auto-convert to C# arrays)
        action = action_np.tolist()

        # Execute step
        result = env.Step(action)

        # Unpack result tuple (obs, reward, done, info)
        # Note: C# ValueTuple in pythonnet uses Item1, Item2, Item3, Item4 properties
        obs_csharp = result.Item1
        reward = float(result.Item2)
        done = bool(result.Item3)
        info_dict = result.Item4

        # Convert observation
        obs = np.array([obs_csharp[i] for i in range(len(obs_csharp))], dtype=np.float32)

        # Extract info
        step_count = int(info_dict["step_count"])
        target_distance = float(info_dict["target_distance"])
        vehicle_speed = float(info_dict["vehicle_speed"])

        print(f"  Step {i+1}: reward={reward:6.3f}, dist={target_distance:5.2f}m, speed={vehicle_speed:5.2f}m/s, done={done}")

        if done:
            print("  Episode ended")
            break

    print("✓ Step test successful")
except Exception as e:
    print(f"✗ ERROR: Failed during step: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n🎉 All tests passed!")
print("\nArchitecture validation:")
print("  ✓ pythonnet loads RLEnvironment without Godot dependencies")
print("  ✓ VehicleGymEnv instantiates correctly")
print("  ✓ Reset() returns valid observations")
print("  ✓ Step() executes actions and returns rewards")
print("\nReady for RL training!")
