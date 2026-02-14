"""
Debug script to investigate rotation/quaternion issues.
Prints raw quaternion values and yaw calculations.
"""
import numpy as np
import sys
from pathlib import Path

from vehicle_env import ProtoCarsVehicleEnv

# Create environment
print("Creating environment...")
env = ProtoCarsVehicleEnv(seed=42, max_steps=1000, vehicle_type="VehicleService", vehicle_config="DefaultVehicle")

# Run a few steps and print raw quaternion data from C#
obs, info = env.reset()

print("\n" + "="*80)
print("ROTATION DEBUG - Checking actual C# quaternion values")
print("="*80)

for step in range(20):
    # Get current state from C# (before action)
    csharp_state = env.env.GetCurrentState()  # Access C# environment directly

    # Extract rotation from state dict
    vehicle_rotation = csharp_state.get('vehicle_rotation', 0.0)  # This is Euler Y from C#
    vehicle_rotation_norm = vehicle_rotation / np.pi

    # Extract from observation (obs[3] is rotY normalized)
    obs_rotation_norm = obs[3]

    print(f"Step {step:2d}: C# Euler.Y={vehicle_rotation:7.4f}rad ({vehicle_rotation_norm:6.3f}), Obs[3]={obs_rotation_norm:6.3f}")

    # Take a left-turn action
    action = np.array([0.8, -1.0])  # Throttle forward, steer hard left
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        break

env.close()
