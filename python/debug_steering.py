"""
Debug script to investigate steering behavior.
Prints raw RL actions and checks if steering is actually maxed out.

Usage:
    python debug_steering.py                           # Use latest model
    python debug_steering.py models/best_model         # Specify model path
    python debug_steering.py models/20251229_002020/model  # Specific timestamped model
"""
import numpy as np
import sys
from pathlib import Path
from stable_baselines3 import PPO
from vehicle_env import ProtoCarsVehicleEnv
from path_utils import PathConfig

# Get path configuration
paths = PathConfig.get_instance()
script_dir = paths.python_dir

if len(sys.argv) > 1:
    # User provided model path
    model_path = sys.argv[1]
    # If relative path, make it relative to script directory
    if not Path(model_path).is_absolute():
        model_path = script_dir / model_path
else:
    # Default to latest model
    model_path = script_dir / "models" / "latest"

print(f"Loading model: {model_path}")

# Load model
model = PPO.load(model_path)

# Create environment
env = ProtoCarsVehicleEnv(seed=42, max_steps=1000, vehicle_type="VehicleService", vehicle_config="DefaultVehicle")

# Run one episode with detailed action logging
obs, info = env.reset()
done = False
step = 0

print("\n" + "="*80)
print("STEERING DEBUG - All 1000 steps")
print("="*80)
print("Observation space: velX, velY, velZ, rotY, speed, angularVel, distNorm, angleToTarget, heightDiff")
print(f"{'Step':<6} {'Throttle':<10} {'Steer':<10} {'Speed':<10} {'Dist':<10} {'RotY':<10} {'TargetAngle':<12}")
print("-"*80)

steering_values = []
throttle_values = []
rotation_values = []
target_angle_values = []

while not done and step < 1000:
    # Get action from model
    action, _states = model.predict(obs, deterministic=True)

    # Extract observation values
    # obs[3] = rotY (vehicle's Y rotation in radians)
    # obs[7] = angleToTarget (angle to target in radians, normalized)
    rot_y = obs[3] if len(obs) > 3 else 0.0
    angle_to_target = obs[7] if len(obs) > 7 else 0.0

    # Print raw action values
    throttle = action[0]
    steer = action[1]
    steering_values.append(steer)
    throttle_values.append(throttle)
    rotation_values.append(rot_y)
    target_angle_values.append(angle_to_target)

    # Step environment
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

    # Print values
    speed = info.get('vehicle_speed', 0.0)
    distance = info.get('target_distance', 0.0)
    print(f"{step:<6} {throttle:<10.4f} {steer:<10.4f} {speed:<10.2f} {distance:<10.2f} {rot_y:<10.4f} {angle_to_target:<12.4f}")

    step += 1

env.close()

# Statistics
print("\n" + "="*80)
print("STATISTICS")
print("="*80)
print(f"Throttle    - Min: {np.min(throttle_values):.4f}, Max: {np.max(throttle_values):.4f}, Mean: {np.mean(throttle_values):.4f}")
print(f"Steering    - Min: {np.min(steering_values):.4f}, Max: {np.max(steering_values):.4f}, Mean: {np.mean(steering_values):.4f}, Std: {np.std(steering_values):.4f}")
print(f"RotY        - Min: {np.min(rotation_values):.4f}, Max: {np.max(rotation_values):.4f}, Mean: {np.mean(rotation_values):.4f}")
print(f"TargetAngle - Min: {np.min(target_angle_values):.4f}, Max: {np.max(target_angle_values):.4f}, Mean: {np.mean(target_angle_values):.4f}")
print()

# Check if steering is saturated
saturated_count = sum(1 for s in steering_values if abs(s) > 0.9)
print(f"Steps with |steer| > 0.9: {saturated_count}/{len(steering_values)} ({100*saturated_count/len(steering_values):.1f}%)")

# Check if steering is constant
unique_values = len(set(np.round(steering_values, 3)))
print(f"Unique steering values (rounded to 3 decimals): {unique_values}")

if unique_values < 5:
    print("\n[WARNING] Very few unique steering values - model may be stuck!")
    print(f"Unique values: {sorted(set(np.round(steering_values, 3)))}")

if saturated_count > len(steering_values) * 0.8:
    print("\n[WARNING] Steering is saturated >80% of the time!")
    print("Possible causes:")
    print("  1. Model learned to always steer hard (bad training)")
    print("  2. Observation space issue (vehicle always thinks it needs to turn)")
    print("  3. Action space normalization problem")
