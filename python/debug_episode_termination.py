"""
Debug script to understand episode termination conditions.
Logs every step showing distance, done flag, and step count.
"""

import sys
import os
from pathlib import Path
import numpy as np

# Import path configuration
from path_utils import PathConfig

# Setup pythonnet for C# interop
os.environ["DOTNET_ROLL_FORWARD"] = "LatestMajor"

import pythonnet
pythonnet.load("coreclr")
import clr

# Get DLL path from PathConfig
paths = PathConfig.get_instance()
dll_path = paths.dll_dir
sys.path.append(str(dll_path))
clr.AddReference(str(paths.rl_environment_dll))

from CarsProto.RLEnvironment import VehicleGymEnv, VehicleType
from stable_baselines3 import PPO

def test_episode(model_path: str, num_episodes: int = 3):
    """Run episodes with detailed step-by-step logging"""

    # Load model
    print(f"Loading model from: {model_path}")
    model = PPO.load(model_path)

    # Create environment
    env_csharp = VehicleGymEnv(VehicleType.VehicleService, seed=42, maxSteps=1000)

    print("\n" + "="*80)
    print("EPISODE TERMINATION DEBUG")
    print("="*80)

    for ep in range(num_episodes):
        print(f"\n{'='*80}")
        print(f"EPISODE {ep+1}")
        print(f"{'='*80}\n")

        # Reset
        obs_csharp = env_csharp.Reset()
        obs = np.array([obs_csharp[i] for i in range(len(obs_csharp))], dtype=np.float32)

        # Get initial state
        vehicle_pos = env_csharp.GetVehiclePosition()
        target_pos = env_csharp.GetCurrentTarget().Position
        initial_distance = np.sqrt((vehicle_pos.X - target_pos.X)**2 +
                                   (vehicle_pos.Z - target_pos.Z)**2)

        print(f"Initial distance to target: {initial_distance:.2f}m")
        print(f"Target position: ({target_pos.X:.2f}, {target_pos.Z:.2f})")
        print(f"\nStep | Distance | Done? | StepCount | Reward | Speed")
        print("-" * 65)

        done = False
        step = 0
        total_reward = 0.0

        while not done and step < 1500:  # Safety limit
            # Get action from model
            action, _ = model.predict(obs, deterministic=True)

            # Step environment
            result = env_csharp.Step(action.tolist())
            obs_csharp = result.Item1
            reward = float(result.Item2)
            done = bool(result.Item3)
            info_dict = result.Item4

            obs = np.array([obs_csharp[i] for i in range(len(obs_csharp))], dtype=np.float32)

            # Get current state
            vehicle_pos = env_csharp.GetVehiclePosition()
            distance = np.sqrt((vehicle_pos.X - target_pos.X)**2 +
                             (vehicle_pos.Z - target_pos.Z)**2)
            speed = float(info_dict["vehicle_speed"])
            step_count = int(info_dict["step_count"])

            total_reward += reward
            step += 1

            # Print every 50 steps, or when done
            if step % 50 == 0 or done:
                done_str = "YES" if done else "no"
                print(f"{step:4d} | {distance:8.2f}m | {done_str:5s} | {step_count:9d} | {reward:6.2f} | {speed:5.2f}")

            # If episode ended, print why
            if done:
                print(f"\n{'='*65}")
                print("EPISODE ENDED:")
                print(f"  Final distance: {distance:.2f}m")
                print(f"  Step count: {step_count}")
                print(f"  Total reward: {total_reward:.2f}")

                # Determine termination reason
                if distance < 0.5:
                    print(f"  Reason: SUCCESS (distance < 0.5m)")
                elif distance < 1.0:
                    print(f"  Reason: SUCCESS? (distance < 1.0m)")
                elif distance < 1.5:
                    print(f"  Reason: SUCCESS? (distance < 1.5m)")
                elif distance < 2.0:
                    print(f"  Reason: UNKNOWN (distance < 2.0m, but should not end episode)")
                elif step_count >= 1000:
                    print(f"  Reason: TIMEOUT (step_count >= 1000)")
                else:
                    print(f"  Reason: UNKNOWN - This should not happen!")
                    print(f"  Distance: {distance:.2f}m (should be < SUCCESS_DISTANCE or step >= 1000)")

                print(f"{'='*65}")
                break

        if not done:
            print(f"\nWARNING: Episode did not end after {step} steps!")

def main():
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
        if not Path(model_path).is_absolute():
            model_path = Path.cwd() / model_path
    else:
        model_path = Path(__file__).parent / "models" / "latest"

    test_episode(str(model_path), num_episodes=3)

if __name__ == "__main__":
    main()
