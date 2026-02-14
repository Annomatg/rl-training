"""
Debug script for recording and visualizing RL training episodes.
Phase 1: Static visualization with matplotlib (no Godot required).
"""
import sys
from pathlib import Path
import json
import numpy as np

# Add visualization module to path
sys.path.insert(0, str(Path(__file__).parent))

from vehicle_env import ProtoCarsVehicleEnv
from visualization.episode_plotter import EpisodePlotter

def convert_csharp_dict(value):
    """Rekursiv C# Dictionary/Array zu Python umwandeln"""
    if hasattr(value, 'Keys'):  # C# Dictionary
        result = {}
        for key in value.Keys:
            result[key] = convert_csharp_dict(value[key])
        return result
    elif hasattr(value, '__iter__') and not isinstance(value, str):
        # Array/List → rekursiv konvertieren
        return [convert_csharp_dict(item) for item in value]
    else:
        return value

def convert_csharp_recording_to_dict(csharp_recording):
    """
    Convert C# EpisodeRecording to Python dictionary.
    Handles pythonnet type conversion for dictionaries and arrays.
    """
    frames = []

    # Convert each frame
    for frame in csharp_recording.Frames:
        # Convert C# Dictionary to Python dict
        state_dict = convert_csharp_dict(frame.State)

        frame_dict = {
            'Timestamp': float(frame.Timestamp),
            'State': state_dict,
            'Action': list(frame.Action),
            'Reward': float(frame.Reward),
            'Observation': list(frame.Observation)
        }
        frames.append(frame_dict)

    recording_dict = {
        'Frames': frames,
        'TotalReward': float(csharp_recording.TotalReward),
        'Success': bool(csharp_recording.Success),
        'CollisionCount': int(csharp_recording.CollisionCount)
    }

    return recording_dict


def debug_single_episode():
    """Record and visualize a single episode with random actions"""

    print("Starting episode recording...")

    # Create environment
    env = ProtoCarsVehicleEnv(seed=42, max_steps=1000)

    # Enable recording in C# environment
    env.env.EnableRecording(True)

    # Run episode
    obs, info = env.reset()
    done = False
    step_count = 0

    print(f"Episode {info['episode']} started")

    while not done and step_count < 1000:
        # Use random actions for testing (replace with trained model later)
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step_count += 1

        if step_count % 50 == 0:
            print(f"  Step {step_count}: reward={reward:.2f}, dist={info['target_distance']:.1f}m, speed={info['vehicle_speed']:.1f}m/s")

    # Get recording from C# environment
    csharp_recording = env.env.GetRecording()

    # Convert to Python dictionary
    recording = convert_csharp_recording_to_dict(csharp_recording)

    print(f"\nEpisode complete:")
    print(f"  Steps: {step_count}")
    print(f"  Total Reward: {recording['TotalReward']:.2f}")
    print(f"  Success: {recording['Success']}")

    # Visualize
    print("\nGenerating visualization...")
    plotter = EpisodePlotter(map_size=100)
    plotter.plot_trajectory(recording, save_path="debug_episode.png")

    # Save recording for later analysis
    recordings_dir = Path(__file__).parent / "recordings"
    recordings_dir.mkdir(exist_ok=True)

    recording_path = recordings_dir / "episode_001.json"
    with open(recording_path, "w") as f:
        json.dump(recording, f, indent=2)

    print(f"\nRecording saved to: {recording_path}")
    print(f"Visualization saved to: debug_episode.png")

    env.close()


def debug_multiple_episodes(num_episodes=5):
    """Record and compare multiple episodes"""

    print(f"Recording {num_episodes} episodes...")

    env = ProtoCarsVehicleEnv(seed=42, max_steps=1000)
    plotter = EpisodePlotter(map_size=100)

    recordings = []

    for ep in range(num_episodes):
        # Enable recording
        env.env.EnableRecording(True)

        # Run episode
        obs, info = env.reset()
        done = False
        step_count = 0

        print(f"\nEpisode {ep+1}...")

        while not done and step_count < 1000:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step_count += 1

        # Get and convert recording
        csharp_recording = env.env.GetRecording()
        recording = convert_csharp_recording_to_dict(csharp_recording)
        recordings.append(recording)

        success_mark = "✓" if recording['Success'] else "✗"
        print(f"  {success_mark} Steps: {step_count}, Reward: {recording['TotalReward']:.2f}")

    # Compare episodes
    print("\nGenerating comparison visualization...")
    plotter.compare_episodes(recordings, save_path="episode_comparison.png")

    print(f"\nComparison saved to: episode_comparison.png")

    env.close()


def debug_failure_cases(model=None, num_episodes=10):
    """
    Record and visualize only failed episodes.

    Args:
        model: Trained model (if None, uses random actions)
        num_episodes: Number of episodes to test
    """

    print(f"Testing {num_episodes} episodes to find failures...")

    env = ProtoCarsVehicleEnv(seed=42, max_steps=1000)
    plotter = EpisodePlotter(map_size=100)

    failed_recordings = []
    success_count = 0

    for ep in range(num_episodes):
        env.env.EnableRecording(True)
        obs, info = env.reset()
        done = False

        while not done:
            if model is not None:
                # Use trained model (uncomment when model is available)
                # action, _ = model.predict(obs, deterministic=True)
                action = env.action_space.sample()
            else:
                action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        # Get recording
        csharp_recording = env.env.GetRecording()
        recording = convert_csharp_recording_to_dict(csharp_recording)

        # Track success/failure
        if recording['Success']:
            success_count += 1
            print(f"Episode {ep+1}: ✓ Success")
        else:
            failed_recordings.append(recording)
            print(f"Episode {ep+1}: ✗ Failed (reward: {recording['TotalReward']:.2f})")

    print(f"\n{success_count}/{num_episodes} episodes succeeded")
    print(f"{len(failed_recordings)} failures recorded")

    # Visualize failures (up to 4)
    if failed_recordings:
        print("\nGenerating failure analysis...")
        plotter.compare_episodes(failed_recordings[:4], save_path="failure_analysis.png")
        print("Failure analysis saved to: failure_analysis.png")
    else:
        print("\nNo failures found!")

    env.close()


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="Debug RL training episodes")
    parser.add_argument('--mode', choices=['single', 'multiple', 'failures'],
                       default='single',
                       help='Debug mode (default: single)')
    parser.add_argument('--episodes', type=int, default=5,
                       help='Number of episodes for multiple/failures mode')

    args = parser.parse_args()

    if args.mode == 'single':
        debug_single_episode()
    elif args.mode == 'multiple':
        debug_multiple_episodes(num_episodes=args.episodes)
    elif args.mode == 'failures':
        debug_failure_cases(num_episodes=args.episodes)


if __name__ == "__main__":
    main()
