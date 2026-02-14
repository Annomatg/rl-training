"""
Quick test to verify TensorBoard integration is working.
Runs a very short training session and checks if logs are created.
"""
import sys
import os
from pathlib import Path
import shutil

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from utils.tensorboard_logger import RLTensorBoardLogger
from debug_episode import convert_csharp_recording_to_dict
from vehicle_env import ProtoCarsVehicleEnv
import numpy as np


def test_tensorboard_logger():
    """Test basic TensorBoard logger functionality."""
    print("\n" + "="*60)
    print("Testing TensorBoard Logger")
    print("="*60)

    # Create temporary log directory
    log_dir = "test_logs_temp"
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)

    try:
        # Initialize logger
        logger = RLTensorBoardLogger(log_dir)
        print("✓ TensorBoard logger initialized")

        # Create test recording data
        test_recording = {
            'TotalReward': 42.5,
            'Success': True,
            'CollisionCount': 0,
            'Frames': [
                {
                    'Timestamp': 0.0,
                    'State': {
                        'vehicle_pos': [0.0, 0.0],
                        'vehicle_velocity': [0.0, 0.0],
                        'vehicle_rotation': 0.0,
                        'vehicle_speed': 0.0,
                        'target_pos': [10.0, 10.0],
                        'enemies': [],
                        'attacks': [],
                        'raycasts': []
                    },
                    'Action': [0.5, 0.0, 0.0],
                    'Reward': 1.0,
                    'Observation': np.zeros(10)
                },
                {
                    'Timestamp': 1.0,
                    'State': {
                        'vehicle_pos': [5.0, 5.0],
                        'vehicle_velocity': [1.0, 1.0],
                        'vehicle_rotation': 0.785,
                        'vehicle_speed': 1.414,
                        'target_pos': [10.0, 10.0],
                        'enemies': [],
                        'attacks': [],
                        'raycasts': []
                    },
                    'Action': [0.8, 0.1, 0.0],
                    'Reward': 2.0,
                    'Observation': np.zeros(10)
                },
            ]
        }

        # Log episode
        logger.log_episode(test_recording, step=1000)
        print("✓ Episode logged successfully")

        # Log trajectory image
        logger.log_trajectory_image(test_recording, step=1000)
        print("✓ Trajectory image logged successfully")

        # Log action distribution
        actions = np.array([[0.5, 0.0, 0.0], [0.8, 0.1, 0.0], [0.6, -0.1, 0.1]])
        logger.log_action_distribution(actions, step=1000)
        print("✓ Action distribution logged successfully")

        # Close logger
        logger.close()
        print("✓ Logger closed successfully")

        # Check if log files were created
        log_path = Path(log_dir)
        if log_path.exists() and any(log_path.iterdir()):
            print("✓ Log files created in", log_dir)
            print("\nTo view logs, run:")
            print(f"  tensorboard --logdir={log_dir}")
            print("  Then open http://localhost:6006")
        else:
            print("✗ No log files found")
            return False

        print("\n" + "="*60)
        print("TensorBoard Logger Test: PASSED ✓")
        print("="*60)

        return True

    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

    finally:
        # Cleanup
        if os.path.exists(log_dir):
            print(f"\nCleaning up test logs ({log_dir})...")
            shutil.rmtree(log_dir)


def test_environment_recording():
    """Test that environment recording works with TensorBoard."""
    print("\n" + "="*60)
    print("Testing Environment Recording")
    print("="*60)

    try:
        # Create environment
        env = ProtoCarsVehicleEnv(seed=42, max_steps=100)
        print("✓ Environment created")

        # Enable recording
        env.env.EnableRecording(True)
        print("✓ Recording enabled")

        # Run short episode
        obs, info = env.reset()
        done = False
        steps = 0
        max_steps = 10

        while not done and steps < max_steps:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1

        print(f"✓ Episode completed ({steps} steps)")

        # Get recording
        csharp_recording = env.env.GetRecording()
        recording = convert_csharp_recording_to_dict(csharp_recording)

        # Verify recording structure
        assert 'Frames' in recording, "Recording missing 'Frames'"
        assert len(recording['Frames']) > 0, "Recording has no frames"
        assert 'TotalReward' in recording, "Recording missing 'TotalReward'"

        print(f"✓ Recording valid ({len(recording['Frames'])} frames)")
        print(f"  Total Reward: {recording['TotalReward']:.2f}")
        print(f"  Success: {recording['Success']}")

        env.close()

        print("\n" + "="*60)
        print("Environment Recording Test: PASSED ✓")
        print("="*60)

        return True

    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "#"*60)
    print("# TensorBoard Integration Test Suite")
    print("#"*60)

    test1_passed = test_tensorboard_logger()
    test2_passed = test_environment_recording()

    print("\n" + "#"*60)
    print("# Test Summary")
    print("#"*60)
    print(f"TensorBoard Logger:       {'PASSED ✓' if test1_passed else 'FAILED ✗'}")
    print(f"Environment Recording:    {'PASSED ✓' if test2_passed else 'FAILED ✗'}")

    if test1_passed and test2_passed:
        print("\nAll tests passed! TensorBoard integration is ready to use.")
        print("\nNext steps:")
        print("  1. Run training: python train.py --timesteps 10000")
        print("  2. Start TensorBoard: tensorboard --logdir=logs")
        print("  3. Open browser: http://localhost:6006")
        return 0
    else:
        print("\nSome tests failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
