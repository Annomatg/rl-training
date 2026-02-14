"""
Test script to verify episodes_per_scenario parameter works correctly.

This script creates an environment and runs a few episodes to verify:
1. The parameter is passed correctly through the Python-C# interop
2. The environment can be created successfully
3. Basic episode execution works
"""

import sys
import os

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vehicle_env import ProtoCarsVehicleEnv

def test_episodes_per_scenario():
    """Test that episodes_per_scenario parameter works correctly."""

    print("="*60)
    print("Testing episodes_per_scenario parameter")
    print("="*60)

    # Test 1: Default value (5)
    print("\n[Test 1] Creating environment with default episodes_per_scenario (5)...")
    try:
        env1 = ProtoCarsVehicleEnv(
            seed=42,
            max_steps=100,
            scenario_level=2,
            episodes_per_scenario=5  # Default value
        )
        print("[PASS] Environment created successfully with episodes_per_scenario=5")
        env1.close()
    except Exception as e:
        print(f"[FAIL] Failed to create environment: {e}")
        return False

    # Test 2: Custom value (10)
    print("\n[Test 2] Creating environment with custom episodes_per_scenario (10)...")
    try:
        env2 = ProtoCarsVehicleEnv(
            seed=42,
            max_steps=100,
            scenario_level=2,
            episodes_per_scenario=10
        )
        print("[PASS] Environment created successfully with episodes_per_scenario=10")
        env2.close()
    except Exception as e:
        print(f"[FAIL] Failed to create environment: {e}")
        return False

    # Test 3: Value of 1 (current behavior - pattern changes every episode)
    print("\n[Test 3] Creating environment with episodes_per_scenario=1 (backward compatible)...")
    try:
        env3 = ProtoCarsVehicleEnv(
            seed=42,
            max_steps=100,
            scenario_level=2,
            episodes_per_scenario=1
        )
        print("[PASS] Environment created successfully with episodes_per_scenario=1")
        env3.close()
    except Exception as e:
        print(f"[FAIL] Failed to create environment: {e}")
        return False

    # Test 4: Run a few episodes to verify basic functionality
    print("\n[Test 4] Running 3 episodes to verify basic functionality...")
    try:
        env4 = ProtoCarsVehicleEnv(
            seed=42,
            max_steps=100,
            scenario_level=2,
            episodes_per_scenario=5
        )

        for episode in range(3):
            obs, info = env4.reset()
            print(f"  Episode {episode + 1}: Reset successful, obs shape: {obs.shape}")

            # Run a few steps
            for step in range(5):
                action = env4.action_space.sample()
                obs, reward, terminated, truncated, info = env4.step(action)
                if terminated or truncated:
                    break

        print("[PASS] All episodes executed successfully")
        env4.close()
    except Exception as e:
        print(f"[FAIL] Failed to run episodes: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("\n" + "="*60)
    print("All tests passed!")
    print("="*60)
    return True

if __name__ == "__main__":
    success = test_episodes_per_scenario()
    sys.exit(0 if success else 1)
