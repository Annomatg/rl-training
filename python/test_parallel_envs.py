"""
Test parallel environment implementation.
Validates SubprocVecEnv works correctly with pythonnet C# environments.
"""
import time
import numpy as np

def test_single_env():
    """Test single environment (baseline)."""
    print("\n" + "="*60)
    print("TEST 1: Single Environment (Baseline)")
    print("="*60)

    from vehicle_env import ProtoCarsVehicleEnv

    env = ProtoCarsVehicleEnv(seed=42, max_steps=100)

    # Run 100 steps and measure time
    start_time = time.time()
    total_steps = 100

    obs, info = env.reset()
    for i in range(total_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    elapsed = time.time() - start_time
    steps_per_sec = total_steps / elapsed

    print(f"✓ Completed {total_steps} steps in {elapsed:.3f}s")
    print(f"✓ Performance: {steps_per_sec:.1f} steps/sec")

    env.close()
    return steps_per_sec


def test_parallel_envs_dummy():
    """Test parallel environments with DummyVecEnv (single-threaded)."""
    print("\n" + "="*60)
    print("TEST 2: Parallel Environments (DummyVecEnv)")
    print("="*60)

    from stable_baselines3.common.vec_env import DummyVecEnv
    from vehicle_env import make_env

    num_envs = 4
    env = DummyVecEnv([make_env(seed=42+i, max_steps=100) for i in range(num_envs)])

    # Run 100 steps and measure time
    start_time = time.time()
    total_steps = 100

    obs = env.reset()
    for i in range(total_steps):
        actions = np.array([env.action_space.sample() for _ in range(num_envs)])
        obs, rewards, dones, infos = env.step(actions)

    elapsed = time.time() - start_time
    # total_steps * num_envs because each step processes num_envs environments
    actual_steps = total_steps * num_envs
    steps_per_sec = actual_steps / elapsed

    print(f"✓ Completed {total_steps} steps x {num_envs} envs = {actual_steps} total steps")
    print(f"✓ Time: {elapsed:.3f}s")
    print(f"✓ Performance: {steps_per_sec:.1f} steps/sec")

    env.close()
    return steps_per_sec


def test_parallel_envs_subproc():
    """Test parallel environments with SubprocVecEnv (multi-process)."""
    print("\n" + "="*60)
    print("TEST 3: Parallel Environments (SubprocVecEnv)")
    print("="*60)

    from stable_baselines3.common.vec_env import SubprocVecEnv
    from vehicle_env import make_env

    num_envs = 4
    print(f"Creating {num_envs} parallel environments...")
    env = SubprocVecEnv([make_env(seed=42+i, max_steps=100) for i in range(num_envs)])

    # Run 100 steps and measure time
    start_time = time.time()
    total_steps = 100

    obs = env.reset()
    for i in range(total_steps):
        actions = np.array([env.action_space.sample() for _ in range(num_envs)])
        obs, rewards, dones, infos = env.step(actions)

    elapsed = time.time() - start_time
    # total_steps * num_envs because each step processes num_envs environments
    actual_steps = total_steps * num_envs
    steps_per_sec = actual_steps / elapsed

    print(f"✓ Completed {total_steps} steps x {num_envs} envs = {actual_steps} total steps")
    print(f"✓ Time: {elapsed:.3f}s")
    print(f"✓ Performance: {steps_per_sec:.1f} steps/sec")

    env.close()
    return steps_per_sec


def main():
    print("\nProtoCar Parallel Environment Performance Test")
    print("Testing pythonnet C# environment with different vectorization modes\n")

    # Test 1: Baseline (single environment)
    baseline_perf = test_single_env()

    # Test 2: DummyVecEnv (single-threaded parallelization)
    dummy_perf = test_parallel_envs_dummy()

    # Test 3: SubprocVecEnv (multi-process parallelization)
    subproc_perf = test_parallel_envs_subproc()

    # Summary
    print("\n" + "="*60)
    print("PERFORMANCE SUMMARY")
    print("="*60)
    print(f"Single environment:      {baseline_perf:7.1f} steps/sec (baseline)")
    print(f"DummyVecEnv (4 envs):    {dummy_perf:7.1f} steps/sec ({dummy_perf/baseline_perf:.1f}x)")
    print(f"SubprocVecEnv (4 envs):  {subproc_perf:7.1f} steps/sec ({subproc_perf/baseline_perf:.1f}x)")
    print("="*60)

    # Validation
    if subproc_perf > baseline_perf * 2:
        print("\n✅ SubprocVecEnv speedup achieved! (>2x baseline)")
    else:
        print("\n⚠️  SubprocVecEnv speedup lower than expected")

    print("\nAll tests completed successfully!")


if __name__ == "__main__":
    main()
