"""
Example: Using PathConfig to reduce boilerplate

This file demonstrates the difference between using pure utility functions
and using the PathConfig convenience class.
"""

from pathlib import Path
from path_utils import (
    PathConfig,
    extract_model_path_from_output,
    get_model_directory,
    strip_zip_extension,
)


# =============================================================================
# BEFORE: Using pure utility functions (more boilerplate)
# =============================================================================

def example_without_path_config(training_stdout: str) -> None:
    """Example without PathConfig - more explicit but verbose"""

    # Need to manually determine paths
    script_dir = Path(__file__).parent
    env_dir = script_dir.parent / "CarsProto.RLEnvironment"
    reward_calculator_path = env_dir / "RewardCalculator.cs"

    # Extract model path from training output
    timestamped_model_path = extract_model_path_from_output(
        training_stdout,
        script_dir,
        fallback="models/latest.zip"
    )

    # Get model directory
    model_dir = get_model_directory(timestamped_model_path)

    # Construct paths to related files
    reward_params_path = script_dir / model_dir / "reward_params.json"
    vec_normalize_path = script_dir / model_dir / "vec_normalize.pkl"

    # Strip .zip for PPO.load
    model_path_for_load = strip_zip_extension(str(script_dir / timestamped_model_path))

    print("Without PathConfig:")
    print(f"  Model dir: {model_dir}")
    print(f"  Reward params: {reward_params_path}")
    print(f"  Vec normalize: {vec_normalize_path}")
    print(f"  Model for load: {model_path_for_load}")


# =============================================================================
# AFTER: Using PathConfig (less boilerplate, cleaner)
# =============================================================================

def example_with_path_config(training_stdout: str) -> None:
    """Example with PathConfig - cleaner and more maintainable"""

    # Initialize once from config
    paths = PathConfig.from_config("configs/training_config.yaml")
    # Or with explicit paths for testing:
    # paths = PathConfig(base_dir="/path/to/project")

    # All paths available as properties
    print(f"Reward calculator: {paths.reward_calculator_path}")

    # Extract model path from training output
    timestamped_model_path = paths.resolve_model_path_from_output(training_stdout)

    # Get related paths with convenient methods
    reward_params_path = paths.get_reward_params_path(timestamped_model_path)
    vec_normalize_path = paths.get_vec_normalize_path(timestamped_model_path)

    # Strip .zip for PPO.load
    model_path_for_load = paths.strip_zip(str(paths.base_dir / timestamped_model_path))

    print("\nWith PathConfig:")
    print(f"  Model path: {timestamped_model_path}")
    print(f"  Reward params: {reward_params_path}")
    print(f"  Vec normalize: {vec_normalize_path}")
    print(f"  Model for load: {model_path_for_load}")


# =============================================================================
# TESTING: PathConfig can be initialized with explicit paths
# =============================================================================

def example_testing_with_path_config() -> None:
    """Example: Testing with PathConfig using explicit paths"""

    # For unit tests, initialize with explicit paths
    paths = PathConfig(
        base_dir="/tmp/test_project",
        models_dir="test_models",
        logs_dir="test_logs"
    )

    # Now all methods work with the test paths
    assert paths.models_dir == Path("/tmp/test_project/test_models")
    assert paths.logs_dir == Path("/tmp/test_project/test_logs")

    print("\nTesting with explicit paths:")
    print(f"  Base dir: {paths.base_dir}")
    print(f"  Models dir: {paths.models_dir}")


# =============================================================================
# Run examples
# =============================================================================

if __name__ == "__main__":
    # Example training output
    sample_stdout = """
Training...
...
Final model saved to: /home/user/project/RLTraining/python/models/20260107_120000/model.zip
Done!
"""

    print("=" * 80)
    print("COMPARISON: Pure Functions vs PathConfig")
    print("=" * 80)

    example_without_path_config(sample_stdout)
    print()
    example_with_path_config(sample_stdout)
    print()
    example_testing_with_path_config()

    print("\n" + "=" * 80)
    print("PathConfig Benefits:")
    print("=" * 80)
    print("✓ Less boilerplate - no need to manually construct common paths")
    print("✓ Single source of truth - all paths configured in one place")
    print("✓ Testable - can initialize with explicit paths for tests")
    print("✓ Config-aware - automatically loads from training_config.yaml")
    print("✓ Convenient methods - get_reward_params_path, get_vec_normalize_path, etc.")
    print("=" * 80)
