"""
Example script demonstrating new PathConfig usage.

This shows how to use the refactored PathConfig singleton for path management.
Run this script from any directory to verify path auto-detection works.
"""

from path_utils import PathConfig

def main():
    # Get singleton instance (auto-detects project root)
    paths = PathConfig.get_instance()

    # Display all configured paths
    print("\n" + "=" * 80)
    print("PathConfig Example - Auto-detected Paths")
    print("=" * 80)
    paths.log_paths()

    # Example: Resolve model path
    model_path = "models/20260107_120000/model.zip"
    abs_model_path = paths.get_model_path(model_path)
    print(f"\nExample - Resolve model path:")
    print(f"  Input:    {model_path}")
    print(f"  Absolute: {abs_model_path}")

    # Example: Get reward params path
    params_path = paths.get_reward_params_path(model_path)
    print(f"\nExample - Get reward params path:")
    print(f"  Input:    {model_path}")
    print(f"  Params:   {params_path}")

    # Example: Create session directory
    session_dir = paths.create_session_dir("example")
    print(f"\nExample - Create session directory:")
    print(f"  Created:  {session_dir}")

    # Example: Verify DLL exists
    dll_exists = paths.verify_dll_exists()
    print(f"\nExample - Verify DLL:")
    print(f"  DLL path: {paths.rl_environment_dll}")
    print(f"  Exists:   {dll_exists}")

    # Clean up example directory
    if session_dir.exists():
        session_dir.rmdir()
        print(f"\nCleaned up example directory: {session_dir}")

    print("\n" + "=" * 80)
    print("Example complete!")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()
