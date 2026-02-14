"""
Visualize trained RL models with PyGame real-time rendering.
Perfect for debugging checkpoints and understanding agent behavior.
"""
import argparse
import sys
from pathlib import Path
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

from vehicle_env import ProtoCarsVehicleEnv, make_env
from visualization.pygame_renderer import RealTimeRenderer


def visualize_model(
    model_path,
    n_episodes=5,
    fps=30,
    seed=999,
    max_steps=1000,
    normalize_path=None,
    deterministic=True,
):
    """
    Visualize a trained model with PyGame rendering.

    Args:
        model_path: Path to trained model (.zip file)
        n_episodes: Number of episodes to visualize
        fps: Frames per second for visualization
        seed: Random seed for environment
        max_steps: Maximum steps per episode
        normalize_path: Path to VecNormalize stats (if used during training)
        deterministic: Use deterministic actions (no exploration)
    """
    print("\n" + "="*70)
    print("ProtoCar Model Visualization")
    print("="*70)
    print(f"Model: {model_path}")
    print(f"Episodes: {n_episodes}")
    print(f"FPS: {fps}")
    print(f"Deterministic: {deterministic}")
    print("="*70 + "\n")

    # Load model
    try:
        model = PPO.load(model_path)
        print(f"✓ Model loaded from {model_path}")
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        return

    # Create environment
    env = DummyVecEnv([make_env(seed=seed, max_steps=max_steps)])

    # Load normalization stats if provided
    if normalize_path and Path(normalize_path).exists():
        print(f"✓ Loading normalization stats from {normalize_path}")
        env = VecNormalize.load(normalize_path, env)
        env.training = False  # Don't update stats during visualization
        env.norm_reward = False  # Don't normalize rewards during evaluation

    # Create renderer
    renderer = RealTimeRenderer(width=1200, height=900, fps=fps)
    print(f"✓ PyGame renderer initialized ({fps} FPS)\n")

    # Run episodes
    episode_rewards = []
    episode_lengths = []
    success_count = 0

    for ep in range(n_episodes):
        if not renderer.running:
            print("\nVisualization interrupted by user")
            break

        renderer.reset_trail()
        obs = env.reset()
        done = False
        episode_reward = 0
        step_count = 0
        last_reward = 0

        print(f"Episode {ep + 1}/{n_episodes}:")

        while not done and renderer.running:
            # Get action from model
            action, _states = model.predict(obs, deterministic=deterministic)

            # Step environment
            obs, reward, done_arr, info = env.step(action)
            done = done_arr[0]
            last_reward = reward[0]
            episode_reward += reward[0]
            step_count += 1

            # Get current state from underlying environment
            # Unwrap vectorized environment
            base_env = env.envs[0]
            if hasattr(base_env, 'env'):
                base_env = base_env.env

            state = base_env.env.GetCurrentState()

            # Build episode info for display
            episode_info = {
                'episode': ep + 1,
                'step': step_count,
                'total_reward': episode_reward,
                'last_reward': last_reward,
                'speed': state['vehicle_speed'],
                'success_rate': success_count / max(1, ep) if ep > 0 else 0.0,
            }

            # Render
            if not renderer.render(state, episode_info):
                break

        # Episode finished
        episode_rewards.append(episode_reward)
        episode_lengths.append(step_count)

        # Check success
        if len(info) > 0 and isinstance(info[0], dict):
            target_distance = info[0].get('target_distance', float('inf'))
            if target_distance < 5.0:
                success_count += 1
                print(f"  ✓ SUCCESS - Reward: {episode_reward:.1f}, Steps: {step_count}, Distance: {target_distance:.1f}m")
            else:
                print(f"  ✗ FAILED - Reward: {episode_reward:.1f}, Steps: {step_count}, Distance: {target_distance:.1f}m")
        else:
            print(f"  Reward: {episode_reward:.1f}, Steps: {step_count}")

    # Cleanup
    renderer.close()
    env.close()

    # Print summary
    if episode_rewards:
        print("\n" + "="*70)
        print("Visualization Summary")
        print("="*70)
        print(f"Episodes completed: {len(episode_rewards)}")
        print(f"Average reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
        print(f"Average length: {np.mean(episode_lengths):.1f} steps")
        print(f"Success rate: {success_count}/{len(episode_rewards)} ({100*success_count/len(episode_rewards):.1f}%)")
        print("="*70 + "\n")


def list_available_checkpoints(model_dir="models"):
    """List all available model checkpoints."""
    model_path = Path(model_dir)

    if not model_path.exists():
        print(f"Model directory not found: {model_dir}")
        return []

    # Find all .zip files (PPO model checkpoints)
    checkpoints = sorted(model_path.glob("*.zip"))

    if not checkpoints:
        print(f"No model checkpoints found in {model_dir}")
        return []

    print("\nAvailable model checkpoints:")
    print("-" * 70)
    for i, ckpt in enumerate(checkpoints, 1):
        # Get file size
        size_mb = ckpt.stat().st_size / (1024 * 1024)
        print(f"{i:2d}. {ckpt.name:<40s} ({size_mb:.1f} MB)")
    print("-" * 70)

    return checkpoints


def main():
    parser = argparse.ArgumentParser(
        description="Visualize trained ProtoCar RL models with PyGame",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Visualize final model
  python visualize_model.py --model models/ppo_vehicle_final.zip

  # Visualize specific checkpoint
  python visualize_model.py --model models/ppo_vehicle_100000_steps.zip

  # List all available checkpoints
  python visualize_model.py --list

  # Visualize with custom settings
  python visualize_model.py --model models/ppo_vehicle_final.zip --episodes 10 --fps 60
        """
    )

    parser.add_argument("--model", type=str, default=None,
                        help="Path to trained model (.zip file)")
    parser.add_argument("--list", action="store_true",
                        help="List all available model checkpoints")
    parser.add_argument("--model-dir", type=str, default="models",
                        help="Directory containing model checkpoints")
    parser.add_argument("--episodes", type=int, default=5,
                        help="Number of episodes to visualize")
    parser.add_argument("--fps", type=int, default=30,
                        help="Frames per second for visualization")
    parser.add_argument("--seed", type=int, default=999,
                        help="Random seed for environment")
    parser.add_argument("--max-steps", type=int, default=1000,
                        help="Maximum steps per episode")
    parser.add_argument("--normalize", type=str, default=None,
                        help="Path to VecNormalize stats (e.g., models/vec_normalize.pkl)")
    parser.add_argument("--stochastic", action="store_true",
                        help="Use stochastic actions (exploration enabled)")

    args = parser.parse_args()

    # List checkpoints mode
    if args.list:
        checkpoints = list_available_checkpoints(args.model_dir)
        if checkpoints:
            print("\nTo visualize a checkpoint, run:")
            print(f"  python visualize_model.py --model <checkpoint_path>")
        return

    # Validate model argument
    if args.model is None:
        print("Error: --model argument is required (or use --list to see available checkpoints)")
        parser.print_help()
        sys.exit(1)

    # Check if model exists
    if not Path(args.model).exists():
        print(f"Error: Model not found: {args.model}")
        print("\nUse --list to see available checkpoints:")
        list_available_checkpoints(args.model_dir)
        sys.exit(1)

    # Auto-detect normalization stats if not provided
    normalize_path = args.normalize
    if normalize_path is None:
        # Try to find vec_normalize.pkl in the same directory as the model
        model_dir = Path(args.model).parent
        potential_norm_path = model_dir / "vec_normalize.pkl"
        if potential_norm_path.exists():
            normalize_path = str(potential_norm_path)
            print(f"Auto-detected normalization stats: {normalize_path}")

    # Run visualization
    try:
        visualize_model(
            model_path=args.model,
            n_episodes=args.episodes,
            fps=args.fps,
            seed=args.seed,
            max_steps=args.max_steps,
            normalize_path=normalize_path,
            deterministic=not args.stochastic,
        )
    except KeyboardInterrupt:
        print("\n\nVisualization interrupted by user")
    except Exception as e:
        print(f"\nError during visualization: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
