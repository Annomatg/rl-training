"""
Run a single training experiment with specified reward parameters

Usage:
    python run_experiment.py --suggest  # Use Bayesian Optimization to suggest parameters
    python run_experiment.py --params params.json  # Use custom parameters
    python run_experiment.py  # Use current reward_config.json
"""

import argparse
import json
import os
import subprocess
import sys
import yaml
from pathlib import Path
from typing import Dict, Tuple, Optional, Any
from reward_optimizer import (
    load_reward_config,
    RewardCodeGenerator,
    ExperimentTracker,
    BayesianOptimizer,
    save_reward_params_to_model
)
from path_utils import PathConfig, extract_model_path_from_output


def run_command(cmd: str, cwd: Optional[str] = None, verbose: bool = False) -> Tuple[int, str, str]:
    """Run shell command and return (returncode, stdout, stderr)"""
    print(f"\n> {cmd}", flush=True)

    # Use Popen for real-time output streaming
    process = subprocess.Popen(
        cmd,
        shell=True,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1  # Line buffered
    )

    # Stream stdout in real-time
    stdout_lines = []
    stderr_lines = []

    # Read stdout line by line
    for line in process.stdout:
        print(line, end='', flush=True)  # Print immediately
        stdout_lines.append(line)

    # Wait for process to complete and get stderr
    process.wait()
    stderr = process.stderr.read()

    stdout = ''.join(stdout_lines)

    # Print stderr if there's an error
    if process.returncode != 0 and stderr:
        print("[STDERR]:", flush=True)
        print(stderr, flush=True)

    return process.returncode, stdout, stderr


def run_experiment(
    params: Dict[str, float],
    train_steps: int = 1000000,
    test_episodes: int = 100,
    resume_model: Optional[str] = None,
    learning_rate: Optional[float] = None,
    batch_size: Optional[int] = None,
    n_epochs: Optional[int] = None,
    clip_range: Optional[float] = None,
    seed: Optional[int] = None,
    scenario_level: Optional[int] = None
) -> Dict[str, Any]:
    """
    Run complete training experiment with given parameters

    Args:
        params: Reward parameters to use
        train_steps: Training timesteps
        test_episodes: Number of test episodes
        resume_model: Path to model to resume from (optional)
        learning_rate: Override learning rate (optional)
        batch_size: Override batch size (optional)
        n_epochs: Override number of epochs (optional)
        clip_range: Override clip range (optional)
        seed: Random seed for reproducibility (default: None, uses config or 42)
        scenario_level: Override scenario level (optional, 0=Static Target, 1=Moving Target, 2=Static Obstacles)

    Returns:
        Results dict with model_path, success_rate, avg_reward, etc.
    """

    # Get path configuration singleton
    paths = PathConfig.get_instance()

    # Resolve seed: if None, use config value or default to 42
    if seed is None:
        config_path = paths.configs_dir / "training_config.yaml"
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                seed = config.get('environment', {}).get('seed', 42)
        else:
            seed = 42

    # IMPORTANT: flush=True required for real-time log visibility in frontend
    # Without it, Python uses block buffering (~4KB) when stdout is redirected
    print("="*80, flush=True)
    print("STARTING NEW EXPERIMENT", flush=True)
    print("="*80, flush=True)

    # Step 1: Generate RewardCalculator.cs
    print("\n[1/5] Generating RewardCalculator.cs with parameters:", flush=True)
    for name, value in params.items():
        print(f"  {name}: {value:.4f}", flush=True)

    generator = RewardCodeGenerator()
    generator.generate_reward_calculator(params, str(paths.reward_calculator_cs))

    # Step 2: Build C# project
    print("\n[2/5] Building C# project...", flush=True)
    returncode, stdout, stderr = run_command("dotnet build", cwd=str(paths.rl_environment_dir))

    if returncode != 0:
        print("[ERROR] BUILD FAILED", flush=True)
        print(stderr, flush=True)
        sys.exit(1)

    print("[SUCCESS] Build successful", flush=True)

    # Step 3: Train model
    print(f"\n[3/5] Training model ({train_steps:,} steps, seed={seed})...", flush=True)
    print("Training time varies based on hardware and number of parallel environments...", flush=True)

    # Use sys.executable to ensure we use the same Python interpreter (important for venv)
    train_cmd = f'{sys.executable} train.py --timesteps {train_steps} --config configs/training_config.yaml --seed {seed}'

    # Add resume flag if provided
    if resume_model:
        train_cmd += f' --resume {resume_model}'

    # Add optional PPO parameter overrides
    if learning_rate is not None:
        train_cmd += f' --lr {learning_rate}'
    if batch_size is not None:
        train_cmd += f' --batch-size {batch_size}'
    if n_epochs is not None:
        train_cmd += f' --n-epochs {n_epochs}'
    if clip_range is not None:
        train_cmd += f' --clip-range {clip_range}'
    if scenario_level is not None:
        train_cmd += f' --scenario-level {scenario_level}'

    returncode, stdout, stderr = run_command(train_cmd, cwd=str(paths.python_dir))

    if returncode != 0:
        print("[ERROR] TRAINING FAILED", flush=True)
        print(stderr, flush=True)
        sys.exit(1)

    print("[SUCCESS] Training complete", flush=True)

    # Extract timestamped model path from training output
    timestamped_model_path = extract_model_path_from_output(
        stdout,
        base_dir=paths.python_dir,
        fallback="models/latest.zip"
    )

    # Save reward parameters alongside model for reproducibility
    print("\n[3.5/5] Saving reward parameters with model...", flush=True)
    if timestamped_model_path != "models/latest.zip":
        # Save to timestamped directory
        model_dir = paths.python_dir / Path(timestamped_model_path).parent
        save_reward_params_to_model(params, str(model_dir))
    # Also save to latest for convenience
    save_reward_params_to_model(params, str(paths.models_dir))

    # Step 4: Test model
    print(f"\n[4/5] Testing model ({test_episodes} episodes)...", flush=True)

    # Test the "latest" model (which is always the most recent training)
    # Pass success_distance from experiment parameters to ensure consistency
    # Pass scenario_level to test with the correct scenario
    # Note: Path is relative to cwd (which is paths.python_dir)
    success_distance = params.get('success_distance', 1.5)
    test_cmd = f'{sys.executable} train.py --test models/latest --test-episodes {test_episodes} --config configs/training_config.yaml --success-distance {success_distance} --episodes-per-scenario 1'

    # Add scenario_level if specified
    if scenario_level is not None:
        test_cmd += f' --scenario-level {scenario_level}'

    returncode, stdout, stderr = run_command(test_cmd, cwd=str(paths.python_dir))

    if returncode != 0:
        print("[ERROR] TESTING FAILED", flush=True)
        print(stderr, flush=True)
        sys.exit(1)

    print("[SUCCESS] Testing complete", flush=True)

    # Step 5: Load and analyze results
    print("\n[5/5] Analyzing results...", flush=True)

    results_path = paths.debug_images_dir / "test_results.json"

    if not results_path.exists():
        print(f"[ERROR] test_results.json not found at expected location: {results_path}", flush=True)
        if results_path.parent.exists():
            print(f"[DEBUG] Directory contents:", flush=True)
            for item in results_path.parent.iterdir():
                print(f"  - {item.name}", flush=True)
        else:
            print(f"[DEBUG] Directory does not exist: {results_path.parent}", flush=True)
        raise FileNotFoundError(f"test_results.json not found at {results_path}")

    with open(results_path, 'r') as f:
        results = json.load(f)

    # Add timestamped model path to results
    results['model_path'] = timestamped_model_path

    print("\n" + "="*80, flush=True)
    print("EXPERIMENT RESULTS", flush=True)
    print("="*80, flush=True)
    print(f"Success rate: {results['success_rate']:.1%} ({results['success_count']}/{results['n_episodes']})", flush=True)
    print(f"Average reward: {results['avg_reward']:.2f} ± {results['std_reward']:.2f}", flush=True)
    print(f"Average episode length: {results['avg_length']:.1f} steps", flush=True)
    print(f"Model saved: {timestamped_model_path}", flush=True)
    print("="*80, flush=True)

    return results


def main():
    parser = argparse.ArgumentParser(description="Run RL training experiment")
    parser.add_argument("--suggest", action="store_true",
                       help="Use Bayesian Optimization to suggest parameters")
    parser.add_argument("--params", type=str,
                       help="Path to JSON file with custom parameters")
    parser.add_argument("--refine", type=int, metavar="EXPERIMENT_ID",
                       help="Refine an existing experiment by ID (re-trains with higher steps)")
    parser.add_argument("--train-steps", type=int, default=1000000,
                       help="Training timesteps (default: 1000000)")
    parser.add_argument("--test-episodes", type=int, default=100,
                       help="Test episodes (default: 100)")
    parser.add_argument("--lr", type=float, default=None,
                       help="Override learning rate (optional)")
    parser.add_argument("--batch-size", type=int, default=None,
                       help="Override batch size (optional)")
    parser.add_argument("--n-epochs", type=int, default=None,
                       help="Override number of epochs (optional)")
    parser.add_argument("--clip-range", type=float, default=None,
                       help="Override clip range (optional)")
    parser.add_argument("--seed", type=int, default=None,
                       help="Random seed for reproducibility (default: from config or 42)")
    parser.add_argument("--scenario-level", type=int, default=None, choices=[0, 1, 2],
                       help="Override scenario level (0=Static Target, 1=Moving Target, 2=Static Obstacles)")
    parser.add_argument("--no-save", action="store_true",
                       help="Don't save experiment to database")

    args = parser.parse_args()

    # Initialize tracker (needed for all modes)
    tracker = ExperimentTracker()
    parent_id = None
    refinement_config = None

    # Determine parameters to use
    if args.refine:
        print(f"Refining experiment #{args.refine}...")

        # Load parent experiment
        parent_exp = tracker.get_experiment_by_id(args.refine)
        if not parent_exp:
            print(f"[ERROR] Experiment #{args.refine} not found in experiments.json")
            sys.exit(1)

        # Use parent's parameters
        params = parent_exp['parameters']
        parent_id = args.refine

        # Build refinement config
        original_train_steps = parent_exp.get('refinement_config', {}).get('train_steps', args.train_steps // 5)
        refinement_config = {
            'train_steps': args.train_steps,
            'original_train_steps': original_train_steps,
            'refinement_type': 'extended_training'
        }

        print(f"\nParent experiment #{args.refine}:")
        print(f"  Success rate: {parent_exp['results']['success_rate']:.1%}")
        print(f"  Avg reward: {parent_exp['results']['avg_reward']:.2f}")
        print(f"\nRefining with {args.train_steps:,} training steps (original: {original_train_steps:,})")
        print("\nUsing parameters:")
        print(json.dumps(params, indent=2))

    elif args.suggest:
        print("Using Bayesian Optimization to suggest parameters...")
        params, ranges = load_reward_config()
        optimizer = BayesianOptimizer(ranges)
        params = optimizer.suggest_next_params(tracker.get_history())

        print("\nSuggested parameters:")
        print(json.dumps(params, indent=2))

    elif args.params:
        print(f"Loading parameters from {args.params}...")
        with open(args.params, 'r') as f:
            params = json.load(f)

    else:
        print("Using default parameters from reward_config.json...")
        params, _ = load_reward_config()

    # Run experiment
    # For refinement, get the parent experiment's model path
    resume_model_path = None
    if args.refine and parent_exp:
        relative_model_path = parent_exp.get('model_path')
        # Convert to absolute path (model paths in experiments.json are relative to python dir)
        paths = PathConfig.get_instance()
        resume_model_path = str(paths.python_dir / relative_model_path)
        print(f"  Model path (absolute): {resume_model_path}")

    results = run_experiment(
        params,
        args.train_steps,
        args.test_episodes,
        resume_model=resume_model_path,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        clip_range=args.clip_range,
        seed=args.seed,
        scenario_level=args.scenario_level
    )

    # Save to database
    if not args.no_save:
        print("\nSaving experiment to database...")
        exp_id = tracker.add_experiment(
            params,
            results,
            results['model_path'],  # Use timestamped model path from results
            parent_id=parent_id,
            refinement_config=refinement_config,
            seed=args.seed,
            scenario_level=args.scenario_level
        )
        print(f"[SUCCESS] Saved as experiment #{exp_id}")

        if parent_id:
            print(f"   [REFINEMENT] Parent experiment: #{parent_id}")
            if refinement_config:
                print(f"   Training steps: {refinement_config['train_steps']:,} (original: {refinement_config['original_train_steps']:,})")

        best = tracker.get_best()
        if best:
            print(f"\n[STATS] Best experiment so far: #{best['id']}")
            print(f"   Success rate: {best['results']['success_rate']:.1%}")
            if best['id'] == exp_id:
                print("   [*] This is the new best!")

    print("\n[SUCCESS] Experiment complete!")


if __name__ == "__main__":
    main()
