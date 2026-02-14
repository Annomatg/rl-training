"""
Run refinement set on a selected model with multiple seeds

This script refines an existing experiment by running N additional training runs
with different random seeds, starting from the parent model's checkpoint.

Usage:
    python run_refinement_set.py --experiment 42 --train-steps 2000000
    python run_refinement_set.py --experiment 42 --train-steps 2000000 --seeds 101,202,303
    python run_refinement_set.py --resume-set 3
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional
from reward_optimizer import (
    ExperimentTracker,
    RefinementSetManager
)
from path_utils import PathConfig


def parse_seeds(seeds_str: str) -> List[int]:
    """Parse comma-separated seed string into list of ints"""
    # IMPORTANT: flush=True required for real-time log visibility in frontend
    try:
        return [int(s.strip()) for s in seeds_str.split(',')]
    except ValueError as e:
        print(f"[ERROR] Invalid seed format: {seeds_str}", flush=True)
        print("Expected format: 101,202,303,404", flush=True)
        sys.exit(1)


def print_refinement_statistics(stats: Dict, parent_exp: Dict) -> None:
    """Print formatted refinement statistics with parent comparison"""
    completed = stats.get('completed_runs', 0)
    total = stats.get('total_runs', 0)

    print(f"\nCompleted runs: {completed}/{total}", flush=True)

    if completed == 0:
        return

    # Show parent baseline
    print(f"\nParent experiment #{parent_exp['id']}:", flush=True)
    print(f"  Success rate: {parent_exp['results']['success_rate']:.1%}", flush=True)
    print(f"  Avg reward: {parent_exp['results']['avg_reward']:.2f}", flush=True)

    # Show refinement statistics
    print(f"\nRefinement statistics (across {completed} runs):", flush=True)
    print(f"  Median success rate: {stats['median_success_rate']:.1%} (std: {stats['std_dev_success_rate']:.3f})", flush=True)
    print(f"  Median avg reward: {stats['median_avg_reward']:.2f} (std: {stats['std_dev_avg_reward']:.2f})", flush=True)

    # Calculate improvement
    success_improvement = stats['median_success_rate'] - parent_exp['results']['success_rate']
    reward_improvement = stats['median_avg_reward'] - parent_exp['results']['avg_reward']

    print(f"\nImprovement vs. Parent:", flush=True)
    print(f"  Success rate: {success_improvement:+.1%}", flush=True)
    print(f"  Avg reward: {reward_improvement:+.2f}", flush=True)

    if 'best_run' in stats:
        best = stats['best_run']
        print(f"\nBest run: Experiment #{best['experiment_id']}", flush=True)
        print(f"  Success rate: {best['success_rate']:.1%}", flush=True)
        print(f"  Avg reward: {best['avg_reward']:.2f}", flush=True)


def run_refinement_set_workflow(
    parent_experiment_id: int,
    train_steps: int,
    test_episodes: int = 100,
    seeds: List[int] = None,
    refinement_set_id: Optional[int] = None,
    learning_rate: Optional[float] = None,
    batch_size: Optional[int] = None,
    n_epochs: Optional[int] = None,
    clip_range: Optional[float] = None,
    scenario_level: Optional[int] = None
) -> int:
    """
    Run refinement set workflow.

    Args:
        parent_experiment_id: ID of parent experiment to refine
        train_steps: Training timesteps per refinement (REQUIRED)
        test_episodes: Test episodes per refinement (default: 100)
        seeds: List of seeds to use (default: [101,202,303,404,505,606,707,808])
        refinement_set_id: Optional set ID to resume
        learning_rate: Optional learning rate override
        batch_size: Optional batch size override
        n_epochs: Optional n_epochs override
        clip_range: Optional clip_range override
        scenario_level: Optional scenario level override (0-2)

    Returns:
        Refinement set ID
    """
    # Default seeds: 8 seeds matching experiment sets
    if seeds is None:
        seeds = [101, 202, 303, 404, 505, 606, 707, 808]

    # Get path configuration singleton
    paths = PathConfig.get_instance()

    tracker = ExperimentTracker()
    set_manager = RefinementSetManager(tracker)

    # Load parent experiment
    parent_exp = tracker.get_experiment_by_id(parent_experiment_id)
    if not parent_exp:
        raise ValueError(f"Experiment #{parent_experiment_id} not found")

    # Get parent's parameters and model path
    params = parent_exp['parameters']
    parent_model_path = parent_exp['model_path']

    print(f"Parent experiment #{parent_experiment_id}:")
    print(f"  Success rate: {parent_exp['results']['success_rate']:.1%}")
    print(f"  Avg reward: {parent_exp['results']['avg_reward']:.2f}")
    print(f"  Model path: {parent_model_path}")

    # Create or resume refinement set
    if refinement_set_id is None:
        refinement_set_id = set_manager.create_refinement_set(
            parent_id=parent_experiment_id,
            reward_params=params,
            train_steps=train_steps,
            test_episodes=test_episodes,
            seeds=seeds,
            learning_rate=learning_rate,
            batch_size=batch_size,
            n_epochs=n_epochs,
            clip_range=clip_range,
            scenario_level=scenario_level
        )
    else:
        # Resume - load existing set and filter completed seeds
        refinement_set = set_manager.get_refinement_set(refinement_set_id)
        if refinement_set is None:
            raise ValueError(f"Refinement set #{refinement_set_id} not found")

        # Load PPO parameters from refinement set if not provided
        training_config = refinement_set.get('training_config', {})
        if learning_rate is None and 'learning_rate' in training_config:
            learning_rate = training_config['learning_rate']
        if batch_size is None and 'batch_size' in training_config:
            batch_size = training_config['batch_size']
        if n_epochs is None and 'n_epochs' in training_config:
            n_epochs = training_config['n_epochs']
        if clip_range is None and 'clip_range' in training_config:
            clip_range = training_config['clip_range']
        if scenario_level is None and 'scenario_level' in training_config:
            scenario_level = training_config['scenario_level']

        # Find completed seeds
        completed_exp_ids = refinement_set['experiment_ids']
        completed_seeds = []
        for exp_id in completed_exp_ids:
            exp = tracker.get_experiment_by_id(exp_id)
            if exp and 'seed' in exp:
                completed_seeds.append(exp['seed'])

        # Filter out completed seeds
        seeds = [s for s in seeds if s not in completed_seeds]

        if not seeds:
            print("[INFO] All refinements in this set are already completed!", flush=True)
            return refinement_set_id

        print(f"Resuming refinement set #{refinement_set_id}", flush=True)
        print(f"  Remaining seeds: {seeds}", flush=True)
        if learning_rate or batch_size or n_epochs or clip_range:
            print("  Using PPO parameters from refinement set:", flush=True)
            if learning_rate: print(f"    Learning rate: {learning_rate}", flush=True)
            if batch_size: print(f"    Batch size: {batch_size}", flush=True)
            if n_epochs: print(f"    N epochs: {n_epochs}", flush=True)
            if clip_range: print(f"    Clip range: {clip_range}", flush=True)

    # Run refinement for each seed using run_experiment.py --refine
    total_seeds = len(seeds)
    for i, seed in enumerate(seeds, start=1):
        print(f"\n{'='*80}", flush=True)
        print(f"REFINEMENT SET #{refinement_set_id} - RUN {i}/{total_seeds} (seed={seed})", flush=True)
        print(f"{'='*80}", flush=True)

        try:
            # Call run_experiment.py with --refine flag (uses subprocess)
            # This ensures:
            # 1. Parent experiment parameters are loaded
            # 2. Parent model is resumed (--refine internally calls --resume)
            # 3. New experiment is created with parent_id linkage
            cmd = [
                sys.executable, 'run_experiment.py',
                '--refine', str(parent_experiment_id),
                '--train-steps', str(train_steps),
                '--test-episodes', str(test_episodes),
                '--seed', str(seed)
            ]

            # Add optional hyperparameter overrides
            if learning_rate is not None:
                cmd.extend(['--lr', str(learning_rate)])
            if batch_size is not None:
                cmd.extend(['--batch-size', str(batch_size)])
            if n_epochs is not None:
                cmd.extend(['--n-epochs', str(n_epochs)])
            if clip_range is not None:
                cmd.extend(['--clip-range', str(clip_range)])
            if scenario_level is not None:
                cmd.extend(['--scenario-level', str(scenario_level)])

            print(f"Running command: {' '.join(cmd)}", flush=True)

            # Use Popen for real-time output streaming (instead of buffering with subprocess.run)
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,  # Line buffered
                cwd=str(paths.python_dir)
            )

            # Stream output in real-time AND collect for parsing
            output_lines = []
            for line in process.stdout:
                print(line, end='', flush=True)  # Print immediately
                output_lines.append(line)

            process.wait()
            stdout = ''.join(output_lines)

            if process.returncode != 0:
                raise RuntimeError(f"run_experiment.py failed with code {process.returncode}")

            # Extract experiment ID from output
            # Look for: "[SUCCESS] Saved as experiment #154"
            match = re.search(r'\[SUCCESS\] Saved as experiment #(\d+)', stdout)
            if not match:
                raise RuntimeError("Failed to extract experiment ID from output")

            exp_id = int(match.group(1))

            # Reload tracker to include newly saved experiment before linking
            tracker.load()

            # Link to refinement set
            set_manager.add_experiment_to_refinement_set(refinement_set_id, exp_id)

            # Reload tracker to get latest experiment results
            tracker.load()
            exp = tracker.get_experiment_by_id(exp_id)

            if exp is None:
                print(f"[WARNING] Experiment #{exp_id} not found after save. Retrying...", flush=True)
                # Small retry with delay for disk flush
                import time
                time.sleep(0.5)
                tracker.load()
                exp = tracker.get_experiment_by_id(exp_id)

                if exp is None:
                    raise RuntimeError(
                        f"Experiment #{exp_id} not found in experiments.json after saving. "
                        f"This indicates a file I/O issue. Check experiments.json integrity."
                    )

            print(f"\n[SUCCESS] Refinement #{exp_id} completed (seed={seed})", flush=True)
            print(f"  Success rate: {exp['results']['success_rate']:.1%}", flush=True)
            print(f"  Avg reward: {exp['results']['avg_reward']:.2f}", flush=True)

        except Exception as e:
            print(f"\n[ERROR] Refinement failed for seed {seed}: {e}", flush=True)
            print("Continuing with remaining seeds...", flush=True)
            continue

    # Compute final statistics
    refinement_set = set_manager.get_refinement_set(refinement_set_id)
    stats = refinement_set['statistics']

    print(f"\n{'='*80}", flush=True)
    print(f"REFINEMENT SET #{refinement_set_id} - COMPLETE", flush=True)
    print(f"{'='*80}", flush=True)
    print_refinement_statistics(stats, parent_exp)

    return refinement_set_id


def main():
    parser = argparse.ArgumentParser(description="Run refinement set on a selected model")
    parser.add_argument("--experiment", "-e", type=int,
                       help="Parent experiment ID to refine")
    parser.add_argument("--train-steps", "-t", type=int,
                       help="Training timesteps per refinement (REQUIRED unless resuming)")
    parser.add_argument("--test-episodes", type=int, default=100,
                       help="Test episodes per refinement (default: 100)")
    parser.add_argument("--seeds", "-s", type=str,
                       default="101,202,303,404,505,606,707,808",
                       help="Comma-separated seed list (default: 8 seeds matching experiment sets)")
    parser.add_argument("--resume-set", type=int, metavar="SET_ID",
                       help="Resume an interrupted refinement set")
    parser.add_argument("--lr", type=float, default=None,
                       help="Override learning rate")
    parser.add_argument("--batch-size", type=int, default=None,
                       help="Override batch size")
    parser.add_argument("--n-epochs", type=int, default=None,
                       help="Override n_epochs")
    parser.add_argument("--clip-range", type=float, default=None,
                       help="Override clip_range")
    parser.add_argument("--scenario-level", type=int, default=None, choices=[0, 1, 2],
                       help="Override scenario level (0=Static Target, 1=Moving Target, 2=Static Obstacles)")

    args = parser.parse_args()

    # Validate arguments
    if args.resume_set:
        # Resuming - load refinement set configuration
        tracker = ExperimentTracker()
        set_manager = RefinementSetManager(tracker)
        refinement_set = set_manager.get_refinement_set(args.resume_set)

        if not refinement_set:
            print(f"[ERROR] Refinement set #{args.resume_set} not found", flush=True)
            sys.exit(1)

        parent_experiment_id = refinement_set['parent_experiment_id']
        train_steps = refinement_set['training_config']['train_steps']
        test_episodes = refinement_set['training_config']['test_episodes']
        seeds = parse_seeds(args.seeds) if args.seeds else refinement_set['training_config']['seeds']

        refinement_set_id = args.resume_set

    else:
        # New refinement set - validate required arguments
        if not args.experiment:
            print("[ERROR] --experiment is required when creating a new refinement set", flush=True)
            sys.exit(1)

        if not args.train_steps:
            print("[ERROR] --train-steps is required when creating a new refinement set", flush=True)
            sys.exit(1)

        parent_experiment_id = args.experiment
        train_steps = args.train_steps
        test_episodes = args.test_episodes
        seeds = parse_seeds(args.seeds)
        refinement_set_id = None

    # Run refinement set workflow
    try:
        final_set_id = run_refinement_set_workflow(
            parent_experiment_id=parent_experiment_id,
            train_steps=train_steps,
            test_episodes=test_episodes,
            seeds=seeds,
            refinement_set_id=refinement_set_id,
            learning_rate=args.lr,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            clip_range=args.clip_range,
            scenario_level=args.scenario_level
        )

        print(f"\n[SUCCESS] Refinement set #{final_set_id} complete!", flush=True)

    except Exception as e:
        print(f"\n[ERROR] Refinement set workflow failed: {e}", flush=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
