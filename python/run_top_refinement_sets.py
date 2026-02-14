"""
Run Refinement Sets on Top N Experiments

Combines selection of top experiments from multiple sources with multi-seed
refinement sets. Three selection modes:

1. experiments (default) - Top N individual experiments by score/success/reward
2. experiment-sets - Best experiment from each of the top N experiment sets
3. refinement-sets - Best experiment from each of the top N refinement sets (chained refinement)

Usage:
    # Mode 1: Top 5 individual experiments
    python run_top_refinement_sets.py --top 5 --train-steps 2000000

    # Mode 2: Best from top 5 experiment sets
    python run_top_refinement_sets.py --top 5 --train-steps 2000000 --source experiment-sets

    # Mode 3: Best from top 5 refinement sets (chained)
    python run_top_refinement_sets.py --top 5 --train-steps 2000000 --source refinement-sets

    # With overrides
    python run_top_refinement_sets.py --top 3 -t 2000000 --seeds 101,202,303 --lr 1e-4 --yes
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from reward_optimizer import (
    ExperimentTracker,
    ExperimentSetManager,
    RefinementSetManager,
    get_matching_pending_refinement_sets
)
from run_refinement_set import (
    parse_seeds,
    run_refinement_set_workflow,
    print_refinement_statistics
)


def calculate_combined_score(exp: Dict) -> float:
    """
    Calculate combined score (80% success + 20% normalized reward).
    Same formula as refine_top_experiments.py
    """
    success_rate = exp['results']['success_rate']
    avg_reward = exp['results'].get('avg_reward', 0.0)
    normalized_reward = max(0, min(1, (avg_reward + 20) / 120))
    return 0.8 * success_rate + 0.2 * normalized_reward


def select_from_experiments(
    tracker: ExperimentTracker,
    top_n: int,
    sort_by: str
) -> List[Dict]:
    """
    Select top N experiments by chosen metric.

    Args:
        tracker: ExperimentTracker instance
        top_n: Number of experiments to select
        sort_by: 'score' (combined), 'success', or 'reward'

    Returns:
        List of dicts with: experiment_id, experiment, source_label,
        success_rate, avg_reward, combined_score
    """
    history = tracker.get_history()

    if not history:
        return []

    # Sort by chosen metric
    if sort_by == 'score':
        sorted_exps = sorted(history, key=calculate_combined_score, reverse=True)
    elif sort_by == 'success':
        sorted_exps = sorted(history, key=lambda e: e['results']['success_rate'], reverse=True)
    elif sort_by == 'reward':
        sorted_exps = sorted(history, key=lambda e: e['results'].get('avg_reward', 0.0), reverse=True)
    else:
        raise ValueError(f"Invalid sort_by: {sort_by}")

    # Take top N
    top_experiments = sorted_exps[:top_n]

    # Format results
    results = []
    for exp in top_experiments:
        results.append({
            'experiment_id': exp['id'],
            'experiment': exp,
            'source_label': f"Exp #{exp['id']}",
            'success_rate': exp['results']['success_rate'],
            'avg_reward': exp['results']['avg_reward'],
            'combined_score': calculate_combined_score(exp)
        })

    return results


def select_from_experiment_sets(
    tracker: ExperimentTracker,
    set_manager: ExperimentSetManager,
    top_n: int
) -> List[Dict]:
    """
    Select best experiment from each of the top N experiment sets.

    Args:
        tracker: ExperimentTracker instance
        set_manager: ExperimentSetManager instance
        top_n: Number of sets to select from

    Returns:
        List of dicts with: experiment_id, experiment, source_label,
        success_rate, avg_reward, combined_score
    """
    experiment_sets = tracker.experiment_sets

    if not experiment_sets:
        return []

    # Compute fresh statistics for each set
    sets_with_stats = []
    for exp_set in experiment_sets:
        set_id = exp_set['set_id']
        stats = set_manager.compute_statistics(set_id)

        # Only include sets with completed runs
        if stats.get('completed_runs', 0) > 0:
            sets_with_stats.append({
                'set': exp_set,
                'stats': stats
            })

    if not sets_with_stats:
        return []

    # Sort by median_success_rate descending
    sets_with_stats.sort(
        key=lambda x: x['stats']['median_success_rate'],
        reverse=True
    )

    # Take top N sets
    top_sets = sets_with_stats[:top_n]

    # For each set, find best individual experiment by combined score
    results = []
    for item in top_sets:
        exp_set = item['set']
        stats = item['stats']
        set_id = exp_set['set_id']
        experiment_ids = exp_set['experiment_ids']

        if not experiment_ids:
            continue

        # Find best experiment in this set
        best_exp = None
        best_score = -float('inf')

        for exp_id in experiment_ids:
            exp = tracker.get_experiment_by_id(exp_id)
            if exp:
                score = calculate_combined_score(exp)
                if score > best_score:
                    best_score = score
                    best_exp = exp

        if best_exp:
            results.append({
                'experiment_id': best_exp['id'],
                'experiment': best_exp,
                'source_label': f"Set #{set_id} -> Exp #{best_exp['id']}",
                'success_rate': best_exp['results']['success_rate'],
                'avg_reward': best_exp['results']['avg_reward'],
                'combined_score': best_score
            })

    return results


def select_from_refinement_sets(
    tracker: ExperimentTracker,
    ref_manager: RefinementSetManager,
    top_n: int
) -> List[Dict]:
    """
    Select best experiment from each of the top N refinement sets (chained refinement).

    Args:
        tracker: ExperimentTracker instance
        ref_manager: RefinementSetManager instance
        top_n: Number of refinement sets to select from

    Returns:
        List of dicts with: experiment_id, experiment, source_label,
        success_rate, avg_reward, combined_score
    """
    refinement_sets = ref_manager.get_refinement_sets()

    if not refinement_sets:
        return []

    # Compute fresh statistics for each set
    sets_with_stats = []
    for ref_set in refinement_sets:
        set_id = ref_set['set_id']
        stats = ref_manager.compute_statistics(set_id)

        # Only include sets with completed runs
        if stats.get('completed_runs', 0) > 0:
            sets_with_stats.append({
                'set': ref_set,
                'stats': stats
            })

    if not sets_with_stats:
        return []

    # Sort by median_success_rate descending
    sets_with_stats.sort(
        key=lambda x: x['stats']['median_success_rate'],
        reverse=True
    )

    # Take top N sets
    top_sets = sets_with_stats[:top_n]

    # For each set, get best experiment via statistics.best_run
    results = []
    for item in top_sets:
        ref_set = item['set']
        stats = item['stats']
        set_id = ref_set['set_id']

        if 'best_run' in stats:
            best_run = stats['best_run']
            exp_id = best_run['experiment_id']
            exp = tracker.get_experiment_by_id(exp_id)

            if exp:
                results.append({
                    'experiment_id': exp['id'],
                    'experiment': exp,
                    'source_label': f"RefSet #{set_id} -> Exp #{exp['id']}",
                    'success_rate': exp['results']['success_rate'],
                    'avg_reward': exp['results']['avg_reward'],
                    'combined_score': calculate_combined_score(exp)
                })

    return results


def deduplicate_selections(selections: List[Dict]) -> List[Dict]:
    """
    Deduplicate selections by experiment_id, keeping higher-ranked occurrences.

    Args:
        selections: List of selection dicts

    Returns:
        Deduplicated list
    """
    seen = set()
    deduplicated = []

    for selection in selections:
        exp_id = selection['experiment_id']
        if exp_id not in seen:
            seen.add(exp_id)
            deduplicated.append(selection)

    return deduplicated




def run_top_refinement_sets(
    top_n: int,
    train_steps: int,
    test_episodes: int = 100,
    source: str = 'experiments',
    sort_by: str = 'score',
    seeds: List[int] = None,
    auto_confirm: bool = False,
    resume: bool = False,
    learning_rate: Optional[float] = None,
    batch_size: Optional[int] = None,
    n_epochs: Optional[int] = None,
    clip_range: Optional[float] = None,
    scenario_level: Optional[int] = None
) -> None:
    """
    Main workflow: select top experiments and run refinement sets on each.

    Args:
        top_n: Number of experiments/sets to select
        train_steps: Training steps per refinement (REQUIRED)
        test_episodes: Test episodes per refinement
        source: 'experiments', 'experiment-sets', or 'refinement-sets'
        sort_by: 'score', 'success', or 'reward' (only for experiments source)
        seeds: List of seeds to use (default: [101,202,303,404,505,606,707,808])
        auto_confirm: Skip confirmation prompt
        resume: Resume interrupted batch
        learning_rate: Optional learning rate override
        batch_size: Optional batch size override
        n_epochs: Optional n_epochs override
        clip_range: Optional clip_range override
        scenario_level: Optional scenario level override
    """
    if seeds is None:
        seeds = [101, 202, 303, 404, 505, 606, 707, 808]

    # Initialize managers
    tracker = ExperimentTracker()
    set_manager = ExperimentSetManager(tracker)
    ref_manager = RefinementSetManager(tracker)

    # IMPORTANT: flush=True required for real-time log visibility in frontend
    # Without it, Python uses block buffering (~4KB) when stdout is redirected
    print("="*80, flush=True)
    print("RUN REFINEMENT SETS ON TOP N EXPERIMENTS".center(80), flush=True)
    print("="*80, flush=True)
    print(f"\nSelection mode: {source}", flush=True)
    print(f"Top N: {top_n}", flush=True)
    if source == 'experiments':
        print(f"Sort by: {sort_by}", flush=True)
    print(f"Training steps per refinement: {train_steps:,}", flush=True)
    print(f"Test episodes: {test_episodes}", flush=True)
    print(f"Seeds per refinement set: {len(seeds)}", flush=True)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)

    # Select experiments based on source
    if source == 'experiments':
        selections = select_from_experiments(tracker, top_n, sort_by)
    elif source == 'experiment-sets':
        selections = select_from_experiment_sets(tracker, set_manager, top_n)
    elif source == 'refinement-sets':
        selections = select_from_refinement_sets(tracker, ref_manager, top_n)
    else:
        raise ValueError(f"Invalid source: {source}")

    if not selections:
        print(f"\n[ERROR] No experiments found for source '{source}'", flush=True)
        sys.exit(1)

    # Deduplicate
    original_count = len(selections)
    selections = deduplicate_selections(selections)
    if len(selections) < original_count:
        print(f"\n[INFO] Deduplicated: {original_count} → {len(selections)} experiments", flush=True)

    # Determine which sets to run
    matching_pending = []
    completed_set_ids = []
    if resume:
        print("\n[RESUME] Analyzing existing refinement sets...", flush=True)

        # Find sets with matching config
        matching_pending, completed_set_ids = get_matching_pending_refinement_sets(
            ref_manager,
            train_steps=train_steps,
            seeds=seeds,
            learning_rate=learning_rate,
            batch_size=batch_size,
            n_epochs=n_epochs,
            clip_range=clip_range,
            scenario_level=scenario_level
        )

        # Report mismatched sets
        all_ref_sets = ref_manager.tracker.refinement_sets
        mismatched = [
            s for s in all_ref_sets
            if s.get('training_config', {}).get('train_steps') != train_steps
            or s.get('training_config', {}).get('seeds') != seeds
        ]

        if mismatched:
            print(f"[WARNING] Skipping {len(mismatched)} sets with different config", flush=True)

        print(f"[RESUME] Found {len(completed_set_ids)} completed, {len(matching_pending)} pending/in-progress", flush=True)

        # Build list of experiments to process:
        # 1. Resume pending refinement sets first
        # 2. Create new sets for remaining selections

        # Get parent experiment IDs from pending sets
        pending_exp_ids = {rs['parent_experiment_id'] for rs in matching_pending}

        # Get parent experiment IDs from completed sets
        completed_exp_ids = set()
        for set_id in completed_set_ids:
            for ref_set in ref_manager.tracker.refinement_sets:
                if ref_set['set_id'] == set_id:
                    completed_exp_ids.add(ref_set['parent_experiment_id'])
                    break

        # Filter selections: keep only experiments NOT already processed
        selections = [s for s in selections
                      if s['experiment_id'] not in pending_exp_ids
                      and s['experiment_id'] not in completed_exp_ids]

        print(f"[RESUME] Plan: resume {len(matching_pending)} pending, create {len(selections)} new", flush=True)

        if not matching_pending and not selections:
            print("[INFO] All refinement sets already completed!", flush=True)
            sys.exit(0)
    else:
        matching_pending = []
        completed_set_ids = []

    # Display selection table
    print("\n" + "="*80, flush=True)
    print("SELECTED EXPERIMENTS FOR REFINEMENT", flush=True)
    print("="*80, flush=True)
    print(f"{'Rank':<6} {'Source':<30} {'Success':<10} {'Reward':<12} {'Score':<10}", flush=True)
    print("-" * 80, flush=True)

    for rank, selection in enumerate(selections, 1):
        print(f"{rank:<6} {selection['source_label']:<30} "
              f"{selection['success_rate']:<10.1%} "
              f"{selection['avg_reward']:<12.2f} "
              f"{selection['combined_score']:<10.3f}", flush=True)

    # Confirmation
    print(f"\n[INFO] This will create {len(selections)} refinement sets", flush=True)
    print(f"[INFO] Each set runs {len(seeds)} refinements with {train_steps:,} training steps", flush=True)
    print(f"[INFO] Total experiments: {len(selections) * len(seeds)}", flush=True)

    if not auto_confirm:
        response = input("\nProceed? (y/n): ").strip().lower()
        if response != 'y':
            print("[CANCELLED] Batch refinement cancelled by user", flush=True)
            sys.exit(0)
    else:
        print("\n[AUTO-CONFIRM] Proceeding automatically (--yes flag enabled)", flush=True)

    # Run refinement sets
    created_refinement_sets = []

    # PHASE 1: Resume pending refinement sets with STORED params
    if matching_pending:
        print("\n" + "="*80, flush=True)
        print("PHASE 1: RESUMING PENDING REFINEMENT SETS", flush=True)
        print("="*80, flush=True)

        for i, ref_set in enumerate(matching_pending, 1):
            set_id = ref_set['set_id']
            exp_id = ref_set['parent_experiment_id']

            # Get parent experiment for display
            exp = tracker.get_experiment_by_id(exp_id)
            if not exp:
                print(f"[ERROR] Parent experiment #{exp_id} not found, skipping", flush=True)
                continue

            print(f"\n{'='*80}", flush=True)
            print(f"RESUMING SET {i}/{len(matching_pending)} - RefinementSet #{set_id}", flush=True)
            print(f"{'='*80}", flush=True)

            print(f"\nParent experiment #{exp_id}:", flush=True)
            print(f"  Success rate: {exp['results']['success_rate']:.1%}", flush=True)
            print(f"  Avg reward: {exp['results']['avg_reward']:.2f}", flush=True)
            print(f"  Using STORED parameters from refinement set #{set_id}", flush=True)

            # Extract stored config
            config = ref_set['training_config']

            try:
                # Update status to in_progress
                ref_manager.update_set_status(set_id, 'in_progress')

                # Resume with STORED parameters
                result_id = run_refinement_set_workflow(
                    parent_experiment_id=exp_id,
                    refinement_set_id=set_id,  # Resume existing set
                    # USE STORED CONFIG, NOT CLI PARAMS
                    train_steps=config['train_steps'],
                    test_episodes=config.get('test_episodes', 100),
                    seeds=config['seeds'],
                    learning_rate=config.get('learning_rate'),
                    batch_size=config.get('batch_size'),
                    n_epochs=config.get('n_epochs'),
                    clip_range=config.get('clip_range'),
                    scenario_level=config.get('scenario_level')
                )

                # Update status to completed
                ref_manager.update_set_status(result_id, 'completed')

                created_refinement_sets.append({
                    'parent_id': exp_id,
                    'refinement_set_id': result_id,
                    'source_label': f"Exp #{exp_id} (resumed)"
                })

                print(f"\n[SUCCESS] Refinement set #{result_id} completed", flush=True)

            except Exception as e:
                print(f"\n[ERROR] Resume failed: {e}", flush=True)
                import traceback
                traceback.print_exc()
                # Keep status as in_progress for future resume
                continue

    # PHASE 2: Create new refinement sets
    if selections:
        print("\n" + "="*80, flush=True)
        print("PHASE 2: CREATING NEW REFINEMENT SETS", flush=True)
        print("="*80, flush=True)

        for i, selection in enumerate(selections, 1):
            exp_id = selection['experiment_id']
            exp = selection['experiment']
            source_label = selection['source_label']

            print(f"\n{'='*80}", flush=True)
            print(f"REFINEMENT SET {i}/{len(selections)} - {source_label}", flush=True)
            print(f"{'='*80}", flush=True)

            print(f"\nParent experiment #{exp_id}:", flush=True)
            print(f"  Source: {source_label}", flush=True)
            print(f"  Success rate: {exp['results']['success_rate']:.1%}", flush=True)
            print(f"  Avg reward: {exp['results']['avg_reward']:.2f}", flush=True)

            try:
                # Create new refinement set
                set_id = run_refinement_set_workflow(
                    parent_experiment_id=exp_id,
                    train_steps=train_steps,
                    test_episodes=test_episodes,
                    seeds=seeds,
                    refinement_set_id=None,  # New set
                    learning_rate=learning_rate,
                    batch_size=batch_size,
                    n_epochs=n_epochs,
                    clip_range=clip_range,
                    scenario_level=scenario_level
                )

                # Status is automatically set to 'completed' by run_refinement_set_workflow()
                # via add_experiment_to_refinement_set() when all experiments finish

                created_refinement_sets.append({
                    'parent_id': exp_id,
                    'refinement_set_id': set_id,
                    'source_label': source_label
                })

                print(f"\n[SUCCESS] Refinement set #{set_id} completed for {source_label}", flush=True)

            except Exception as e:
                print(f"\n[ERROR] Refinement set failed for {source_label}: {e}", flush=True)
                import traceback
                traceback.print_exc()
                continue

    # Final summary
    print("\n" + "="*80, flush=True)
    print("BATCH REFINEMENT COMPLETE", flush=True)
    print("="*80, flush=True)

    if not created_refinement_sets:
        print("[ERROR] No refinement sets were successfully created!", flush=True)
        sys.exit(1)

    print(f"\nCreated {len(created_refinement_sets)} refinement sets:", flush=True)
    print(f"\n{'Parent':<25} {'RefSet':<10} {'Parent->Median':<20} {'Improvement':<15}", flush=True)
    print("-" * 80, flush=True)

    # Reload tracker to get latest statistics
    tracker.load()

    for item in created_refinement_sets:
        parent_id = item['parent_id']
        ref_set_id = item['refinement_set_id']
        source_label = item['source_label']

        # Get parent experiment
        parent_exp = tracker.get_experiment_by_id(parent_id)
        parent_success = parent_exp['results']['success_rate']
        parent_reward = parent_exp['results']['avg_reward']

        # Get refinement set statistics
        ref_set = ref_manager.get_refinement_set(ref_set_id)
        if ref_set and ref_set['statistics']:
            stats = ref_set['statistics']
            median_success = stats.get('median_success_rate', 0.0)
            median_reward = stats.get('median_avg_reward', 0.0)

            # Calculate improvement
            success_improvement = median_success - parent_success
            reward_improvement = median_reward - parent_reward

            success_str = f"{parent_success:.1%}->{median_success:.1%}"
            improvement_str = f"{success_improvement:+.1%} / {reward_improvement:+.2f}"

            print(f"{source_label:<25} #{ref_set_id:<9} {success_str:<20} {improvement_str:<15}", flush=True)
        else:
            print(f"{source_label:<25} #{ref_set_id:<9} {'N/A':<20} {'N/A':<15}", flush=True)

    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("\nUse compare_refinement_sets.py to view detailed comparisons", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Run refinement sets on top N experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Selection Modes:
  experiments (default)  - Top N individual experiments by score/success/reward
  experiment-sets        - Best from each of the top N experiment sets
  refinement-sets        - Best from each of the top N refinement sets (chained)

Examples:
  # Mode 1: Top 5 individual experiments
  python run_top_refinement_sets.py --top 5 --train-steps 2000000

  # Mode 2: Best from top 5 experiment sets
  python run_top_refinement_sets.py --top 5 --train-steps 2000000 --source experiment-sets

  # Mode 3: Best from top 5 refinement sets (chained)
  python run_top_refinement_sets.py --top 5 --train-steps 2000000 --source refinement-sets

  # With custom seeds and PPO overrides
  python run_top_refinement_sets.py --top 3 -t 2000000 --seeds 101,202,303 --lr 1e-4 --yes

  # Resume interrupted batch
  python run_top_refinement_sets.py --top 5 -t 2000000 --resume
        """
    )

    # Required arguments
    parser.add_argument('--top', '-n', type=int, required=True,
                       help='Number of top experiments/sets to select (REQUIRED)')
    parser.add_argument('--train-steps', '-t', type=int, required=True,
                       help='Training timesteps per refinement (REQUIRED)')

    # Selection mode
    parser.add_argument('--source', type=str, default='experiments',
                       choices=['experiments', 'experiment-sets', 'refinement-sets'],
                       help='Selection source (default: experiments)')
    parser.add_argument('--sort-by', '-s', type=str, default='score',
                       choices=['score', 'success', 'reward'],
                       help='Sort metric for experiments source (default: score)')

    # Training configuration
    parser.add_argument('--test-episodes', type=int, default=100,
                       help='Test episodes per refinement (default: 100)')
    parser.add_argument('--seeds', type=str,
                       default='101,202,303,404,505,606,707,808',
                       help='Comma-separated seed list (default: 8 seeds)')

    # PPO hyperparameter overrides
    parser.add_argument('--lr', type=float, default=None,
                       help='Override learning rate')
    parser.add_argument('--batch-size', type=int, default=None,
                       help='Override batch size')
    parser.add_argument('--n-epochs', type=int, default=None,
                       help='Override n_epochs')
    parser.add_argument('--clip-range', type=float, default=None,
                       help='Override clip_range')
    parser.add_argument('--scenario-level', type=int, default=None, choices=[0, 1, 2],
                       help='Override scenario level (0=Static Target, 1=Moving Target, 2=Static Obstacles)')

    # Workflow control
    parser.add_argument('--yes', '-y', action='store_true',
                       help='Auto-confirm without prompting')
    parser.add_argument('--resume', action='store_true',
                       help='Resume interrupted batch using batch_refinement_progress.json')

    args = parser.parse_args()

    # Validate arguments
    if args.top < 1:
        print("[ERROR] --top must be at least 1", flush=True)
        sys.exit(1)

    if args.train_steps < 10000:
        print("[ERROR] --train-steps must be at least 10000", flush=True)
        sys.exit(1)

    # Parse seeds
    seeds = parse_seeds(args.seeds)

    # Run workflow
    try:
        run_top_refinement_sets(
            top_n=args.top,
            train_steps=args.train_steps,
            test_episodes=args.test_episodes,
            source=args.source,
            sort_by=args.sort_by,
            seeds=seeds,
            auto_confirm=args.yes,
            resume=args.resume,
            learning_rate=args.lr,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            clip_range=args.clip_range,
            scenario_level=args.scenario_level
        )

    except Exception as e:
        print(f"\n[ERROR] Batch refinement workflow failed: {e}", flush=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
