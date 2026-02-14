"""
Compare experiment sets side-by-side

Usage:
    python compare_experiment_sets.py --sets 1 2 3
    python compare_experiment_sets.py --all --sort-by median_success
    python compare_experiment_sets.py --sets 1 2 3 --export comparison.csv
"""

import argparse
import csv
import sys
from typing import List, Dict, Optional
from reward_optimizer import ExperimentTracker, ExperimentSetManager


def format_percentage(value: float, std: Optional[float] = None) -> str:
    """Format percentage with optional std deviation"""
    if std is not None:
        return f"{value*100:.1f}% ± {std*100:.1f}%"
    return f"{value*100:.1f}%"


def format_float(value: float, std: Optional[float] = None) -> str:
    """Format float with optional std deviation"""
    if std is not None:
        return f"{value:.2f} ± {std:.2f}"
    return f"{value:.2f}"


def print_comparison_table(sets_data: List[Dict]) -> None:
    """Print formatted comparison table"""
    if not sets_data:
        print("No experiment sets to compare")
        return

    # Column widths
    col_widths = {
        'set_id': 8,
        'name': 30,
        'median_success': 20,
        'median_reward': 20,
        'std_dev_sr': 12,
        'status': 12
    }

    # Header
    print("="*120)
    print(f"{'Set ID':<{col_widths['set_id']}} "
          f"{'Name':<{col_widths['name']}} "
          f"{'Median Success':<{col_widths['median_success']}} "
          f"{'Median Reward':<{col_widths['median_reward']}} "
          f"{'Std Dev SR':<{col_widths['std_dev_sr']}} "
          f"{'Status':<{col_widths['status']}}")
    print("="*120)

    # Rows
    for s in sets_data:
        stats = s.get('statistics', {})
        set_id = s['set_id']
        name = s['name'][:col_widths['name']-3] + "..." if len(s['name']) > col_widths['name'] else s['name']
        status = s['status']

        if stats.get('completed_runs', 0) > 0:
            median_success = format_percentage(
                stats['median_success_rate'],
                stats.get('std_dev_success_rate')
            )
            median_reward = format_float(
                stats['median_avg_reward'],
                stats.get('std_dev_avg_reward')
            )
            std_dev_sr = f"{stats.get('std_dev_success_rate', 0.0):.3f}"
        else:
            median_success = "N/A"
            median_reward = "N/A"
            std_dev_sr = "N/A"

        print(f"{set_id:<{col_widths['set_id']}} "
              f"{name:<{col_widths['name']}} "
              f"{median_success:<{col_widths['median_success']}} "
              f"{median_reward:<{col_widths['median_reward']}} "
              f"{std_dev_sr:<{col_widths['std_dev_sr']}} "
              f"{status:<{col_widths['status']}}")

    print("="*120)

    # Find best set
    completed_sets = [s for s in sets_data if s.get('statistics', {}).get('completed_runs', 0) > 0]
    if completed_sets:
        best_set = max(completed_sets, key=lambda s: s['statistics']['median_success_rate'])
        print(f"\nBest Set: #{best_set['set_id']} ({best_set['name']})")
        stats = best_set['statistics']
        print(f"  Median success rate: {stats['median_success_rate']:.1%}")
        print(f"  Standard deviation: {stats['std_dev_success_rate']:.3f} "
              f"({'low' if stats['std_dev_success_rate'] < 0.05 else 'moderate' if stats['std_dev_success_rate'] < 0.10 else 'high'} variance)")


def print_parameter_differences(sets_data: List[Dict]) -> None:
    """Print parameter differences between sets"""
    if len(sets_data) < 2:
        return

    print("\n" + "="*120)
    print("PARAMETER DIFFERENCES")
    print("="*120)

    # Collect all parameter keys
    all_params = set()
    for s in sets_data:
        all_params.update(s['reward_params'].keys())

    # Find which parameters vary across sets
    varying_params = []
    for param in sorted(all_params):
        values = [s['reward_params'].get(param) for s in sets_data]
        if len(set(values)) > 1:  # Parameter has different values
            varying_params.append(param)

    if not varying_params:
        print("All sets use identical parameters")
        return

    print(f"\nVarying parameters ({len(varying_params)}):")
    for param in varying_params:
        print(f"\n  {param}:")
        for s in sets_data:
            value = s['reward_params'].get(param, 'N/A')
            print(f"    Set #{s['set_id']}: {value}")


def export_to_csv(sets_data: List[Dict], output_path: str) -> None:
    """Export comparison to CSV file"""
    if not sets_data:
        print("No data to export")
        return

    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)

        # Header
        header = [
            'Set ID', 'Name', 'Status', 'Created At',
            'Train Steps', 'Test Episodes', 'Seeds',
            'Completed Runs', 'Total Runs',
            'Median Success Rate', 'Std Dev Success Rate',
            'Median Avg Reward', 'Std Dev Avg Reward',
            'Median Avg Length', 'Std Dev Avg Length',
            'Best Run ID', 'Best Run Success Rate',
            'Worst Run ID', 'Worst Run Success Rate'
        ]

        # Add parameter columns (using first set as reference)
        if sets_data:
            param_names = sorted(sets_data[0]['reward_params'].keys())
            header.extend([f'Param: {p}' for p in param_names])

        writer.writerow(header)

        # Rows
        for s in sets_data:
            stats = s.get('statistics', {})
            config = s['training_config']

            row = [
                s['set_id'],
                s['name'],
                s['status'],
                s['created_at'],
                config['train_steps'],
                config['test_episodes'],
                ';'.join(map(str, config['seeds'])),
                stats.get('completed_runs', 0),
                stats.get('total_runs', 0),
                stats.get('median_success_rate', ''),
                stats.get('std_dev_success_rate', ''),
                stats.get('median_avg_reward', ''),
                stats.get('std_dev_avg_reward', ''),
                stats.get('median_avg_length', ''),
                stats.get('std_dev_avg_length', ''),
                stats.get('best_run', {}).get('experiment_id', ''),
                stats.get('best_run', {}).get('success_rate', ''),
                stats.get('worst_run', {}).get('experiment_id', ''),
                stats.get('worst_run', {}).get('success_rate', '')
            ]

            # Add parameter values
            for param in param_names:
                row.append(s['reward_params'].get(param, ''))

            writer.writerow(row)

    print(f"\n[SUCCESS] Exported comparison to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare experiment sets")
    parser.add_argument("--sets", type=int, nargs='+', metavar='SET_ID',
                       help="Experiment set IDs to compare (e.g., --sets 1 2 3)")
    parser.add_argument("--all", action="store_true",
                       help="Compare all experiment sets")
    parser.add_argument("--sort-by", type=str, default="set_id",
                       choices=['set_id', 'median_success', 'median_reward', 'created_at'],
                       help="Sort sets by (default: set_id)")
    parser.add_argument("--export", type=str, metavar='CSV_FILE',
                       help="Export comparison to CSV file")
    parser.add_argument("--show-params", action="store_true",
                       help="Show parameter differences")

    args = parser.parse_args()

    if not args.sets and not args.all:
        print("[ERROR] Must specify either --sets or --all")
        parser.print_help()
        sys.exit(1)

    # Initialize managers
    tracker = ExperimentTracker()
    set_manager = ExperimentSetManager(tracker)

    # Determine which sets to compare
    if args.all:
        set_ids = [s['set_id'] for s in tracker.experiment_sets]
        if not set_ids:
            print("No experiment sets found in database")
            sys.exit(0)
        print(f"Comparing all {len(set_ids)} experiment sets")
    else:
        set_ids = args.sets

    # Load sets
    sets_data = []
    for set_id in set_ids:
        experiment_set = set_manager.get_set(set_id)
        if experiment_set:
            sets_data.append(experiment_set)
        else:
            print(f"[WARNING] Experiment set #{set_id} not found, skipping")

    if not sets_data:
        print("No valid experiment sets to compare")
        sys.exit(1)

    # Sort sets
    if args.sort_by == 'median_success':
        sets_data.sort(
            key=lambda s: s.get('statistics', {}).get('median_success_rate', -1),
            reverse=True
        )
    elif args.sort_by == 'median_reward':
        sets_data.sort(
            key=lambda s: s.get('statistics', {}).get('median_avg_reward', -999),
            reverse=True
        )
    elif args.sort_by == 'created_at':
        sets_data.sort(key=lambda s: s['created_at'])
    else:  # set_id
        sets_data.sort(key=lambda s: s['set_id'])

    # Display comparison
    print_comparison_table(sets_data)

    if args.show_params:
        print_parameter_differences(sets_data)

    # Export if requested
    if args.export:
        export_to_csv(sets_data, args.export)


if __name__ == "__main__":
    main()
