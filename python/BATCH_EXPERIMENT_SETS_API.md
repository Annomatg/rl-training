# Batch Experiment Sets - API Documentation

## Overview

**Script:** `run_batch_experiment_sets.py`
**Purpose:** Run X experiment sets overnight with Bayesian Optimization learning ONLY from experiment sets
**Data Storage:** `experiments.json` (same file as individual experiments)
**Key Feature:** Statistical robustness through multi-seed execution with isolated set-level optimization

## Core Concepts

### Experiment Set vs Individual Experiment

| Feature | Individual Experiment | Experiment Set |
|---------|----------------------|----------------|
| **Seeds** | Single seed | Multiple seeds (default: 8) |
| **Statistics** | Single run results | Median across runs (robust to variance) |
| **Purpose** | Fast exploration | Robust validation |
| **Variance** | High (PPO randomness) | Low (median reduces noise) |
| **Optimization** | Used by run_batch_optimization.py | Used by run_batch_experiment_sets.py |

### Isolated Optimization

**Critical Design Decision:** The Bayesian Optimizer learns ONLY from experiment sets, NOT individual experiments.

**Why:**
- Single experiments have high variance due to PPO randomness
- Only set median statistics provide reliable optimization signals
- Prevents noise contamination in the optimizer
- Ensures all training data has the same reliability level

**How it works:**
```python
# Convert experiment sets to optimizer-compatible format
def convert_sets_to_optimizer_history(set_manager):
    history = []
    for exp_set in completed_sets:
        history.append({
            'id': f"set_{exp_set['set_id']}",
            'parameters': exp_set['reward_params'],
            'results': {
                'success_rate': stats['median_success_rate'],  # Uses median
                'avg_reward': stats['median_avg_reward']        # Uses median
            }
        })
    return history
```

## CLI Interface

### Command Line Arguments

```bash
python run_batch_experiment_sets.py [OPTIONS]
```

| Argument | Short | Type | Default | Description |
|----------|-------|------|---------|-------------|
| `--num-sets` | `-n` | int | 10 | Number of experiment sets to run |
| `--train-steps` | `-t` | int | 1000000 | Training steps per experiment |
| `--test-episodes` | `-e` | int | 100 | Test episodes per experiment |
| `--seeds` | `-s` | string | "101,202,303,404,505,606,707,808" | Comma-separated seed list |
| `--resume` | `-r` | flag | False | Resume interrupted batch (skip completed sets) |
| `--name-prefix` | - | string | "batch_set" | Prefix for set names |

### Example Commands

```bash
# Standard overnight run (10 sets × 8 seeds = 80 experiments)
python run_batch_experiment_sets.py --num-sets 10

# Fast test (3 sets × 3 seeds = 9 experiments)
python run_batch_experiment_sets.py --num-sets 3 --seeds 101,202,303 --train-steps 200000

# Resume interrupted batch
python run_batch_experiment_sets.py --num-sets 10 --resume

# Long training run with custom naming
python run_batch_experiment_sets.py --num-sets 20 --train-steps 2000000 --name-prefix "vehicle_v2"
```

## Data Structures

### experiments.json Structure

```json
{
  "experiment_history": [
    {
      "id": 222,
      "timestamp": "2026-01-31T20:33:35",
      "parameters": { "progress_weight": 2.6759, "..." },
      "results": {
        "success_rate": 0.02,
        "avg_reward": -184.68,
        "std_reward": 249.17,
        "avg_length": 771.6,
        "n_episodes": 50
      },
      "model_path": "models/20260131_203335/model.zip",
      "seed": 101,
      "experiment_set_id": 6
    }
  ],
  "experiment_sets": [
    {
      "set_id": 6,
      "name": "batch_set_6",
      "created_at": "2026-01-31T20:32:45",
      "reward_params": { "progress_weight": 2.6759, "..." },
      "training_config": {
        "train_steps": 50000,
        "test_episodes": 50,
        "seeds": [101, 202]
      },
      "experiment_ids": [222, 223],
      "statistics": {
        "median_success_rate": 0.06,
        "median_avg_reward": -97.90,
        "median_avg_length": 760.5,
        "std_dev_success_rate": 0.040,
        "std_dev_avg_reward": 86.77,
        "std_dev_avg_length": 11.1,
        "completed_runs": 2,
        "total_runs": 2,
        "best_run": {
          "experiment_id": 223,
          "success_rate": 0.10,
          "avg_reward": -11.13
        },
        "worst_run": {
          "experiment_id": 222,
          "success_rate": 0.02,
          "avg_reward": -184.68
        }
      },
      "status": "completed"
    }
  ],
  "best_experiment": { "..." }
}
```

### Experiment Set Schema

```typescript
interface ExperimentSet {
  set_id: number;                    // Unique set ID
  name: string;                      // User-friendly name (e.g., "batch_set_6")
  created_at: string;                // ISO timestamp
  reward_params: {                   // Reward parameters used for all experiments in this set
    progress_weight: number;
    speed_bonus_factor: number;
    // ... 16 total parameters
  };
  training_config: {
    train_steps: number;             // Training timesteps per experiment
    test_episodes: number;           // Test episodes per experiment
    seeds: number[];                 // List of seeds used
  };
  experiment_ids: number[];          // IDs of experiments in this set
  statistics: ExperimentSetStatistics;
  status: "pending" | "in_progress" | "completed";
}

interface ExperimentSetStatistics {
  median_success_rate: number;      // Median across all runs (0.0-1.0)
  median_avg_reward: number;        // Median reward across all runs
  median_avg_length: number;        // Median episode length
  std_dev_success_rate: number;     // Standard deviation of success rates
  std_dev_avg_reward: number;       // Standard deviation of rewards
  std_dev_avg_length: number;       // Standard deviation of episode lengths
  completed_runs: number;           // Number of completed experiments
  total_runs: number;               // Total expected experiments
  best_run: {
    experiment_id: number;
    success_rate: number;
    avg_reward: number;
  };
  worst_run: {
    experiment_id: number;
    success_rate: number;
    avg_reward: number;
  };
}
```

### Individual Experiment Schema (with set linking)

```typescript
interface Experiment {
  id: number;
  timestamp: string;
  parameters: RewardParameters;
  results: {
    success_rate: number;           // 0.0-1.0
    avg_reward: number;
    std_reward: number;
    avg_length: number;
    n_episodes: number;
  };
  model_path: string;
  seed?: number;                    // Optional: seed used for this experiment
  experiment_set_id?: number;       // Optional: links to parent set
}
```

## Workflow

### Batch Execution Flow

```
1. Initialize
   ├─ Load reward_config.json (parameter ranges)
   ├─ Create ExperimentTracker (loads experiments.json)
   ├─ Create ExperimentSetManager
   └─ Create BayesianOptimizer

2. For each set (1 to num_sets):
   ├─ Get completed sets history
   ├─ Convert sets to optimizer format (median statistics)
   ├─ Suggest next parameters
   │  ├─ First set: Use midpoint parameters
   │  ├─ Sets 2-3: Random search (not enough data)
   │  └─ Set 4+: Bayesian Optimization (GP with hybrid sampling)
   │
   ├─ Create experiment set in experiments.json
   │
   ├─ For each seed:
   │  ├─ Generate RewardCalculator.cs
   │  ├─ Build C# DLL
   │  ├─ Train model
   │  ├─ Test model
   │  ├─ Save experiment to experiments.json
   │  └─ Link experiment to set
   │
   ├─ Compute set statistics (median, std_dev, best/worst)
   ├─ Mark set as completed
   └─ Update best set tracker

3. Final Report
   ├─ Reload experiments.json (fresh data)
   ├─ Rank all completed sets by combined score
   ├─ Display top 5 sets
   └─ Show best set's parameters
```

### Set Status Progression

```
pending → in_progress → completed
```

- **pending**: Set created, no experiments yet
- **in_progress**: Some experiments completed, not all
- **completed**: All experiments finished, statistics computed

### Resume Logic

When `--resume` flag is used:

```python
1. Load existing experiment_sets from experiments.json
2. Identify completed sets (status == 'completed')
3. Calculate sets to run:
   - Skip completed sets
   - Run pending/in_progress sets
   - Create new sets if needed to reach num_sets total
```

## Scoring and Ranking

### Combined Score Formula

```python
def calculate_set_score(exp_set):
    success_rate = exp_set['statistics']['median_success_rate']
    avg_reward = exp_set['statistics']['median_avg_reward']

    # Normalize reward to 0-1 range
    # Typical range: -20 (failed) to 100 (successful)
    normalized_reward = max(0, min(1, (avg_reward + 20) / 120))

    # Combined score: 80% success + 20% reward
    return 0.8 * success_rate + 0.2 * normalized_reward
```

**Why this weighting?**
- Success rate is the primary metric (80%)
- Average reward is secondary for tie-breaking (20%)
- Same formula used across all optimization tools

### Ranking Sets

Sets are ranked by combined score in descending order for the final report.

## Output Formats

### Progress Display (During Execution)

```
================================================================================
                    BATCH EXPERIMENT SETS - SET 4/10
================================================================================

Using Bayesian Optimization (learning from 3 completed sets)

Suggested parameters:
  progress_weight: 1.7523
  speed_bonus_factor: 0.0145
  alignment_threshold: 0.7234
  ...

[run_experiment_set_workflow output with individual seed progress]

================================================================================
EXPERIMENT SET #7 - COMPLETE
================================================================================

Statistics (across 8 runs):
  Median success rate: 47.5% (std: 0.032)
  Median avg reward: 24.12 (std: 1.87)

Overall Progress: [########------------------------------------] 40% (4/10 sets)
Best Set So Far: #7 - 47.5% success, 24.12 reward
```

### Final Report

```
================================================================================
                    BATCH EXPERIMENT SETS COMPLETE
================================================================================

=== TOP 5 EXPERIMENT SETS ===
Rank   Set ID   Med Success     Med Reward      Score      Name
--------------------------------------------------------------------------------
1      #7       47.5%           24.12           0.428      batch_set_7
2      #4       45.0%           22.45           0.405      batch_set_4
3      #9       42.5%           23.10           0.386      batch_set_9
4      #2       40.0%           21.50           0.363      batch_set_2
5      #6       38.5%           20.80           0.350      batch_set_6

=== BEST EXPERIMENT SET: #7 ===
Name: batch_set_7
Score: 0.428

Statistics (across 8 runs):
  Median success rate: 47.5% (std: 0.032)
  Median avg reward: 24.12 (std: 1.87)
  Best run: Experiment #58 (52.0% success)
  Worst run: Experiment #54 (43.0% success)

Best parameters:
  progress_weight: 1.7523
  speed_bonus_factor: 0.0145
  alignment_threshold: 0.7234
  ...

Completed at: 2026-01-31 08:45:32
Results saved to: experiments.json
```

## Frontend/Backend Integration Points

### REST API Endpoints (Recommendations)

```typescript
// List all experiment sets
GET /api/experiment-sets
Response: {
  sets: ExperimentSet[],
  total: number
}

// Get specific experiment set with statistics
GET /api/experiment-sets/{set_id}
Response: ExperimentSet

// Get experiments in a set
GET /api/experiment-sets/{set_id}/experiments
Response: {
  set: ExperimentSet,
  experiments: Experiment[]
}

// Compare multiple sets
GET /api/experiment-sets/compare?ids=1,2,3
Response: {
  sets: ExperimentSet[],
  comparison: {
    best_set: ExperimentSet,
    parameter_differences: ParameterComparison[]
  }
}

// Start batch run (async)
POST /api/experiment-sets/batch
Body: {
  num_sets: number,
  train_steps: number,
  test_episodes: number,
  seeds: number[],
  name_prefix: string
}
Response: {
  task_id: string,
  estimated_duration: string
}

// Get batch run status
GET /api/experiment-sets/batch/{task_id}
Response: {
  status: "running" | "completed" | "failed",
  progress: {
    current_set: number,
    total_sets: number,
    current_seed: number,
    total_seeds: number
  },
  best_set_so_far?: ExperimentSet
}

// Resume interrupted batch
POST /api/experiment-sets/batch/resume
Body: {
  num_sets: number,
  train_steps: number,
  test_episodes: number,
  seeds: number[]
}
```

### UI Components (Recommendations)

#### 1. Experiment Sets List View
```
- Table with columns: Set ID, Name, Status, Median Success, Median Reward, Score, Completed Runs, Created At
- Filter by status (completed, in_progress, pending)
- Sort by: score, success rate, reward, date
- Search by name
- Click row to view details
```

#### 2. Experiment Set Detail View
```
- Set metadata (ID, name, created_at, status)
- Training config (steps, episodes, seeds)
- Statistics summary card:
  - Median success rate with std dev
  - Median reward with std dev
  - Median episode length with std dev
- Best/worst run indicators
- Link to view all experiments in set
- Parameter values display
- Chart: Success rate distribution across runs
- Chart: Reward distribution across runs
```

#### 3. Batch Run Dashboard
```
- Start new batch form:
  - Number of sets slider
  - Training steps input
  - Test episodes input
  - Seeds input (comma-separated)
  - Name prefix input
  - Resume checkbox
- Active batch status:
  - Progress bar (overall sets)
  - Current set progress (seeds)
  - Best set so far
  - Estimated time remaining
  - Cancel button
- Recent batches list
```

#### 4. Set Comparison View
```
- Select multiple sets (checkbox multi-select)
- Side-by-side comparison table:
  - Statistics comparison
  - Parameter differences highlighted
  - Score ranking
- Export to CSV button
- Visualization:
  - Bar chart: success rates
  - Line chart: parameter values
```

### WebSocket Events (Real-time Updates)

```typescript
// Subscribe to batch run updates
socket.on('batch_run:progress', (data) => {
  current_set: number,
  total_sets: number,
  current_seed: number,
  total_seeds: number,
  best_set_id: number,
  best_score: number
});

socket.on('batch_run:set_completed', (data) => {
  set_id: number,
  set: ExperimentSet,
  is_new_best: boolean
});

socket.on('batch_run:completed', (data) => {
  total_sets: number,
  best_set: ExperimentSet,
  top_5: ExperimentSet[]
});

socket.on('batch_run:error', (data) => {
  error: string,
  set_id: number
});
```

## Python API (Backend Integration)

### Reading Experiment Sets

```python
from reward_optimizer import ExperimentTracker, ExperimentSetManager

# Initialize
tracker = ExperimentTracker()  # Loads experiments.json
set_manager = ExperimentSetManager(tracker)

# Get all sets
all_sets = tracker.experiment_sets

# Get specific set with statistics
exp_set = set_manager.get_set(set_id=7)
# Returns: Dict with 'statistics' computed

# Get completed sets only
completed_sets = [s for s in tracker.experiment_sets if s['status'] == 'completed']

# Get experiments in a set
set_data = set_manager.get_set(set_id=7)
experiment_ids = set_data['experiment_ids']
experiments = [tracker.get_experiment_by_id(exp_id) for exp_id in experiment_ids]

# Compare multiple sets
comparison = set_manager.compare_sets([1, 2, 3])
# Returns: {'sets': [...], 'comparison_count': 3}
```

### Starting a Batch Run (Async)

```python
import subprocess
import threading

def run_batch_async(num_sets, train_steps, test_episodes, seeds, name_prefix, task_id):
    """Run batch in background thread"""
    cmd = [
        'python', 'run_batch_experiment_sets.py',
        '--num-sets', str(num_sets),
        '--train-steps', str(train_steps),
        '--test-episodes', str(test_episodes),
        '--seeds', ','.join(map(str, seeds)),
        '--name-prefix', name_prefix
    ]

    # Run and capture output for progress updates
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1
    )

    # Parse output and emit WebSocket events
    for line in process.stdout:
        if 'BATCH EXPERIMENT SETS - SET' in line:
            # Extract set number and emit progress
            emit_progress_event(task_id, line)
        elif 'EXPERIMENT SET #' in line and 'COMPLETE' in line:
            # Set completed, reload and emit
            emit_set_completed_event(task_id, line)

    process.wait()
    emit_batch_completed_event(task_id)

# Start async
thread = threading.Thread(
    target=run_batch_async,
    args=(num_sets, train_steps, test_episodes, seeds, name_prefix, task_id)
)
thread.start()
```

## Statistics Calculations

### Median vs Mean

**Why median?**
- Robust to outliers (PPO can produce extreme variance)
- Better represents "typical" performance
- Not skewed by one very good or very bad run

### Standard Deviation

Shows consistency across seeds:
- **Low std_dev** = Consistent performance (good!)
- **High std_dev** = Inconsistent performance (unreliable parameters)

Example:
```
Set A: median=45%, std_dev=0.02  (Consistent: 43%-47%)
Set B: median=45%, std_dev=0.15  (Inconsistent: 30%-60%)
→ Choose Set A (more reliable)
```

## Timing Estimates

### Training Duration (Approximate)

**Per experiment:**
- 50k steps: ~1 minute
- 200k steps: ~3-4 minutes
- 1M steps: ~15-20 minutes
- 2M steps: ~30-40 minutes

**Batch run examples:**
- 3 sets × 3 seeds × 200k steps = 9 experiments × 4 min = ~35-40 minutes
- 10 sets × 8 seeds × 1M steps = 80 experiments × 18 min = ~24 hours
- 20 sets × 8 seeds × 2M steps = 160 experiments × 35 min = ~93 hours

**Note:** Actual duration depends on hardware (GPU, CPU cores, RAM).

## Error Handling

### Common Errors

```python
# Invalid seed format
Error: Invalid seed format: abc,def
Expected format: 101,202,303,404

# Insufficient arguments
Error: --num-sets must be at least 1
Error: --train-steps must be at least 10000
Error: --test-episodes must be at least 10

# DLL build failure
[ERROR] Experiment set #3 failed: Build failed
Continuing with next set...

# Experiment failure (continues with remaining)
[ERROR] Experiment failed for seed 303: Training timeout
Continuing with remaining seeds...
```

### Graceful Degradation

- If one experiment fails, continue with remaining seeds
- If one set fails, continue with remaining sets
- All completed work is saved to experiments.json
- Use `--resume` to continue interrupted batches

## Best Practices

### For Backend Developers

1. **Always reload tracker before reading sets**
   ```python
   tracker = ExperimentTracker()  # Reloads from disk
   set_manager = ExperimentSetManager(tracker)
   ```

2. **Use median statistics for comparisons**
   ```python
   # Good
   best_set = max(sets, key=lambda s: s['statistics']['median_success_rate'])

   # Bad - don't use individual experiments for set comparison
   best_set = max(sets, key=lambda s: max(s['experiment_ids']))
   ```

3. **Handle incomplete sets**
   ```python
   if exp_set['status'] != 'completed':
       # Show partial statistics or mark as "in progress"
       completed = exp_set['statistics'].get('completed_runs', 0)
       total = exp_set['training_config']['seeds']
   ```

### For Frontend Developers

1. **Poll for updates during batch runs**
   - Poll every 10-30 seconds
   - Show progress bar based on completed sets
   - Display current best set

2. **Highlight statistical significance**
   - Show confidence intervals (median ± std_dev)
   - Visual indicators for low variance (reliable)

3. **Enable set comparison**
   - Multi-select sets
   - Highlight parameter differences
   - Show which performed better

4. **Provide filtering and sorting**
   - Filter: completed sets, high success rate (>40%), recent (last 7 days)
   - Sort: by score, by success, by date

## Comparison with Other Tools

| Tool | Optimization | Seeds | Purpose |
|------|-------------|-------|---------|
| `run_batch_optimization.py` | Individual experiments | 1 | Fast exploration |
| `run_experiment_set.py` | Manual (user provides params) | Multiple | Manual validation |
| **`run_batch_experiment_sets.py`** | **Set-level (isolated)** | **Multiple** | **Automated robust optimization** |

## Related Scripts

```bash
# View all experiment sets
python compare_experiment_sets.py --all --sort-by median_success

# Compare specific sets
python compare_experiment_sets.py --sets 1 2 3 --show-params

# Export comparison to CSV
python compare_experiment_sets.py --sets 1 2 3 --export comparison.csv

# View best individual experiment (not set)
python show_best_result.py
```

## File Locations

```
RLTraining/python/
├── run_batch_experiment_sets.py    # Main script
├── run_experiment_set.py           # Single set workflow (imported)
├── reward_optimizer.py             # ExperimentSetManager, BayesianOptimizer
├── experiments.json                # Data storage
├── reward_config.json              # Parameter ranges
└── BATCH_EXPERIMENT_SETS_API.md   # This document
```

## Version History

- **v1.0** (2026-01-31): Initial implementation
  - Isolated set-level optimization
  - Multi-seed statistical robustness
  - Bayesian Optimization with hybrid sampling
  - Resume capability
  - Final report with top 5 sets
