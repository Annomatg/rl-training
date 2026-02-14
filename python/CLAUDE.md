# RL Training Python Scripts - Architecture & Reference

**Location:** `RLTraining/python/`
**Purpose:** Python training scripts for ProtoCar vehicle RL using stable-baselines3 PPO
**Framework:** stable-baselines3 + pythonnet for C# interop

## 🎯 Quick Start Commands

```bash
# Batch optimization (overnight run)
python run_batch_optimization.py --experiments 20

# Batch experiment sets with Bayesian Optimization (overnight run, statistical robustness)
python run_batch_experiment_sets.py --num-sets 10

# Experiment set (multi-seed statistical comparison)
python run_experiment_set.py --suggest --train-steps 1000000

# Compare experiment sets
python compare_experiment_sets.py --sets 1 2 3

# Refine top N models with more training
python refine_top_experiments.py --top 10 --train-steps 1000000

# Refinement set (refine single model with multiple seeds for statistical robustness)
python run_refinement_set.py --experiment 42 --train-steps 2000000

# Compare refinement sets
python compare_refinement_sets.py --set 1

# Resume/fine-tune a model with lower learning rate
python train.py --resume models/YYYYMMDD_HHMMSS/model.zip --lr 1e-4 --timesteps 500000

# View best results
python show_best_result.py
```

---

## 📂 Script Categories

### ⭐ PRIMARY TRAINING WORKFLOWS

#### `train.py` - Core Training Script
**Purpose:** Train or resume PPO models
**Key Features:**
- New training or resume from checkpoint (`--resume`)
- Learning rate override for fine-tuning (`--lr`)
- Automatic reward parameter backup/restore
- Model testing mode (`--test`)

**Usage:**
```bash
# Train new model
python train.py --timesteps 1000000 --config configs/training_config.yaml

# Resume with fine-tuning
python train.py --resume models/20260106_143052/model.zip --lr 1e-4 --timesteps 500000

# Test model
python train.py --test models/20260106_143052/model.zip --test-episodes 100
```

#### `run_batch_optimization.py` - Automated Bayesian Optimization
**Purpose:** Run overnight experiments to find best reward parameters
**Key Features:**
- Bayesian Optimization with Gaussian Processes
- Automatic RewardCalculator.cs generation + rebuild
- Saves `reward_params.json` with each model
- Tracks all experiments in `experiments.json`

**Usage:**
```bash
python run_batch_optimization.py --experiments 20 --train-steps 1000000
```

#### `run_batch_experiment_sets.py` - Batch Overnight Set Optimization
**Purpose:** Run X experiment sets overnight with Bayesian Optimization learning ONLY from sets
**Key Features:**
- Each set uses N seeds (default 8) for statistical robustness
- Isolated optimization: learns only from experiment sets, not individual experiments
- Reuses BayesianOptimizer with all built-in strategies (hybrid sampling, fallbacks)
- Resume capability for interrupted batches
- Automatic progress tracking and best set reporting

**Usage:**
```bash
# Overnight run: 10 sets × 8 seeds = 80 experiments (~8-10 hours)
python run_batch_experiment_sets.py --num-sets 10

# Fast test: 3 sets × 3 seeds = 9 experiments (~30 minutes)
python run_batch_experiment_sets.py --num-sets 3 --seeds 101,202,303 --train-steps 200000

# Resume interrupted batch
python run_batch_experiment_sets.py --num-sets 10 --resume
```

#### `refine_top_experiments.py` - Multi-Model Fine-Tuning
**Purpose:** Take top N models and train longer
**Key Features:**
- Sorts by combined score (80% success + 20% reward)
- Re-trains with higher iteration counts
- Shows improvement/degradation

**Usage:**
```bash
python refine_top_experiments.py --top 10 --train-steps 1000000 --sort-by success
```

#### `run_experiment_set.py` - Multi-Seed Statistical Comparison
**Purpose:** Run multiple experiments with different seeds for robust evaluation
**Key Features:**
- Addresses PPO training variance with N runs (default: 8 seeds)
- Computes median statistics (robust to outliers)
- Resume interrupted sets
- Links experiments to sets in experiments.json

**Usage:**
```bash
# Suggest parameters with Bayesian Optimization, run 8 seeds
python run_experiment_set.py --suggest --train-steps 1000000

# Use custom parameters from JSON
python run_experiment_set.py --params my_params.json --train-steps 1000000

# Custom seed list (faster testing)
python run_experiment_set.py --suggest --seeds 101,202,303

# Resume interrupted set
python run_experiment_set.py --resume-set 2
```

#### `run_refinement_set.py` - Refinement Set (Multi-Seed Model Refinement)
**Purpose:** Refine a single existing model with multiple seeds for statistical robustness
**Key Features:**
- Resumes training from parent model checkpoint
- Runs N refinements with different seeds (default: 8 seeds)
- Each refinement continues from same parent model
- Computes median statistics across refinement runs
- Tracks improvements vs. parent experiment
- Resume interrupted refinement sets

**Usage:**
```bash
# Refine experiment #42 with default 8 seeds, 2M training steps
python run_refinement_set.py --experiment 42 --train-steps 2000000

# Custom seed list (faster testing)
python run_refinement_set.py --experiment 42 --train-steps 2000000 --seeds 101,202,303

# Custom test episodes
python run_refinement_set.py --experiment 42 --train-steps 2000000 --test-episodes 200

# Resume interrupted refinement set
python run_refinement_set.py --resume-set 1
```

**Key Differences from Experiment Sets:**
- **Experiment Sets**: Fresh training with parameter exploration
- **Refinement Sets**: Continue training from existing model with different seeds
- All refinements resume from parent model (key mechanism)
- User must explicitly specify training steps (no auto-scaling)

#### `run_top_refinement_sets.py` - Batch Refinement Sets on Top Experiments
**Purpose:** Select top experiments from multiple sources and run multi-seed refinement sets on each
**Key Features:**
- Three selection modes: experiments, experiment-sets, refinement-sets
- Combines selection with multi-seed refinement (default: 8 seeds per experiment)
- **Database-based resume** tracking (consistent with experiment sets)
- Matches on full config including PPO parameters
- Uses stored parameters when resuming (prevents parameter drift)
- Deduplication by experiment ID
- Final summary comparing parent vs refinement statistics
- Supports PPO hyperparameter overrides

**Resume Behavior:**
- Uses database status: 'pending', 'in_progress', 'completed'
- Matches on train_steps, seeds, and PPO params (lr, batch_size, etc.)
- **Preserves original parameters** when resuming
- Example: If started with --lr 3e-4, resume uses 3e-4 (not new CLI value)

**Selection Modes:**
1. **experiments** (default) - Top N individual experiments by score/success/reward
2. **experiment-sets** - Best experiment from each of the top N experiment sets
3. **refinement-sets** - Best experiment from each of the top N refinement sets (chained refinement)

**Usage:**
```bash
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
```

**Typical Use Case:**
After running `run_batch_experiment_sets.py` overnight, use this script to refine the best experiments:
```bash
# Find best experiments from sets
python compare_experiment_sets.py --all --sort-by median_success

# Refine best from top 3 experiment sets with more training
python run_top_refinement_sets.py --top 3 --source experiment-sets --train-steps 2000000
```

**Resume Logic Comparison:**

| Script | Storage | Config Matching | Param Preservation |
|--------|---------|----------------|-------------------|
| `run_batch_experiment_sets.py` | Database | ✅ Yes | ✅ Yes |
| `run_top_refinement_sets.py` | Database | ✅ Yes | ✅ Yes |
| `run_experiment_set.py` | Database | Via --resume-set ID | ✅ Yes |
| `run_refinement_set.py` | Database | Via --resume-set ID | ✅ Yes |

**Unified approach:** All batch scripts now use database-based resume for consistency.

---

### 🔧 SUPPORT SCRIPTS (Used by Primary Workflows)

#### `run_experiment.py`
**Purpose:** Single experiment runner (called by batch optimization)
**Used By:** `run_batch_optimization.py`, `refine_top_experiments.py`
**Features:**
- Generates RewardCalculator.cs
- Builds C# project
- Trains model
- Saves reward_params.json automatically
- Tests model
- Returns results dict

#### `reward_optimizer.py`
**Purpose:** Shared utilities for reward optimization
**Exports:**
- `RewardCodeGenerator` - Generates C# code from params
- `ExperimentTracker` - Manages experiments.json (now includes experiment_sets)
- `ExperimentSetManager` - Manages multi-seed experiment sets
- `RefinementSetManager` - Manages multi-seed refinement sets
- `BayesianOptimizer` - Suggests next parameters
- `get_matching_pending_sets()` - **UNIFIED** resume helper for experiment/refinement sets
- `get_matching_pending_refinement_sets()` - Convenience wrapper for refinement sets
- `extract_reward_params_from_cs()` - Parse RewardCalculator.cs
- `save_reward_params_to_model()` - Save params with model
- `load_reward_config()` - Load reward_config.json

#### `path_utils.py`
**Purpose:** Reusable path handling utilities (testable, no duplication)

**Two-layer design:**
1. **Pure utility functions** - Fully testable, no dependencies
2. **PathConfig class** - Config-aware convenience layer

**Pure Functions:**
- `resolve_relative_path()` - Resolve paths avoiding duplication
- `extract_model_path_from_output()` - Parse training output for model path
- `get_model_directory()` - Get directory from model.zip path
- `strip_zip_extension()` - Remove .zip if present (PPO.load adds it)
- `normalize_path_separators()` - Convert backslashes to forward slashes
- `resolve_model_path()` - Resolve model path to file and directory

**PathConfig Class:**
```python
# Get singleton instance (auto-loads from config)
paths = PathConfig.get_instance()

# Or with explicit paths (for testing)
paths = PathConfig(base_dir="/path/to/project", models_dir="models")

# Use convenient methods
model_path = paths.resolve_model_path_from_output(training_stdout)
params_path = paths.get_reward_params_path(model_path)
paths.ensure_directories()
```

**Tests:** `test_path_utils.py` (33 unit tests: 22 pure functions + 11 PathConfig)

#### `vehicle_env.py`
**Purpose:** Gymnasium environment wrapper
**Features:**
- Wraps C# VehicleGymEnv in Gymnasium API
- Handles pythonnet interop
- Provides `make_env()` for parallel training

---

### 📊 RESULTS & ANALYSIS

#### `show_best_result.py`
**Purpose:** Display best experiment from history
**Output:** Best parameters, success rate, model path

#### `show_experiments.py`
**Purpose:** List all experiments in experiments.json
**Output:** Table of all experiments with ID, timestamp, success, reward

#### `show_results.py`
**Purpose:** Detailed analysis with plots (requires matplotlib)
**Features:**
- Summary statistics
- Recent experiments
- Plot success rate over time (`--plot`)

#### `evaluate_model.py`
**Purpose:** Standardized benchmark suite
**Features:**
- Reproducible metrics
- Percentiles (p10, p50, p90)
- JSON output for CI/CD
- Compare multiple models

**Usage:**
```bash
python evaluate_model.py models/best/model.zip --n-episodes 200
```

#### `compare_experiment_sets.py`
**Purpose:** Compare experiment sets side-by-side
**Features:**
- Table view with median statistics
- Parameter difference detection
- Sort by success rate or reward
- CSV export

**Usage:**
```bash
# Compare specific sets
python compare_experiment_sets.py --sets 1 2 3

# Compare all sets, sorted by median success rate
python compare_experiment_sets.py --all --sort-by median_success

# Export to CSV with parameter differences
python compare_experiment_sets.py --sets 1 2 3 --show-params --export comparison.csv
```

#### `compare_refinement_sets.py`
**Purpose:** Compare refinement sets to parent experiments and each other
**Features:**
- Shows parent vs refinement statistics
- Identifies best refinement runs
- Displays improvement metrics
- CSV export for analysis

**Usage:**
```bash
# Compare single refinement set to its parent
python compare_refinement_sets.py --set 1

# Compare multiple refinement sets
python compare_refinement_sets.py --sets 1,2,3

# Compare all refinement sets
python compare_refinement_sets.py --all

# Export to CSV
python compare_refinement_sets.py --set 1 --export refinement_comparison.csv
```

---

### 🎨 VISUALIZATION & DEBUGGING

#### `visualize_model.py`
**Purpose:** Real-time PyGame visualization
**Features:**
- Watch agent behavior live
- Debug checkpoints
- Configurable FPS

**Usage:**
```bash
python visualize_model.py models/latest.zip --n-episodes 5 --fps 30
```

#### `debug_episode.py`
**Purpose:** Episode data conversion utilities
**Used By:** `train.py`, visualization scripts

#### `debug_episode_termination.py`
**Purpose:** Debug why episodes terminate
**Use Case:** Understand failure modes

#### `debug_rotation.py`, `debug_steering.py`
**Purpose:** Debug vehicle physics
**Use Case:** Verify rotation matrices, steering logic

---

### 🛠️ TESTING & VALIDATION

#### `test_experiment.py`
**Purpose:** Test model with exact training reward parameters
**Features:**
- Loads params from experiments.json
- Regenerates RewardCalculator.cs
- Rebuilds DLL
- Launches test in subprocess (fresh DLL)

**Usage:**
```bash
python test_experiment.py 12 --test-episodes 100
```

#### `test_vehicle_env_basic.py`
**Purpose:** Smoke test for environment setup
**Use Case:** Verify pythonnet + DLL loading

#### `test_parallel_envs.py`
**Purpose:** Test parallel environment setup
**Use Case:** Verify SubprocVecEnv works

#### `test_tensorboard_setup.py`
**Purpose:** Test TensorBoard logging
**Use Case:** Verify callbacks work

#### `test_path_utils.py`
**Purpose:** Unit tests for path_utils module
**Coverage:** 33 tests (22 pure functions + 11 PathConfig class)
**Run with:** `python test_path_utils.py` or `python -m pytest test_path_utils.py -v`

---

### 📤 DEPLOYMENT

#### `export_onnx.py`
**Purpose:** Export trained PPO model to ONNX format
**Output:** `vehicle_policy.onnx` for RLModelInputProvider
**Use Case:** Deploy model to game

**Usage:**
```bash
python export_onnx.py models/best/model.zip --output vehicle_policy.onnx
```

---

### 🧹 UTILITY SCRIPTS

#### `reset_experiments.py`
**Purpose:** Backup and reset experiments.json
**Use Case:** Starting new optimization campaign

**Usage:**
```bash
python reset_experiments.py --note "New vehicle config"
```

#### `run_pipeline.py`
**Purpose:** Full ML pipeline orchestration
**Features:**
- Train → Evaluate → Deploy cycle
- Auto-deployment based on metrics
- Model registry management

**Usage:**
```bash
python run_pipeline.py --config configs/training_config.yaml --auto-deploy
```

---

### 🔍 DIAGNOSTIC SCRIPTS

#### `check_dll.py`
**Purpose:** Verify C# DLL can be loaded
**Use Case:** Debug pythonnet issues

#### `check_dotnet_compat.py`
**Purpose:** Verify .NET compatibility
**Use Case:** Debug CoreCLR runtime issues

---

## 📁 Configuration Files

### `configs/training_config.yaml`
**Contains:**
- Paths (model_dir, log_dir, debug_images_dir)
- Environment settings (num_parallel_envs, max_steps_per_episode)
- Training settings (total_timesteps, checkpoint_frequency)
- Vehicle settings (vehicle_type, config_name)
- TensorBoard settings (enabled, log_frequency)

### `configs/ppo_config.yaml`
**Contains PPO hyperparameters:**
- `learning_rate: 3e-4`
- `n_steps: 2048`
- `batch_size: 64`
- `clip_range: 0.2`
- `ent_coef: 0.0`
- etc.

### `reward_config.json` *(not in repo - generated)*
**Contains:**
- Reward parameter search ranges
- Current parameter values
- Used by Bayesian Optimization

---

## 🗂️ Generated Data Files

### `experiments.json`
**Purpose:** Experiment tracking database
**Contains:**
- `experiment_history` - All individual experiments
- `best_experiment` - Best performing experiment
- `experiment_sets` - Multi-seed experiment sets for parameter exploration
- `refinement_sets` - Multi-seed refinement sets for model refinement
- Individual experiments may include optional `seed`, `experiment_set_id`, and `parent_id` fields
- Auto-generated by `ExperimentTracker`, `ExperimentSetManager`, and `RefinementSetManager`

**Key Differences:**
- **Experiment Sets** (`experiment_sets`): Fresh training with parameter exploration
- **Refinement Sets** (`refinement_sets`): Continue training from existing model with different seeds
- Each refinement set has `parent_experiment_id` field linking to original experiment
- Refinement experiments have `parent_id` field (set by `run_experiment.py --refine`)

### `models/YYYYMMDD_HHMMSS/`
**Each model folder contains:**
- `model.zip` - Trained PPO model
- `vec_normalize.pkl` - Normalization stats
- `reward_params.json` - **NEW** Reward parameters for reproducibility

---

## 🔄 Common Workflows

### Workflow 1: Batch Optimization → Refine Best
```bash
# 1. Broad exploration (20 experiments × 1M steps)
python run_batch_optimization.py --experiments 20

# 2. View results
python show_best_result.py

# 3. Refine top 5 (5M steps each)
python refine_top_experiments.py --top 5 --train-steps 5000000
```

### Workflow 2: Manual Fine-Tuning
```bash
# 1. Find best model
python show_best_result.py

# 2. Fine-tune with lower LR
python train.py \
  --resume models/20260106_143052/model.zip \
  --lr 1e-4 \
  --timesteps 3000000

# 3. Test both versions
python train.py --test models/20260106_143052/model.zip --test-episodes 100
python train.py --test models/20260106_153045/model.zip --test-episodes 100
```

### Workflow 3: Test Existing Experiment
```bash
# Test with exact training parameters
python test_experiment.py 12 --test-episodes 100 --render
```

### Workflow 4: Deploy to Game
```bash
# 1. Export best model to ONNX
python export_onnx.py models/best/model.zip --output vehicle_policy.onnx

# 2. Copy to game assets
cp vehicle_policy.onnx ../../Modules/Vehicles/Assets/
```

### Workflow 5: Statistical Parameter Comparison (Multi-Seed)
```bash
# Compare 3 different progress_weight values with robust statistics
python run_experiment_set.py --params params_1.5.json --train-steps 1000000 --name "progress_1.5"
python run_experiment_set.py --params params_1.75.json --train-steps 1000000 --name "progress_1.75"
python run_experiment_set.py --params params_2.0.json --train-steps 1000000 --name "progress_2.0"

# Compare all 3 sets
python compare_experiment_sets.py --sets 1 2 3 --show-params --export comparison.csv

# Output shows which configuration performs best with statistical confidence
```

### Workflow 6: Bayesian Optimization + Statistical Validation
```bash
# Use Bayesian Optimization to find promising parameters (fast, single run)
python run_experiment.py --suggest --train-steps 200000

# If results look good, validate with multi-seed set (robust evaluation)
python run_experiment_set.py --suggest --train-steps 1000000

# View aggregated results
python compare_experiment_sets.py --sets 4
```

### Workflow 7: Batch Overnight Set Optimization
```bash
# Run 10 experiment sets overnight (80 experiments total)
# Each set: 8 seeds for statistical robustness
# Bayesian Optimization learns ONLY from experiment sets (isolated)
python run_batch_experiment_sets.py --num-sets 10

# Next morning: check results
python compare_experiment_sets.py --all --sort-by median_success

# Deploy best set's parameters
# (Best set is automatically shown in final report)
```

### Workflow 8: Refinement Set (Refine Single Model with Multiple Seeds)
```bash
# Run batch experiment sets overnight to find best parameters
python run_batch_experiment_sets.py --num-sets 10

# Next morning: view results and select best experiment
python compare_experiment_sets.py --all --sort-by median_success
python show_experiments.py | grep "set_5"

# Run refinement set on best experiment (e.g., #87 from set #5)
# Train for 2M steps (2x the original 1M) with default 8 seeds
python run_refinement_set.py --experiment 87 --train-steps 2000000

# Compare refinement set to parent experiment
python compare_refinement_sets.py --set 1

# Deploy best refinement run
# (Best run is shown in comparison output)
python export_onnx.py models/20260115_143052/model.zip --output vehicle_policy.onnx
```

**Typical Timeline:**
- Batch experiment sets overnight: ~8-10 hours (10 sets × 8 seeds × 1M steps)
- Review and select best: ~5 minutes
- Refinement set: ~2-3 hours (8 seeds × 2M steps)
- Total: One overnight run + one afternoon refinement

---

## 🧠 Key Architectural Decisions

### 1. **Reward Parameter Backup/Restore**
- Every model saves `reward_params.json` alongside `model.zip`
- When resuming, automatically restores parameters and rebuilds DLL
- Prevents reward function drift between experiments

### 2. **Lazy DLL Loading**
- `vehicle_env` imported lazily in `main()`
- Allows reward parameter restoration **before** DLL loads
- Critical for `--resume` flag to work

### 3. **Timestamped Model Folders**
- Format: `models/YYYYMMDD_HHMMSS/`
- Prevents overwrites during batch optimization
- Each model is self-contained and reproducible

### 4. **Shared Utilities in reward_optimizer.py**
- Single source of truth for parameter management
- Used by `train.py`, `run_experiment.py`, `test_experiment.py`
- Eliminates code duplication

### 5. **Experiment Tracking**
- `experiments.json` stores full history
- Combined score: 80% success rate + 20% normalized reward
- Enables Bayesian Optimization to learn from past runs

### 6. **ExperimentSet and RefinementSet Layers (Multi-Seed Statistical Robustness)**
- **ExperimentSet**: Addresses high PPO training variance with N runs per config (default: 8 seeds)
  - Fresh training for parameter exploration
  - Uses median statistics (robust to outliers)
  - Links experiments via IDs (no data duplication)
  - Fixed seeds [101, 202, 303, 404, 505, 606, 707, 808] for reproducibility
- **RefinementSet**: Refines existing models with multiple seeds for statistical robustness
  - Continues training from parent model checkpoint
  - Each refinement resumes from same parent model with different seed
  - Separate `refinement_sets` array in experiments.json
  - Tracks improvements vs. parent experiment
  - User must explicitly specify training steps (no auto-scaling)
- Backward compatible: existing experiments work unchanged

---

## 🚨 Common Pitfalls

### ❌ Don't manually edit RewardCalculator.cs
- It's auto-generated by `reward_optimizer.py`
- Changes will be overwritten
- Use `reward_config.json` to modify parameters

### ❌ Don't forget normalization stats
- Always load `vec_normalize.pkl` with model
- Missing stats = incorrect observations

### ❌ Don't reuse model folders
- Always use timestamped folders
- `--resume` creates NEW folder for fine-tuned model

### ❌ Don't skip DLL rebuild when changing rewards
- `test_experiment.py` handles this automatically
- Manual testing requires rebuild: `dotnet build`

---

## 🧪 Testing Strategy

### Test Categories

**Backend Tests** (`tests/unit/` and `tests/integration/`):
- Fully isolated with temp databases via pytest fixtures
- Run automatically in CI/CD: `pytest`
- 251 tests covering API endpoints, progress parsing, etc.

**Python Script Tests** (`python/test_*.py`):
- **Isolated Tests** - Safe to run anytime, use temp files:
  - ✅ `test_experiment_set_dry_run.py`
  - ✅ `test_top_refinement_sets_dry_run.py`
  - ✅ `test_path_utils.py`
  - ✅ `test_refinement_tracking.py` (after fix)
  - ✅ `test_seed_resolution.py`
  - ✅ `test_learning_rate_schedule.py`

- **Manual Integration Tests** - Run manually only (not collected by pytest):
  - ⚠️ `integration_test_experiment_set.py` - Real training (~10 min runtime)

### Running Tests

```bash
# All automated tests (safe, isolated, uses temp files)
pytest

# Specific test categories
pytest tests/integration/  # Backend API integration tests
pytest tests/unit/         # Backend unit tests

# Python script tests (isolated, safe to run directly)
python python/test_refinement_tracking.py
python python/test_experiment_set_dry_run.py
python python/test_top_refinement_sets_dry_run.py
python python/test_path_utils.py

# Manual integration test (CAUTION: 10 minute runtime, requires confirmation)
python python/integration_test_experiment_set.py --yes
```

### Test Isolation

All automated tests use **temporary databases** to prevent pollution:
- **Backend tests**: `tests/conftest.py` fixtures create temp directories
- **Python script tests**: Use `tempfile.TemporaryDirectory()` or `NamedTemporaryFile()`
- **Real `python/experiments.json` is NEVER modified** by automated tests
- Running tests in any order produces consistent results

### Before Running Manual Integration Tests

Manual integration tests may modify real data. Always backup first:

```bash
# Backup current experiments
cp python/experiments.json python/experiments.json.backup

# Run manual test
python python/integration_test_experiment_set.py --yes

# Restore if needed
mv python/experiments.json.backup python/experiments.json
```

---

## 📚 Related Documentation

- **RL Architecture:** `/analysis/RL_TRAINING_PLAN.md`
- **Deployment:** `/RLTraining/PHASE3_DEPLOYMENT.md`
- **Config Reference:** `/RLTraining/python/configs/README.md`
- **Skills:**
  - `.claude/skills/rule-rl-training-python/SKILL.md`
  - `.claude/skills/rule-rl-training-csharp/SKILL.md`
  - `.claude/skills/rl-training-architecture/SKILL.md`
