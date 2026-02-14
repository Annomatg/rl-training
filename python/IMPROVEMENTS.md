# RL Training Scripts - Improvements & Cleanup Recommendations

**Last Updated:** 2026-01-06
**Status:** Analysis of current state and proposed improvements

---

## 🧹 Scripts That Can Be Removed

### 1. **test_experiment.py** → **DEPRECATED**
**Why:** Functionality now built into `train.py --resume`

**Old workflow:**
```bash
python test_experiment.py 12 --test-episodes 100
```

**New workflow:**
```bash
# Automatically restores reward params and rebuilds DLL
python train.py --resume models/20260106_143052/model.zip --test-episodes 100
```

**Action:** ✅ Safe to delete (functionality superseded)

---

### 2. **show_experiments.py** vs **show_results.py**
**Issue:** Overlapping functionality

**Consolidation:**
- `show_results.py` has more features (plots, detailed analysis)
- `show_experiments.py` is simpler (just lists)
- `show_best_result.py` is most focused (just best)

**Recommendation:**
- Keep `show_best_result.py` (most used)
- Keep `show_results.py` (comprehensive)
- **Remove `show_experiments.py`** (redundant)

**Migration:**
```bash
# Old: python show_experiments.py
# New: python show_results.py --all
```

**Action:** ⚠️ Consider removing after adding `--all` flag to `show_results.py`

---

### 3. Debug Scripts - Consolidation Opportunity

**Current:**
- `debug_episode.py` - utilities (keep)
- `debug_episode_termination.py` - specific debugging
- `debug_rotation.py` - specific debugging
- `debug_steering.py` - specific debugging

**Recommendation:**
- Move `debug_episode_termination.py`, `debug_rotation.py`, `debug_steering.py` to `debug/` subfolder
- Or consolidate into single `debug_vehicle.py` with subcommands

**Action:** 🔧 Refactor for organization (not urgent)

---

## 🚀 Potential Improvements

### 1. **Add Learning Rate Scheduling to batch optimization**

**Current:** Fixed learning rate during training

**Proposed:** Optional LR schedule in `configs/ppo_config.yaml`
```yaml
ppo:
  learning_rate:
    initial: 3e-4
    schedule: linear  # or constant, exponential
```

**Benefits:**
- Better convergence
- Less need for manual fine-tuning
- Can be experiment parameter in Bayesian Optimization

**Effort:** Medium
**Impact:** High

---

### 2. **Automatic Checkpoint Fine-Tuning**

**Current:** Manual resume with `--lr` flag

**Proposed:** `auto_finetune.py`
```bash
# Automatically fine-tunes best checkpoint with reduced LR
python auto_finetune.py --checkpoint models/best/model.zip
```

**Features:**
- Auto-detects current LR
- Reduces to LR/3
- Trains for 20% additional steps
- Compares results automatically

**Effort:** Low (use existing resume logic)
**Impact:** Medium (convenience)

---

### 3. **Multi-Metric Optimization**

**Current:** Single combined score (80% success + 20% reward)

**Proposed:** Pareto frontier optimization
- Allow optimization for multiple objectives
- Success rate vs speed
- Success rate vs control smoothness
- Find trade-off solutions

**Libraries:** `pymoo` or `deap`

**Effort:** High
**Impact:** Medium (for advanced users)

---

### 4. **Curriculum Learning Integration**

**Current:** Fixed scenario during training

**Proposed:** Progressive difficulty
```python
# Start easy, gradually increase difficulty
curriculum = [
  {"distance": 10, "steps": 200000},  # Close targets
  {"distance": 50, "steps": 400000},  # Medium targets
  {"distance": 100, "steps": 400000}, # Far targets
]
```

**Benefits:**
- Faster learning
- Better generalization
- Higher final performance

**Effort:** Medium
**Impact:** High

---

### 5. **Add `reward_config.json` to Repository**

**Current:** Not tracked, must be created manually

**Proposed:** Template in repo
```json
{
  "parameters": {
    "progress_weight": {"value": 1.5, "range": [0.5, 3.0]},
    "success_distance": {"value": 1.5, "range": [1.0, 2.0]},
    // ... etc
  }
}
```

**Action:** ✅ Add template (low effort, high value)

---

### 6. **Improve `run_pipeline.py` Integration**

**Current:** Exists but not integrated with batch optimization

**Proposed:** Connect to experiments.json
```bash
# Auto-deploy best model from experiments
python run_pipeline.py --deploy-best --threshold 0.85
```

**Features:**
- Read from experiments.json
- Deploy only if success > threshold
- Version control for deployed models
- Rollback capability

**Effort:** Medium
**Impact:** High (production readiness)

---

### 7. **Add Model Comparison Tool**

**Current:** Manual testing of multiple models

**Proposed:** `compare_models.py`
```bash
python compare_models.py \
  --models models/exp12/model.zip models/exp18/model.zip \
  --episodes 100 \
  --output comparison.html
```

**Features:**
- Side-by-side metrics table
- Statistical significance tests
- Trajectory visualizations
- HTML report

**Effort:** Medium
**Impact:** Medium (analysis quality)

---

### 8. **Hyperparameter Tuning in Batch Optimization**

**Current:** Only reward parameters optimized

**Proposed:** Add PPO hyperparameters to search space
```python
# In reward_config.json
{
  "reward_parameters": { ... },
  "ppo_parameters": {
    "learning_rate": {"value": 3e-4, "range": [1e-4, 5e-4]},
    "ent_coef": {"value": 0.0, "range": [0.0, 0.02]}
  }
}
```

**Challenges:**
- Much larger search space (15+ dimensions)
- Longer training times
- Diminishing returns

**Recommendation:** ⚠️ Do this AFTER reward optimization converges

**Effort:** Medium
**Impact:** Low-Medium (incremental gains)

---

## 🔧 Code Quality Improvements

### 1. **Type Hints Everywhere**

**Current:** Some scripts lack type hints

**Action:** Add mypy + type hints to all scripts
```python
def run_experiment(
    params: Dict[str, float],
    train_steps: int = 1000000,
    test_episodes: int = 100
) -> Dict[str, Any]:
```

**Effort:** Low
**Impact:** Medium (maintainability)

---

### 2. **Consistent Error Handling**

**Current:** Mix of `sys.exit()`, `raise`, and silent failures

**Action:** Standardize error handling
```python
class ExperimentError(Exception):
    pass

class ModelLoadError(Exception):
    pass
```

**Effort:** Medium
**Impact:** Medium (debugging experience)

---

### 3. **Add Unit Tests**

**Current:** No automated tests

**Proposed:** pytest suite
```
tests/
  test_reward_optimizer.py
  test_vehicle_env.py
  test_experiment_tracking.py
```

**Effort:** Medium
**Impact:** High (reliability)

---

### 4. **Logging Instead of Print**

**Current:** All scripts use `print()`

**Proposed:** Python logging
```python
import logging
logger = logging.getLogger(__name__)
logger.info("Training started")
```

**Benefits:**
- Configurable verbosity
- File logging
- Better for production

**Effort:** Medium
**Impact:** Medium (production readiness)

---

## 📊 Data Management Improvements

### 1. **Add Experiment Tags/Notes**

**Current:** Only timestamp and parameters

**Proposed:** Add metadata
```json
{
  "id": 12,
  "timestamp": "2026-01-06T14:30:00",
  "parameters": { ... },
  "results": { ... },
  "metadata": {
    "tags": ["vehicle_service", "default_config"],
    "notes": "Testing new physics model",
    "git_hash": "abc123def"
  }
}
```

**Effort:** Low
**Impact:** Medium (experiment tracking)

---

### 2. **Database Instead of JSON**

**Current:** experiments.json (simple but slow for large datasets)

**Proposed:** SQLite database
```python
# experiments.db
import sqlite3
tracker = ExperimentTracker(db_path="experiments.db", backend="sqlite")
```

**Benefits:**
- Faster queries
- Better for 100+ experiments
- SQL analytics

**Effort:** Medium
**Impact:** Low (only needed for scale)

---

### 3. **Model Versioning with Git LFS**

**Current:** Models not version controlled

**Proposed:** Git LFS tracking
```bash
# .gitattributes
*.zip filter=lfs diff=lfs merge=lfs -text
*.pkl filter=lfs diff=lfs merge=lfs -text
```

**Benefits:**
- Version history
- Easier collaboration
- Reproducibility

**Effort:** Low
**Impact:** Medium (team collaboration)

---

## 🎯 Priority Recommendations

### 🔴 High Priority (Do Now)

1. ✅ **Remove `test_experiment.py`** - superseded by `train.py --resume`
2. ✅ **Add `reward_config.json` template** to repository
3. ✅ **Add type hints** to all main scripts

### 🟡 Medium Priority (Do Next Month)

4. 🔧 **Consolidate debug scripts** into `debug/` folder
5. 🔧 **Add learning rate scheduling** to PPO
6. 🔧 **Improve `run_pipeline.py`** integration
7. 🔧 **Add model comparison tool**

### 🟢 Low Priority (Nice to Have)

8. 💡 **Curriculum learning** support
9. 💡 **Multi-metric optimization** (Pareto frontier)
10. 💡 **SQLite backend** for experiment tracking
11. 💡 **Unit tests** for core utilities

---

## 🗑️ Removal Checklist

Before removing scripts:
- [ ] Verify no other scripts import it
- [ ] Check if user has custom workflows using it
- [ ] Document migration path
- [ ] Keep in separate branch for 1 month before deletion

**Safe to Remove Immediately:**
- `test_experiment.py` (superseded)

**Consider Removing:**
- `show_experiments.py` (after enhancing `show_results.py`)

**Keep but Reorganize:**
- `debug_*.py` scripts → move to `debug/` subfolder

---

## 📝 Notes for Future AI Assistants

**When adding new scripts:**
1. Update `CLAUDE.md` with description
2. Follow existing patterns (`run_*.py`, `show_*.py`, `test_*.py`)
3. Add docstring with usage examples
4. Save results to `experiments.json` if applicable
5. Use `reward_optimizer.py` utilities (don't duplicate)

**When modifying training:**
1. Always maintain backward compatibility with `experiments.json`
2. Test with `--resume` flag to ensure reward params restore
3. Update `IMPROVEMENTS.md` if you make optimizations
