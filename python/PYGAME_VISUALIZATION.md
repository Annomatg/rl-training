# PyGame Visualization for RL Model Debugging

## Overview

Phase 3 provides **real-time visual debugging** of trained RL models using PyGame. This is perfect for:

- 🔍 Understanding what your trained agent learned
- 🐛 Debugging specific behaviors and failure modes
- 📊 Comparing different checkpoints visually
- 🎥 Creating demos and presentations

**Performance Impact:** 50-90% slowdown (only use for debugging, not training)

## Quick Start

### 1. Train a Model (if you haven't already)

```bash
cd RLTraining/python

# Train with 8 parallel environments (fast)
python train.py --timesteps 200000 --num-envs 8

# Checkpoints are saved in models/ directory
```

### 2. List Available Checkpoints

```bash
# See all saved models
python visualize_model.py --list
```

**Output:**
```
Available model checkpoints:
----------------------------------------------------------------------
 1. ppo_vehicle_10000_steps.zip           (2.3 MB)
 2. ppo_vehicle_20000_steps.zip           (2.3 MB)
 3. ppo_vehicle_50000_steps.zip           (2.3 MB)
 4. ppo_vehicle_final.zip                 (2.3 MB)
----------------------------------------------------------------------
```

### 3. Visualize a Checkpoint

```bash
# Visualize the final trained model
python visualize_model.py --model models/ppo_vehicle_final.zip

# Visualize an intermediate checkpoint (to see learning progress)
python visualize_model.py --model models/ppo_vehicle_20000_steps.zip

# Watch more episodes
python visualize_model.py --model models/ppo_vehicle_final.zip --episodes 10

# Run at different speed
python visualize_model.py --model models/ppo_vehicle_final.zip --fps 60
```

## What You'll See

### PyGame Window Layout

```
┌─────────────────────────────────────┬────────────────┐
│                                     │  Episode Info  │
│         Map View (900x900)          │                │
│                                     │  Episode: 1    │
│   • Grid (10m squares)              │  Step: 42      │
│   • Vehicle (blue circle)           │                │
│   • Target (yellow star)            │  Reward: 85.3  │
│   • Trail (light blue line)         │  Last Step: 2.1│
│   • Forward arrow (green)           │                │
│   • Velocity indicator              │  Speed: 12.5   │
│                                     │                │
│                                     │  Distance: 8.2m│
│                                     │                │
│                                     │  Success: 80%  │
│                                     │                │
│ Controls:                           │  [Velocity     │
│ ESC/Q: Quit                         │   Vector]      │
│ SPACE: Pause                        │                │
└─────────────────────────────────────┴────────────────┘
```

### Visual Elements

- **Blue Circle with White Border** = Your vehicle
- **Green Arrow** = Forward direction
- **Light Blue Trail** = Path taken (last 200 positions)
- **Yellow Star** = Target location
- **Yellow Circle** = Target capture radius (5m)
- **Grid** = 10 meter squares for scale reference

## Usage Examples

### Example 1: Compare Early vs. Late Training

```bash
# Watch early checkpoint (probably fails a lot)
python visualize_model.py --model models/ppo_vehicle_10000_steps.zip --episodes 5

# Watch late checkpoint (should be much better)
python visualize_model.py --model models/ppo_vehicle_final.zip --episodes 5
```

**What to look for:**
- Early: Random/wandering behavior, spiraling, going in circles
- Late: Direct approach to target, smooth steering, consistent success

### Example 2: Debug Specific Failure Modes

```bash
# Run many episodes to catch failures
python visualize_model.py --model models/ppo_vehicle_final.zip --episodes 20
```

**When you see a failure, look for:**
- Does it overshoot the target?
- Does it get stuck in a pattern?
- Does it approach from the wrong angle?
- Does it move too fast or too slow?

### Example 3: Slow Motion Debugging

```bash
# Run at 10 FPS to see every decision clearly
python visualize_model.py --model models/ppo_vehicle_final.zip --fps 10 --episodes 3
```

### Example 4: Watch Exploration (Stochastic Mode)

```bash
# See what happens with exploration enabled
python visualize_model.py --model models/ppo_vehicle_final.zip --stochastic
```

**Deterministic (default):** Agent always picks the most likely action (consistent behavior)
**Stochastic:** Agent samples from action distribution (more variety, shows exploration)

## Controls

| Key | Action |
|-----|--------|
| **ESC** or **Q** | Quit visualization |
| **SPACE** | Pause (future feature) |
| **Close Window** | Exit |

## Interpreting Results

### Good Signs ✅

- **Direct path** to target (not wandering)
- **Smooth steering** (not jerky corrections)
- **Appropriate speed** (fast but controlled)
- **Consistent success** across episodes
- **Trail looks purposeful** (not random)

### Bad Signs ❌

- **Spiraling** or circular patterns → Instability in policy
- **Overshooting** target repeatedly → Needs better deceleration
- **Stuttering** or jerky movement → Action space issues
- **Getting stuck** in corners → Observation/reward problem
- **Random wandering** → Not learned anything useful

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'pygame'"

**Solution:**
```bash
pip install pygame==2.5.2
# or
pip install -r requirements.txt
```

### Issue: Window appears but is blank/black

**Solution:**
- Check that the model loaded correctly (look for "✓ Model loaded" message)
- Verify environment is stepping (watch console for episode progress)
- Try reducing FPS: `--fps 10`

### Issue: "Model not found"

**Solution:**
```bash
# List available models first
python visualize_model.py --list

# Then use exact path shown
python visualize_model.py --model models/ppo_vehicle_final.zip
```

### Issue: Agent behavior looks weird/normalized values

**Solution:** The script auto-detects `vec_normalize.pkl`. If missing:
```bash
python visualize_model.py --model models/ppo_vehicle_final.zip \
    --normalize models/vec_normalize.pkl
```

### Issue: Performance is slow/laggy

**Solution:**
- Reduce FPS: `--fps 20` (default is 30)
- This is normal - PyGame rendering is slower than headless training
- Not meant for training, only debugging

## Advanced Usage

### Visualize with Custom Seeds

```bash
# Use specific random seed for reproducible scenarios
python visualize_model.py --model models/ppo_vehicle_final.zip --seed 42
```

### Change Episode Length

```bash
# Allow longer episodes (default 1000 steps)
python visualize_model.py --model models/ppo_vehicle_final.zip --max-steps 2000
```

## Workflow: From Training to Debugging

**Recommended workflow:**

1. **Train fast** (8 parallel envs, headless):
   ```bash
   python train.py --timesteps 1000000 --num-envs 8
   ```

2. **Monitor with TensorBoard** (Phase 2):
   ```bash
   tensorboard --logdir=logs
   ```

3. **When you see issues in TensorBoard** (rewards plateau, success rate drops):
   ```bash
   # Visualize that specific checkpoint
   python visualize_model.py --model models/ppo_vehicle_100000_steps.zip
   ```

4. **Understand the problem** by watching PyGame:
   - Is it a reward shaping issue?
   - Is it an observation problem?
   - Is it overfitting to specific scenarios?

5. **Iterate:** Adjust hyperparameters/rewards and train again

## Comparison with Other Phases

| Phase | Use Case | Speed Impact | Best For |
|-------|----------|--------------|----------|
| **Phase 1** (Static plots) | Post-training analysis | ~5% | Creating paper figures |
| **Phase 2** (TensorBoard) | Continuous monitoring | ~2% | ✅ Daily training |
| **Phase 3** (PyGame) | Visual debugging | 50-90% | ✅ Understanding behavior |

## Files Created

```
RLTraining/python/
├── visualization/
│   └── pygame_renderer.py          [NEW] - PyGame rendering engine
├── visualize_model.py               [NEW] - Main visualization script
└── requirements.txt                 [MODIFIED] - Added pygame dependency
```

## Next Steps

After using PyGame visualization:

1. **Identify patterns** - What does the agent do well? What fails?
2. **Adjust training** - Modify rewards, observations, or hyperparameters
3. **Retrain** - Use fast parallel training
4. **Compare** - Visualize old vs. new checkpoints side-by-side
5. **Share** - Use PyGame to create demo videos for presentations

---

## Tips for Effective Debugging

### Compare Checkpoints Systematically

```bash
# Early training (10K steps)
python visualize_model.py --model models/ppo_vehicle_10000_steps.zip --episodes 3

# Mid training (50K steps)
python visualize_model.py --model models/ppo_vehicle_50000_steps.zip --episodes 3

# Final (200K steps)
python visualize_model.py --model models/ppo_vehicle_final.zip --episodes 3
```

**Watch for:** When did it learn to reach the target? When did behavior become smooth?

### Focus on Failure Cases

If success rate is 70%, watch 10 episodes to see the 30% failures:
```bash
python visualize_model.py --model models/ppo_vehicle_final.zip --episodes 10
```

### Use Seeds for Reproducibility

Found a specific failure? Reproduce it:
```bash
# This scenario always generates the same target/spawn
python visualize_model.py --model models/ppo_vehicle_final.zip --seed 12345
```

---

**Happy debugging!** 🎮🚗

For more details, see `analysis/RL_DEBUGGING_VISUALIZATION.md` Phase 3.
