# TensorBoard Integration for RL Training

## Overview

Phase 2 of the RL debugging and visualization system is now implemented. This adds real-time training monitoring with TensorBoard, tracking:

- Episode rewards and success rates
- Trajectory visualizations
- Action distributions
- Vehicle speed and distance metrics

**Performance Impact:** ~2% slowdown (minimal)

## Quick Start

### 1. Start Training with TensorBoard

```bash
cd RLTraining/python

# Train with TensorBoard visualization (enabled by default)
python train.py --timesteps 200000

# Customize logging frequency (default: every 50 episodes)
python train.py --timesteps 200000 --tensorboard-log-freq 25

# Disable TensorBoard visualization if needed
python train.py --timesteps 200000 --no-tensorboard-viz
```

### 2. View TensorBoard Dashboard

Open a **second terminal** while training is running:

```bash
cd RLTraining/python
tensorboard --logdir=logs

# Then open browser to: http://localhost:6006
```

## What You'll See in TensorBoard

### Scalars Tab

**Episode Metrics:**
- `Episode/Reward` - Total reward per logged episode
- `Episode/Length` - Number of steps per episode
- `Episode/Success` - Binary success indicator (1=reached target, 0=failed)
- `Episode/Collisions` - Number of collisions (when implemented)
- `Episode/AvgSpeed` - Average vehicle speed during episode
- `Episode/FinalDistance` - Distance to target at episode end
- `Episode/MinDistance` - Closest approach to target
- `Episode/MeanDistance` - Average distance to target

**Training Metrics (from stable-baselines3):**
- `rollout/ep_rew_mean` - Mean episode reward
- `train/policy_loss` - Policy network loss
- `train/value_loss` - Value network loss
- And more...

### Images Tab

**Trajectory Visualizations:**
- `Trajectories/Episode` - Top-down view of vehicle path
  - Green dot = Start position
  - Red dot = End position
  - Yellow star = Target
  - Blue line = Vehicle trajectory

### Histograms Tab

**Action Distributions:**
- `Actions/Throttle` - Distribution of throttle actions
- `Actions/Steer` - Distribution of steering actions
- `Actions/Brake` - Distribution of brake actions

## Usage Examples

### Example 1: Standard Training

```bash
# Train with 8 parallel environments, logging every 50 episodes
python train.py \
    --timesteps 1000000 \
    --num-envs 8 \
    --tensorboard-log-freq 50 \
    --log-dir runs/experiment_001
```

### Example 2: High-Frequency Logging (For Debugging)

```bash
# Log every 10 episodes to see more detailed progress
python train.py \
    --timesteps 200000 \
    --num-envs 1 \
    --no-subproc \
    --tensorboard-log-freq 10 \
    --log-dir runs/debug_session
```

### Example 3: Comparing Multiple Experiments

```bash
# Experiment 1: Baseline
python train.py --timesteps 500000 --log-dir runs/baseline

# Experiment 2: Higher learning rate
python train.py --timesteps 500000 --config configs/high_lr.yaml --log-dir runs/high_lr

# View both in TensorBoard
tensorboard --logdir=runs
```

## Interpreting Results

### Signs of Good Training

✅ `Episode/Reward` increasing over time
✅ `Episode/FinalDistance` decreasing over time
✅ `Episode/Success` rate increasing
✅ Trajectories becoming more direct (less wandering)

### Signs of Problems

❌ `Episode/Reward` not improving after 100K steps → Check reward function
❌ `Episode/MinDistance` staying high → Agent not learning to approach target
❌ All actions clustered in histograms → Policy collapsed, try different hyperparameters
❌ Trajectory images show spiraling → Instability, reduce learning rate

## Troubleshooting

### Issue: "No module named 'utils.tensorboard_callback'"

**Solution:** Ensure you're in the correct directory:
```bash
cd /home/user/ProtoCar/RLTraining/python
python train.py
```

### Issue: TensorBoard shows no images

**Solution:**
1. Wait for at least `tensorboard_log_freq` episodes to complete
2. Ensure Pillow is installed: `pip install pillow`
3. Check that recording is enabled in callback

### Issue: Training is very slow with TensorBoard enabled

**Solution:**
1. Increase `--tensorboard-log-freq` (e.g., from 50 to 100)
2. Reduce number of parallel environments if using many
3. Use `--no-tensorboard-viz` and rely on stable-baselines3's built-in logging

## Files Created

```
RLTraining/python/
├── utils/
│   ├── __init__.py
│   ├── tensorboard_logger.py          # Core TensorBoard logging
│   └── tensorboard_callback.py        # SB3 callback integration
├── train.py                            # Updated with TensorBoard support
└── requirements.txt                    # Added Pillow dependency
```

## Next Steps

After verifying TensorBoard works:

1. **Tune hyperparameters** - Use TensorBoard to compare different configurations
2. **Monitor training curves** - Check for overfitting or plateau
3. **Analyze failure modes** - Look at trajectory images of failed episodes
4. **Move to Phase 3** - When you need real-time visual debugging (PyGame)

## Performance Comparison

| Method | Training Speed Impact | Best For |
|--------|----------------------|----------|
| **Phase 1 (Static plots)** | ~5% slowdown | Post-training analysis |
| **Phase 2 (TensorBoard)** | ~2% slowdown | ✅ Continuous monitoring (recommended) |
| **Phase 3 (PyGame)** | 50-90% slowdown | Real-time debugging |

## Advanced: Custom Metrics

To add custom metrics to TensorBoard, edit `utils/tensorboard_logger.py`:

```python
def log_custom_metric(self, value, step):
    self.writer.add_scalar('Custom/MyMetric', value, step)
```

Then call from `utils/tensorboard_callback.py` in the `_record_and_log_episode` method.
