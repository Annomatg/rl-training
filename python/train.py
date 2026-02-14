"""
ProtoCar RL Training Script
Train vehicle navigation agent using PPO (Proximal Policy Optimization).
"""
import argparse
import os
from pathlib import Path
import time
from datetime import datetime
import yaml
import json
import sys
import numpy as np
import re
import subprocess

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    CallbackList,
    BaseCallback,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

# Note: vehicle_env is imported lazily in main() to allow reward param restoration first

# Import shared reward parameter utilities
from reward_optimizer import (
    RewardCodeGenerator,
    extract_reward_params_from_cs,
    save_reward_params_to_model
)
from path_utils import PathConfig


class CurriculumSyncCallback(BaseCallback):
    """
    Callback to maintain a global curriculum episode count across all parallel environments.

    CRITICAL: In parallel training, each environment independently increments its local counter.
              This causes curriculum to progress num_envs times slower than intended.

              This callback maintains a GLOBAL counter that increments once per episode completion
              across ALL environments, and periodically syncs this global count to all C# environments
              (both training and evaluation environments).

    Args:
        env: Training vectorized environment (to access underlying C# environments)
        eval_env: Evaluation vectorized environment (optional, will also be synced to global count)
        initial_count: Starting curriculum count (from restored model, default 0)
        sync_frequency: Sync global count to C# environments every N episodes (default 10)
        verbose: Logging verbosity (0=none, 1=info, 2=debug)
    """
    def __init__(self, env, eval_env=None, initial_count=0, sync_frequency=10, verbose=1):
        super().__init__(verbose)
        self.env = env
        self.eval_env = eval_env
        self.global_episode_count = int(initial_count)  # Ensure Python int (not numpy.int64)
        self.sync_frequency = sync_frequency
        self.episodes_since_last_sync = 0

        if verbose >= 1:
            print(f"\n[CurriculumSync] Initialized with global count: {initial_count}")
            print(f"[CurriculumSync] Will sync to C# environments every {sync_frequency} episodes")
            if eval_env:
                print(f"[CurriculumSync] Eval environment will also be synced to global count")

    def _on_step(self) -> bool:
        """
        Called after each environment step during model.learn() (TRAINING only).
        Check for episode completions and update global counter.

        NOTE: This only counts TRAINING episodes, not evaluation episodes.
              Eval episodes (from EvalCallback) don't trigger this method, which is correct
              because curriculum should only progress based on training experience.
        """
        # Check which environments completed episodes (dones is a boolean array)
        dones = self.locals.get('dones', [])  # From TRAINING environment only
        num_completed = int(sum(dones))  # Convert to Python int (avoid numpy.int64)

        if num_completed > 0:
            # Increment global counter by number of completed episodes (training only)
            self.global_episode_count += num_completed
            self.episodes_since_last_sync += num_completed

            # Sync to C# environments if we've accumulated enough episodes
            if self.episodes_since_last_sync >= self.sync_frequency:
                self._sync_to_environments()
                self.episodes_since_last_sync = 0

        return True  # Continue training

    def _sync_to_environments(self):
        """
        Sync the global curriculum count to all C# environments (training and eval).

        The eval environment receives the same global count so it evaluates at the
        correct curriculum difficulty, but eval episodes do NOT increment the counter.
        """
        try:
            # CRITICAL: Convert to Python int for pythonnet compatibility (C# doesn't accept numpy.int64)
            count = int(self.global_episode_count)

            # Sync training environment
            base_env = self.env
            if hasattr(self.env, 'venv'):
                base_env = self.env.venv

            # Set curriculum count in all training environments
            if hasattr(base_env, 'envs'):  # DummyVecEnv
                for sub_env in base_env.envs:
                    sub_env.env.SetCurriculumEpisodeCount(count)
            elif hasattr(base_env, 'remotes'):  # SubprocVecEnv
                base_env.env_method('set_curriculum_episode_count', count)

            # Also sync evaluation environment if provided
            if self.eval_env is not None:
                eval_base_env = self.eval_env
                if hasattr(self.eval_env, 'venv'):
                    eval_base_env = self.eval_env.venv

                if hasattr(eval_base_env, 'envs'):  # DummyVecEnv
                    for sub_env in eval_base_env.envs:
                        sub_env.env.SetCurriculumEpisodeCount(count)
                elif hasattr(eval_base_env, 'remotes'):  # SubprocVecEnv
                    eval_base_env.env_method('set_curriculum_episode_count', count)

            if self.verbose >= 2:
                curriculum_progress = min(1.0, count / 10000.0) * 100
                print(f"[CurriculumSync] Global count: {count} ({curriculum_progress:.1f}% curriculum progress)")

        except Exception as e:
            if self.verbose >= 1:
                print(f"[WARNING] CurriculumSync failed: {e}")

    def _on_rollout_end(self) -> None:
        """
        Called at the end of each rollout (batch of steps).
        Ensure curriculum is synced even if we didn't hit the frequency threshold.
        """
        if self.episodes_since_last_sync > 0:
            self._sync_to_environments()
            self.episodes_since_last_sync = 0

    def get_global_count(self) -> int:
        """Get the current global curriculum episode count."""
        return self.global_episode_count


def strip_zip_extension(path_str):
    """Remove .zip extension if present (PPO.load adds it automatically)."""
    if path_str.endswith('.zip'):
        return path_str[:-4]
    return path_str


def create_clip_range_schedule(initial, final, decay_steps, total_timesteps, already_trained_steps=0):
    """
    Create a linear clip_range schedule for PPO.

    Args:
        initial: Initial clip_range value (e.g., 0.3)
        final: Final clip_range value (e.g., 0.1)
        decay_steps: Number of steps to reach final value (e.g., 300000)
        total_timesteps: Total training timesteps for THIS session
        already_trained_steps: Steps already completed in previous sessions (for refinement)

    Returns:
        Callable that takes progress_remaining (1.0 -> 0.0) and returns clip_range

    Example progression with initial=0.3, final=0.1, decay_steps=300k:
        Initial training (200k steps):
            step 0: clip_range = 0.3
            step 200k: clip_range = 0.167

        Refinement (100k more steps, already_trained_steps=200k):
            step 0 (total 200k): clip_range = 0.167 (continues!)
            step 100k (total 300k): clip_range = 0.1
    """
    def schedule(progress_remaining: float) -> float:
        """
        Progress_remaining goes from 1.0 (start of current session) to 0.0 (end).
        We add already_trained_steps offset to continue from where we left off.
        """
        # Current step in THIS training session (0 to total_timesteps)
        current_step_in_session = (1.0 - progress_remaining) * total_timesteps

        # Add offset to get TOTAL step count across all sessions
        total_current_step = already_trained_steps + current_step_in_session

        # Linear interpolation from initial to final over decay_steps
        if total_current_step >= decay_steps:
            return final
        else:
            # Linear interpolation: value = initial + (final - initial) * (total_step / decay_steps)
            progress = total_current_step / decay_steps
            return initial + (final - initial) * progress

    return schedule


def create_learning_rate_schedule(initial, final, decay_steps, total_timesteps, already_trained_steps=0):
    """
    Create a linear learning_rate schedule for PPO optimizer.

    Args:
        initial: Initial learning rate value (e.g., 3e-4)
        final: Final learning rate value (e.g., 1e-5)
        decay_steps: Number of steps to reach final value (e.g., 1000000)
        total_timesteps: Total training timesteps for THIS session
        already_trained_steps: Steps already completed in previous sessions (for refinement)

    Returns:
        Callable that takes progress_remaining (1.0 -> 0.0) and returns learning_rate

    Example progression with initial=3e-4, final=1e-5, decay_steps=1M:
        Initial training (200k steps):
            step 0: learning_rate = 3e-4
            step 200k: learning_rate = ~2.4e-4

        Refinement (300k more steps, already_trained_steps=200k):
            step 0 (total 200k): learning_rate = ~2.4e-4 (continues!)
            step 500k (total 700k): learning_rate = ~1.4e-4
            step 1000k (total 1200k): learning_rate = 1e-5
    """
    def schedule(progress_remaining: float) -> float:
        """
        Progress_remaining goes from 1.0 (start of current session) to 0.0 (end).
        We add already_trained_steps offset to continue from where we left off.
        """
        # Current step in THIS training session (0 to total_timesteps)
        current_step_in_session = (1.0 - progress_remaining) * total_timesteps

        # Add offset to get TOTAL step count across all sessions
        total_current_step = already_trained_steps + current_step_in_session

        # Linear interpolation from initial to final over decay_steps
        if total_current_step >= decay_steps:
            return final
        else:
            # Linear interpolation: value = initial + (final - initial) * (total_step / decay_steps)
            progress = total_current_step / decay_steps
            return initial + (final - initial) * progress

    return schedule


def load_config(config_path):
    """
    Load training configuration from YAML file.

    Automatically loads and merges ppo_config.yaml from the same directory.

    Returns a config dictionary with all settings for paths, environment, training, etc.
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Load PPO hyperparameters from ppo_config.yaml
    ppo_config_path = Path(config_path).parent / "ppo_config.yaml"
    if ppo_config_path.exists():
        print(f"Loading PPO hyperparameters from: {ppo_config_path}")
        with open(ppo_config_path, 'r') as f:
            ppo_config = yaml.safe_load(f)
            config['ppo'] = ppo_config.get('ppo', {})

    # Set working directory to game_data_dir if specified
    game_data_dir = config.get('paths', {}).get('game_data_dir')
    if game_data_dir:
        print(f"Setting working directory to: {game_data_dir}")
        os.chdir(game_data_dir)

    # Create output directories if they don't exist
    paths = config.get('paths', {})
    for dir_key in ['model_dir', 'log_dir', 'debug_images_dir']:
        dir_path = paths.get(dir_key)
        if dir_path:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
            print(f"Created/verified directory: {dir_path}")

    return config


def restore_reward_params_and_rebuild(params, cs_file_path, project_dir):
    """
    Restore reward parameters by regenerating RewardCalculator.cs and rebuilding

    IMPORTANT: This must be called BEFORE the DLL is loaded by pythonnet

    Args:
        params: Dict of parameter names to values
        cs_file_path: Path to RewardCalculator.cs
        project_dir: Path to C# project directory for rebuild
    """
    # IMPORTANT: flush=True required for real-time log visibility in frontend
    # Without it, Python uses block buffering (~4KB) when stdout is redirected
    print(f"\n{'='*60}", flush=True)
    print("RESTORING REWARD PARAMETERS", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"Regenerating RewardCalculator.cs with saved parameters...", flush=True)

    # Regenerate RewardCalculator.cs with saved parameters
    generator = RewardCodeGenerator()
    generator.generate_reward_calculator(params, str(cs_file_path))
    print(f"[OK] Regenerated RewardCalculator.cs", flush=True)

    # Rebuild C# project with retry logic (handles transient NuGet failures)
    print(f"Building C# project...", flush=True)
    max_retries = 3
    build_succeeded = False

    for attempt in range(1, max_retries + 1):
        result = subprocess.run(
            ["dotnet", "build", "--configuration", "Debug"],
            cwd=project_dir,
            capture_output=True,
            text=True
        )

        if result.returncode == 0:
            print("[OK] C# project rebuilt successfully", flush=True)
            if attempt > 1:
                print(f"[INFO] Build succeeded on attempt {attempt}/{max_retries}", flush=True)
            print(f"{'='*60}\n", flush=True)
            build_succeeded = True
            break
        else:
            print(f"[WARNING] Build failed on attempt {attempt}/{max_retries} (return code {result.returncode})", flush=True)

            if attempt < max_retries:
                print(f"[INFO] Clearing NuGet cache and retrying...", flush=True)
                # Clear NuGet cache to handle transient corruption issues
                cache_result = subprocess.run(
                    ["dotnet", "nuget", "locals", "all", "--clear"],
                    cwd=project_dir,
                    capture_output=True,
                    text=True
                )
                if cache_result.returncode != 0:
                    print(f"[WARNING] Failed to clear NuGet cache: {cache_result.stderr}")
            else:
                # Final attempt failed, show full error details
                print(f"stdout: {result.stdout}")
                print(f"stderr: {result.stderr}")

    if not build_succeeded:
        raise RuntimeError("Failed to rebuild C# project with restored reward parameters after 3 attempts")


def restore_curriculum_state(env, model_dir):
    """
    Restore curriculum state from saved model directory.
    Sets curriculum episode count in all environments to resume training from correct curriculum progress.

    CRITICAL: The saved curriculum_episode_count represents GLOBAL training progress.
              ALL parallel environments must be set to this SAME value so they train at
              the correct curriculum difficulty level based on total training experience.

    Args:
        env: Vectorized environment (VecNormalize, DummyVecEnv, or SubprocVecEnv)
        model_dir: Directory containing curriculum_state.json

    Returns:
        Curriculum episode count that was restored (0 if not found)
    """
    curriculum_state_path = Path(model_dir) / "curriculum_state.json"
    if not curriculum_state_path.exists():
        print("[WARNING] No curriculum_state.json found - curriculum will reset to 0")
        print("  This may cause poor performance during refinement!")
        return 0

    try:
        with open(curriculum_state_path, 'r') as f:
            curriculum_state = json.load(f)

        global_curriculum_count = curriculum_state.get("curriculum_episode_count", 0)
        print(f"Restoring curriculum state: {global_curriculum_count} episodes (global count)")

        # Unwrap environment to access underlying envs
        base_env = env
        if hasattr(env, 'venv'):  # Unwrap VecNormalize
            base_env = env.venv

        num_envs = base_env.num_envs if hasattr(base_env, 'num_envs') else len(base_env.envs) if hasattr(base_env, 'envs') else 1
        print(f"Setting all {num_envs} environments to: {global_curriculum_count} episodes each")

        # Set curriculum episode count in ALL environments to the SAME global count
        # This ensures all parallel environments use the correct curriculum difficulty level
        if hasattr(base_env, 'envs'):  # DummyVecEnv
            for i, sub_env in enumerate(base_env.envs):
                sub_env.env.SetCurriculumEpisodeCount(global_curriculum_count)
            print(f"[OK] Curriculum restored in {len(base_env.envs)} environments")
        elif hasattr(base_env, 'remotes'):  # SubprocVecEnv
            # Use env_method to call via remote wrapper
            print(f"SubprocVecEnv detected, setting curriculum via remote calls")
            try:
                # Set all environments to the same global count
                base_env.env_method('set_curriculum_episode_count', global_curriculum_count)
                print(f"[OK] Curriculum restored in {num_envs} environments via remote call")
            except Exception as e:
                print(f"[WARNING] Failed to set curriculum in SubprocVecEnv: {e}")
                return 0
        else:
            print("[WARNING] Unknown environment type, could not restore curriculum")
            return 0

        return global_curriculum_count

    except Exception as e:
        print(f"[WARNING] Failed to restore curriculum state: {e}")
        return 0


def create_training_env(seed, max_steps, normalize_obs=True, num_envs=1, use_subproc=True, vehicle_config=None, vehicle_type="Simple", physics_steps_per_rl_step=1, scenario_level=2, episodes_per_scenario=5):
    """
    Create training environment with optional normalization and parallelization.

    Args:
        seed: Random seed
        max_steps: Maximum steps per episode (in RL decisions)
        normalize_obs: Whether to normalize observations
        num_envs: Number of parallel environments (default: 1)
        use_subproc: Use SubprocVecEnv for parallelization (default: True)
                     If False, uses DummyVecEnv (single-threaded)
        vehicle_config: Optional vehicle configuration name
        vehicle_type: Vehicle simulation type ("Simple" or "VehicleService")
        physics_steps_per_rl_step: Number of physics steps per RL decision (default: 1)
        scenario_level: Training scenario difficulty (0=StaticTarget, 2=StaticObstacles, default: 2)
        episodes_per_scenario: Number of episodes to use the same enemy spawn pattern (default: 5)

    Returns:
        Vectorized environment
    """
    # Import here to avoid loading DLL before reward param restoration
    from vehicle_env import make_env

    # Create vectorized environment
    if num_envs > 1 and use_subproc:
        # Parallel environments using subprocesses (recommended for speed)
        print(f"Creating {num_envs} parallel environments using SubprocVecEnv...")
        env = SubprocVecEnv([make_env(seed=seed+i, max_steps=max_steps, scenario_level=scenario_level, vehicle_config=vehicle_config, vehicle_type=vehicle_type, physics_steps_per_rl_step=physics_steps_per_rl_step, episodes_per_scenario=episodes_per_scenario, env_id=i) for i in range(num_envs)])
    elif num_envs > 1:
        # Parallel environments using single process (for debugging)
        print(f"Creating {num_envs} environments using DummyVecEnv (single-threaded)...")
        env = DummyVecEnv([make_env(seed=seed+i, max_steps=max_steps, scenario_level=scenario_level, vehicle_config=vehicle_config, vehicle_type=vehicle_type, physics_steps_per_rl_step=physics_steps_per_rl_step, episodes_per_scenario=episodes_per_scenario, env_id=i) for i in range(num_envs)])
    else:
        # Single environment (baseline)
        print("Creating single environment...")
        env = DummyVecEnv([make_env(seed=seed, max_steps=max_steps, scenario_level=scenario_level, vehicle_config=vehicle_config, vehicle_type=vehicle_type, physics_steps_per_rl_step=physics_steps_per_rl_step, episodes_per_scenario=episodes_per_scenario, env_id=0)])

    # Optional: normalize observations and rewards for better training
    if normalize_obs:
        env = VecNormalize(
            env,
            norm_obs=True,
            norm_reward=True,
            clip_obs=10.0,
            clip_reward=10.0,
        )

    return env


def train_ppo(
    total_timesteps,
    config_path=None,
    seed=None,
    max_steps=1000,
    log_dir="logs",
    model_dir="models",
    checkpoint_freq=10000,
    normalize_obs=True,
    num_envs=1,
    use_subproc=True,
    tensorboard_visualization=True,
    tensorboard_log_freq=50,
    vehicle_config=None,
    resume_model=None,
    override_learning_rate=None,
    override_batch_size=None,
    override_n_epochs=None,
    override_clip_range=None,
    scenario_level=None,
    episodes_per_scenario=None,
):
    """
    Train PPO agent on ProtoCar vehicle navigation task.

    Args:
        total_timesteps: Total training timesteps
        config_path: Path to hyperparameter config YAML
        seed: Random seed
        max_steps: Maximum steps per episode
        log_dir: (IGNORED) Directory for tensorboard logs - uses PathConfig.logs_dir instead
        model_dir: (IGNORED) Directory to save model checkpoints - uses PathConfig.models_dir instead
        checkpoint_freq: Steps between checkpoints
        normalize_obs: Whether to normalize observations
        num_envs: Number of parallel environments (default: 1)
        use_subproc: Use SubprocVecEnv for parallelization (default: True)
        tensorboard_visualization: Enable TensorBoard trajectory visualization
        tensorboard_log_freq: Record and log episode every N episodes
        vehicle_config: Optional vehicle configuration name
        resume_model: Path to existing model to resume training from (optional)
        override_learning_rate: Override learning rate for fine-tuning (optional)
        scenario_level: Training scenario difficulty (0=StaticTarget, 2=StaticObstacles, optional)
    """
    # Get PathConfig instance for absolute paths
    paths = PathConfig.get_instance()

    # Load configuration
    if config_path and os.path.exists(config_path):
        print(f"Loading config from {config_path}")
        config = load_config(config_path)
        ppo_params = config.get("ppo", {})

        # Use config values as defaults if parameters weren't explicitly provided
        # (Check if parameters are at their default values from argparse)
        paths_config = config.get("paths", {})
        env_config = config.get("environment", {})
        training_config = config.get("training", {})
        vehicle_config_data = config.get("vehicle", {})
        tensorboard_config = config.get("tensorboard", {})

        # Extract directories from config (these override the function parameters)
        # Note: Use absolute paths from PathConfig since working directory is now project root
        # (changed in vehicle_env.py to support relative DLL loading)
        log_dir = str(paths.logs_dir)
        model_dir = str(paths.models_dir)

        # Extract environment settings (always use config if available, parameters are for override)
        # Seed: only use config if no seed was provided via command-line
        if seed is None:
            seed = env_config.get("seed", 42)  # Config seed or default to 42
        max_steps = env_config.get("max_steps_per_episode", max_steps)
        num_envs = env_config.get("num_parallel_envs", num_envs)
        physics_steps_per_rl_step = env_config.get("physics_steps_per_rl_step", 1)

        # Scenario level: command-line arg > config > default (2)
        if scenario_level is None:
            scenario_level = env_config.get("scenario_level", 2)  # Default to StaticObstacles (level 2)

        # Episodes per scenario: command-line arg > config > default (5)
        if episodes_per_scenario is None:
            episodes_per_scenario = env_config.get("episodes_per_scenario", 5)

        # Use config for normalization settings
        normalize_obs = env_config.get("normalize_observations", normalize_obs)
        use_subproc = env_config.get("use_subproc", use_subproc)

        # Use config for vehicle if not explicitly provided
        if vehicle_config is None:
            vehicle_config = vehicle_config_data.get("config_name", None)

        # Get vehicle type from config
        vehicle_type = vehicle_config_data.get("vehicle_type", "Simple")

        # Use config for training settings (only if not overridden)
        if total_timesteps == 200_000:  # Default value
            total_timesteps = training_config.get("total_timesteps", total_timesteps)
        if checkpoint_freq == 10000:  # Default value
            checkpoint_freq = training_config.get("checkpoint_frequency", checkpoint_freq)

        # Use config for tensorboard settings (only if not overridden)
        if tensorboard_visualization:  # If enabled (default)
            tensorboard_visualization = tensorboard_config.get("enabled", tensorboard_visualization)
        if tensorboard_log_freq == 50:  # Default value
            tensorboard_log_freq = tensorboard_config.get("log_frequency", tensorboard_log_freq)

    else:
        print("Using default hyperparameters")
        ppo_params = {
            "learning_rate": 3e-4,
            "n_steps": 2048,
            "batch_size": 64,
            "n_epochs": 10,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.0,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
        }
        vehicle_type = "Simple"  # Default to simple kinematic vehicle
        physics_steps_per_rl_step = 1  # Default to 1 step

        # Use provided seed or default to 42
        if seed is None:
            seed = 42

        # Use command-line scenario_level if provided, otherwise default to 2
        if scenario_level is None:
            scenario_level = 2  # Default to StaticObstacles

    # Apply PPO parameter overrides (after loading config)
    if override_batch_size is not None:
        print(f"Overriding batch_size: {ppo_params.get('batch_size', 64)} -> {override_batch_size}")
        ppo_params['batch_size'] = override_batch_size

    if override_n_epochs is not None:
        print(f"Overriding n_epochs: {ppo_params.get('n_epochs', 10)} -> {override_n_epochs}")
        ppo_params['n_epochs'] = override_n_epochs

    if override_clip_range is not None:
        print(f"Overriding clip_range: {ppo_params.get('clip_range', 0.2)} -> {override_clip_range}")
        # Disable progressive schedule if override provided
        if 'clip_range_schedule' in ppo_params:
            ppo_params['clip_range_schedule']['enabled'] = False
            print("  Disabled clip_range_schedule due to override")
        ppo_params['clip_range'] = override_clip_range

    # Create directories
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    Path(model_dir).mkdir(parents=True, exist_ok=True)

    print("\n" + "="*60, flush=True)
    if resume_model:
        print("ProtoCar RL Training - RESUME/FINE-TUNING", flush=True)
    else:
        print("ProtoCar RL Training - Phase 1", flush=True)
    print("="*60, flush=True)
    print(f"Total timesteps: {total_timesteps:,}", flush=True)
    print(f"Seed: {seed}", flush=True)
    print(f"Max steps per episode: {max_steps}", flush=True)
    print(f"Physics steps per RL step: {physics_steps_per_rl_step}", flush=True)
    print(f"Scenario level: {scenario_level} ({'StaticTarget' if scenario_level == 0 else 'StaticObstacles' if scenario_level == 2 else 'Unknown'})", flush=True)
    print(f"Vehicle type: {vehicle_type}", flush=True)
    print(f"Vehicle config: {vehicle_config or 'None (default)'}", flush=True)
    print(f"Parallel environments: {num_envs}", flush=True)
    print(f"Use SubprocVecEnv: {use_subproc}", flush=True)
    print(f"Normalize observations: {normalize_obs}", flush=True)
    print(f"Model directory: {model_dir}", flush=True)
    print(f"Log directory: {log_dir}", flush=True)
    if resume_model:
        print(f"Resuming from: {resume_model}", flush=True)
        if override_learning_rate:
            print(f"Override learning rate: {override_learning_rate}", flush=True)
    else:
        print(f"PPO parameters: {ppo_params}", flush=True)
    print("="*60 + "\n", flush=True)

    # Create environment
    print("Creating training environment...", flush=True)
    env = create_training_env(seed=seed, max_steps=max_steps, normalize_obs=normalize_obs,
                              num_envs=num_envs, use_subproc=use_subproc, vehicle_config=vehicle_config,
                              vehicle_type=vehicle_type, physics_steps_per_rl_step=physics_steps_per_rl_step,
                              scenario_level=scenario_level, episodes_per_scenario=episodes_per_scenario)

    # Create evaluation environment (separate for unbiased evaluation)
    # Always use single environment for evaluation for consistency
    eval_env = create_training_env(seed=seed+1000, max_steps=max_steps, normalize_obs=normalize_obs,
                                    num_envs=1, use_subproc=False, vehicle_config=vehicle_config,
                                    vehicle_type=vehicle_type, physics_steps_per_rl_step=physics_steps_per_rl_step,
                                    scenario_level=scenario_level, episodes_per_scenario=episodes_per_scenario)

    # Create or load PPO model
    if resume_model:
        print(f"Loading existing model from: {resume_model}", flush=True)

        # Load the model (PPO.load automatically adds .zip, so remove it if present)
        model_path = strip_zip_extension(str(resume_model))
        model = PPO.load(model_path, env=None)

        # Load normalization stats if they exist
        vec_normalize_path = Path(resume_model).parent / "vec_normalize.pkl"
        if normalize_obs and vec_normalize_path.exists():
            print(f"Loading normalization stats from: {vec_normalize_path}", flush=True)
            env = VecNormalize.load(str(vec_normalize_path), env)
            eval_env = VecNormalize.load(str(vec_normalize_path), eval_env)
            # Important: set training=True for training env, False for eval env
            env.training = True
            eval_env.training = False
            eval_env.norm_reward = False  # Don't normalize rewards during evaluation

        # CRITICAL: Restore curriculum state BEFORE any training
        # This prevents curriculum mismatch that causes 41% → 0% success rate drops
        resume_model_dir = Path(resume_model).parent
        curriculum_episode_count = restore_curriculum_state(env, resume_model_dir)
        if curriculum_episode_count > 0:
            # Also restore in eval environment
            restore_curriculum_state(eval_env, resume_model_dir)
        else:
            curriculum_episode_count = 0  # Start from 0 if no state found

        # Set the environment
        model.set_env(env)

        # CRITICAL: Restore clip_range schedule if it was used during training
        # Check if the loaded model's PPO config has a callable clip_range (indicates schedule was used)
        if callable(model.clip_range):
            print("\n[Detected progressive clip_range schedule in loaded model]", flush=True)

            # Load config to get schedule parameters
            clip_range_schedule_config = ppo_params.get('clip_range_schedule', {})
            if clip_range_schedule_config.get('enabled', False):
                initial = clip_range_schedule_config.get('initial', 0.3)
                final = clip_range_schedule_config.get('final', 0.1)
                decay_steps = clip_range_schedule_config.get('decay_steps', 300000)

                # Get already-completed timesteps from loaded model
                already_trained_steps = model.num_timesteps

                # Create schedule that accounts for already-completed steps
                # This ensures clip_range continues from where it left off, not reset to initial
                model.clip_range = create_clip_range_schedule(
                    initial=initial,
                    final=final,
                    decay_steps=decay_steps,
                    total_timesteps=total_timesteps,
                    already_trained_steps=already_trained_steps
                )

                # Calculate current clip_range value (at start of this session)
                current_clip = model.clip_range(1.0)  # progress_remaining=1.0 at start

                # Calculate final clip_range at end of this session
                final_clip = model.clip_range(0.0)  # progress_remaining=0.0 at end

                print(f"  Continuing clip_range schedule from step {already_trained_steps:,}", flush=True)
                print(f"  Current clip_range: {current_clip:.4f}", flush=True)
                print(f"  Will train for {total_timesteps:,} more steps", flush=True)
                print(f"  Final clip_range at step {already_trained_steps + total_timesteps:,}: {final_clip:.4f}", flush=True)
            else:
                print("  Warning: Schedule detected but not enabled in config - using loaded schedule", flush=True)

        # CRITICAL: Restore learning_rate schedule if it was used during training
        if callable(model.learning_rate):
            print("\n[Detected progressive learning_rate schedule in loaded model]", flush=True)

            learning_rate_schedule_config = ppo_params.get('learning_rate_schedule', {})
            if learning_rate_schedule_config.get('enabled', False):
                initial = learning_rate_schedule_config.get('initial', 3e-4)
                final = learning_rate_schedule_config.get('final', 1e-5)
                decay_steps = learning_rate_schedule_config.get('decay_steps', 1000000)

                # Get already-completed timesteps from loaded model
                already_trained_steps = model.num_timesteps

                # Create schedule that accounts for already-completed steps
                new_schedule = create_learning_rate_schedule(
                    initial=initial,
                    final=final,
                    decay_steps=decay_steps,
                    total_timesteps=total_timesteps,
                    already_trained_steps=already_trained_steps
                )

                # Update both lr_schedule and learning_rate (required by stable-baselines3)
                model.lr_schedule = new_schedule
                model.learning_rate = new_schedule

                # Calculate current and final learning rates
                current_lr = model.learning_rate(1.0)  # progress_remaining=1.0 at start
                final_lr = model.learning_rate(0.0)    # progress_remaining=0.0 at end

                print(f"  Continuing learning_rate schedule from step {already_trained_steps:,}", flush=True)
                print(f"  Current learning_rate: {current_lr:.6f}", flush=True)
                print(f"  Will train for {total_timesteps:,} more steps", flush=True)
                print(f"  Final learning_rate at step {already_trained_steps + total_timesteps:,}: {final_lr:.6f}", flush=True)
            else:
                print("  Warning: Schedule detected but not enabled in config - using loaded schedule", flush=True)

        # Override learning rate if specified
        if override_learning_rate:
            # Determine current learning rate (handle both float and callable)
            if callable(model.learning_rate):
                old_lr = model.learning_rate(1.0)  # Evaluate at start of training
            else:
                old_lr = model.learning_rate

            print(f"Overriding learning rate: {old_lr} -> {override_learning_rate}", flush=True)

            # CRITICAL: stable-baselines3 uses lr_schedule internally during training,
            # not learning_rate! We must update BOTH:
            # 1. lr_schedule - used by _update_learning_rate() during training
            # 2. learning_rate - stored for future save/load operations
            # Create constant schedule function returning override value
            constant_lr_schedule = lambda progress_remaining, lr=override_learning_rate: lr

            # Update both attributes
            model.lr_schedule = constant_lr_schedule
            model.learning_rate = constant_lr_schedule

            # Also manually update optimizer param_groups for immediate effect
            for param_group in model.policy.optimizer.param_groups:
                param_group['lr'] = override_learning_rate

            print(f"[OK] lr_schedule updated to constant: {override_learning_rate}", flush=True)
            print(f"[OK] Optimizer param_groups['lr'] updated to: {model.policy.optimizer.param_groups[0]['lr']}", flush=True)
        else:
            if callable(model.learning_rate):
                current_lr = model.learning_rate(1.0)
                print(f"Using existing learning rate schedule (current: {current_lr})")
            else:
                print(f"Using existing learning rate: {model.learning_rate}")

        # Apply additional PPO parameter overrides to resumed model
        if override_batch_size is not None:
            model.batch_size = override_batch_size
            print(f"[OK] Override batch_size set to {override_batch_size}")

        if override_n_epochs is not None:
            model.n_epochs = override_n_epochs
            print(f"[OK] Override n_epochs set to {override_n_epochs}")

        if override_clip_range is not None:
            # Create constant schedule function (PPO expects callable, not float)
            constant_clip_schedule = lambda progress_remaining, cr=override_clip_range: cr
            model.clip_range = constant_clip_schedule
            print(f"[OK] Override clip_range set to {override_clip_range}")

        # Update tensorboard log directory
        model.tensorboard_log = log_dir

        print("Model loaded successfully!", flush=True)
        print(f"Current learning rate: {model.learning_rate}", flush=True)
        print(f"Total timesteps trained so far: {model.num_timesteps}", flush=True)

    else:
        print("Initializing new PPO model...", flush=True)

        # New training starts with curriculum count = 0
        curriculum_episode_count = 0

        # Check if progressive clip_range schedule is enabled
        clip_range_schedule_config = ppo_params.get('clip_range_schedule', {})
        if clip_range_schedule_config.get('enabled', False):
            initial = clip_range_schedule_config.get('initial', 0.3)
            final = clip_range_schedule_config.get('final', 0.1)
            decay_steps = clip_range_schedule_config.get('decay_steps', 300000)

            # Create the schedule function
            ppo_params['clip_range'] = create_clip_range_schedule(
                initial=initial,
                final=final,
                decay_steps=decay_steps,
                total_timesteps=total_timesteps
            )

            print(f"\n[Progressive clip_range schedule enabled]", flush=True)
            print(f"  Initial: {initial}", flush=True)
            print(f"  Final: {final}", flush=True)
            print(f"  Decay steps: {decay_steps:,}", flush=True)
            print(f"  At step 0: {initial}", flush=True)
            print(f"  At step {decay_steps//2:,}: {initial + (final - initial) * 0.5:.3f}", flush=True)
            print(f"  At step {decay_steps:,}+: {final}", flush=True)
        else:
            print(f"\n[Fixed clip_range: {ppo_params.get('clip_range', 0.2)}]")

        # Check if progressive learning_rate schedule is enabled
        learning_rate_schedule_config = ppo_params.get('learning_rate_schedule', {})
        if learning_rate_schedule_config.get('enabled', False):
            initial = learning_rate_schedule_config.get('initial', 3e-4)
            final = learning_rate_schedule_config.get('final', 1e-5)
            decay_steps = learning_rate_schedule_config.get('decay_steps', 1000000)

            # Create the schedule function
            ppo_params['learning_rate'] = create_learning_rate_schedule(
                initial=initial,
                final=final,
                decay_steps=decay_steps,
                total_timesteps=total_timesteps
            )

            print(f"\n[Progressive learning_rate schedule enabled]", flush=True)
            print(f"  Initial: {initial}", flush=True)
            print(f"  Final: {final}", flush=True)
            print(f"  Decay steps: {decay_steps:,}", flush=True)
            print(f"  At step 0: {initial}", flush=True)
            print(f"  At step {decay_steps//2:,}: {initial + (final - initial) * 0.5:.6f}", flush=True)
            print(f"  At step {decay_steps:,}+: {final}", flush=True)
        else:
            fixed_lr = ppo_params.get('learning_rate', 3e-4)
            print(f"\n[Fixed learning_rate: {fixed_lr}]", flush=True)

        # Remove clip_range_schedule and learning_rate_schedule from ppo_params (PPO doesn't accept them)
        ppo_params_clean = {k: v for k, v in ppo_params.items()
                           if k not in ('clip_range_schedule', 'learning_rate_schedule')}

        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=log_dir,
            **ppo_params_clean
        )

        # Print model architecture
        print("\nModel architecture:", flush=True)
        print(model.policy, flush=True)

    # Setup callbacks
    callbacks = []

    # CRITICAL: Curriculum sync callback - maintain global curriculum counter
    # This ensures all parallel environments progress at the correct difficulty level
    # The eval environment is also synced so it evaluates at the correct curriculum difficulty
    curriculum_callback = CurriculumSyncCallback(
        env=env,
        eval_env=eval_env,  # Also sync eval environment to global count
        initial_count=curriculum_episode_count,
        sync_frequency=10,  # Sync every 10 episodes
        verbose=1
    )
    callbacks.append(curriculum_callback)

    # Checkpoint callback - save model periodically
    checkpoint_callback = CheckpointCallback(
        save_freq=checkpoint_freq,
        save_path=model_dir,
        name_prefix="ppo_vehicle",
        save_vecnormalize=True,
    )
    callbacks.append(checkpoint_callback)

    # Evaluation callback - evaluate on separate environment
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=model_dir,
        log_path=log_dir,
        eval_freq=5000,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )
    callbacks.append(eval_callback)

    # TensorBoard visualization callback - log trajectories and metrics
    if tensorboard_visualization:
        from utils.tensorboard_callback import TensorBoardVisualizationCallback
        tb_callback = TensorBoardVisualizationCallback(
            env=eval_env,
            log_dir=log_dir,
            log_freq=tensorboard_log_freq,
            verbose=1,
        )
        callbacks.append(tb_callback)
        print(f"TensorBoard visualization enabled (log freq: {tensorboard_log_freq} episodes)")

    callback_list = CallbackList(callbacks)

    # Train model
    print("\nStarting training...", flush=True)

    # DEBUG: Verify learning rate just before training
    if hasattr(model, 'lr_schedule') and callable(model.lr_schedule):
        actual_lr = model.lr_schedule(1.0)
        print(f"[DEBUG] lr_schedule (callable) evaluates to: {actual_lr}")
    elif callable(model.learning_rate):
        actual_lr = model.learning_rate(1.0)
        print(f"[DEBUG] learning_rate (callable) evaluates to: {actual_lr}")
    else:
        print(f"[DEBUG] learning_rate (float): {model.learning_rate}")
    print(f"[DEBUG] Optimizer param_groups[0]['lr']: {model.policy.optimizer.param_groups[0]['lr']}")

    start_time = time.time()

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callback_list,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")

    elapsed_time = time.time() - start_time

    # Create timestamped subfolder for this training session
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = Path(model_dir) / timestamp
    session_dir.mkdir(parents=True, exist_ok=True)

    # Save final model in session folder
    final_model_path = session_dir / "model"
    model.save(final_model_path)
    if resume_model:
        print(f"\n[OK] Fine-tuned model saved to NEW folder: {final_model_path}.zip", flush=True)
        print(f"[OK] Original model preserved at: {resume_model}", flush=True)
    else:
        print(f"\nFinal model saved to: {final_model_path}.zip", flush=True)

    # Also save as "latest" for backward compatibility
    latest_model_path = Path(model_dir) / "latest"
    model.save(latest_model_path)
    print(f"Latest model link: {latest_model_path}.zip", flush=True)

    # Save normalization stats if used
    if normalize_obs:
        env.save(session_dir / "vec_normalize.pkl")
        env.save(Path(model_dir) / "vec_normalize.pkl")  # Also save as latest
        print(f"Normalization stats saved to: {session_dir}/vec_normalize.pkl", flush=True)

    # Save reward parameters for reproducibility
    paths = PathConfig.get_instance()
    cs_file_path = paths.reward_calculator_cs
    reward_params = extract_reward_params_from_cs(str(cs_file_path))
    if reward_params:
        save_reward_params_to_model(reward_params, str(session_dir))
        save_reward_params_to_model(reward_params, str(model_dir))  # Also save as latest
    else:
        print("[WARNING] Could not extract reward parameters from RewardCalculator.cs")

    # Save curriculum state for reproducibility (CRITICAL for refinement!)
    try:
        print("\n[DEBUG] ===== SAVING CURRICULUM STATE =====")
        # Get the global curriculum count from the callback
        # This is the authoritative source - it tracks total episodes across all environments
        curriculum_episode_count = curriculum_callback.get_global_count()
        print(f"[DEBUG] Global curriculum count from callback: {curriculum_episode_count}")

        # Optional: Verify C# environments are in sync (for debugging)
        base_env = env
        if hasattr(env, 'venv'):  # Unwrap VecNormalize
            base_env = env.venv

        if hasattr(base_env, 'envs'):  # DummyVecEnv
            episode_counts = [int(env_wrapper.env.GetCurriculumEpisodeCount()) for env_wrapper in base_env.envs]
            print(f"[DEBUG] C# environment counts (should all be ~{curriculum_episode_count}): {episode_counts[:3]}..." if len(episode_counts) > 3 else f"{episode_counts}")
        elif hasattr(base_env, 'remotes'):  # SubprocVecEnv
            try:
                results = base_env.env_method('get_curriculum_episode_count')
                episode_counts = [int(r) for r in results]
                print(f"[DEBUG] C# environment counts (should all be ~{curriculum_episode_count}): {episode_counts[:3]}..." if len(episode_counts) > 3 else f"{episode_counts}")
            except Exception as e:
                print(f"[DEBUG] Could not verify C# environment counts: {e}")

        # Save curriculum state to JSON
        curriculum_state = {
            "curriculum_episode_count": int(curriculum_episode_count),
            "saved_at": timestamp
        }
        print(f"[DEBUG] Writing curriculum state to JSON: {curriculum_state}")
        curriculum_state_path = session_dir / "curriculum_state.json"
        print(f"[DEBUG] Curriculum state path: {curriculum_state_path}")
        with open(curriculum_state_path, 'w') as f:
            json.dump(curriculum_state, f, indent=2)
        print(f"[DEBUG] File written successfully")
        print(f"Curriculum state saved: {curriculum_episode_count} episodes", flush=True)

        # Also save as latest
        latest_curriculum_path = Path(model_dir) / "curriculum_state.json"
        with open(latest_curriculum_path, 'w') as f:
            json.dump(curriculum_state, f, indent=2)
    except Exception as e:
        print(f"[WARNING] Could not save curriculum state: {e}")

    # Print training summary
    print("\n" + "="*60, flush=True)
    print("Training Complete!", flush=True)
    print("="*60, flush=True)
    print(f"Total time: {elapsed_time/60:.2f} minutes", flush=True)
    print(f"Steps per second: {total_timesteps/elapsed_time:.0f}", flush=True)
    print(f"Final model: {final_model_path}", flush=True)
    print("="*60 + "\n", flush=True)

    env.close()
    eval_env.close()


def test_trained_model(model_path, n_episodes=10, render=False, vehicle_config=None, vehicle_type="Simple", debug_images_dir="debug_images", success_distance=None, scenario_level=None):
    """
    Test a trained model.

    Args:
        model_path: Path to trained model
        n_episodes: Number of test episodes
        render: Whether to render episodes
        vehicle_config: Optional vehicle configuration name
        vehicle_type: Vehicle simulation type ("Simple" or "VehicleService")
        debug_images_dir: Directory to save debug images/visualizations
        success_distance: Success distance threshold for determining success
        scenario_level: Training scenario difficulty (0=StaticTarget, 2=StaticObstacles, optional)
    """
    # Import here to avoid loading DLL before reward param restoration
    from vehicle_env import ProtoCarsVehicleEnv
    from debug_episode import convert_csharp_recording_to_dict
    from visualization.episode_plotter import EpisodePlotter

    print(f"\nTesting model: {model_path}", flush=True)
    print(f"Vehicle type: {vehicle_type}", flush=True)
    print(f"Vehicle config: {vehicle_config or 'None (default)'}", flush=True)
    if scenario_level is not None:
        scenario_names = {0: 'Static Target', 1: 'Moving Target', 2: 'Static Obstacles'}
        print(f"Scenario level: {scenario_level} ({scenario_names.get(scenario_level, 'Unknown')})", flush=True)

    # Load success distance from parameter or reward config (must match RewardCalculator.cs)
    if success_distance is not None:
        # Use parameter (passed from automated training)
        success_distance_threshold = success_distance
        print(f"Success threshold: {success_distance_threshold}m (from command-line argument)")
    else:
        # Fall back to reward_config.json
        paths = PathConfig.get_instance()
        reward_config_path = paths.reward_config_json
        success_distance_threshold = 1.5  # Default fallback
        if reward_config_path.exists():
            with open(reward_config_path, 'r') as f:
                reward_config = json.load(f)
                success_distance_threshold = reward_config['parameters']['success_distance']['value']
                print(f"Success threshold: {success_distance_threshold}m (from reward_config.json)")
        else:
            print(f"Warning: reward_config.json not found, using default threshold: {success_distance_threshold}m")

    # Create debug images directory if needed
    if render:
        Path(debug_images_dir).mkdir(parents=True, exist_ok=True)

    # Load model (strip .zip extension - PPO.load adds it automatically)
    model_path_clean = strip_zip_extension(str(model_path))
    model = PPO.load(model_path_clean)

    # Create environment with scenario_level
    if scenario_level is None:
        scenario_level = 2  # Default to StaticObstacles if not specified
    env = ProtoCarsVehicleEnv(seed=999, vehicle_config=vehicle_config, vehicle_type=vehicle_type, scenario_level=scenario_level)

    if render:
        env.env.EnableRecording(True)

    episode_rewards = []
    episode_lengths = []
    episode_recordings = []
    success_count = 0

    for ep in range(n_episodes):
        obs, info = env.reset()
        done = False
        episode_reward = 0
        steps = 0

        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            episode_reward += reward
            steps += 1

            if render:
                env.render()
				

        # Always get recording data for analysis
        csharp_recording = env.env.GetRecording()
        recording = convert_csharp_recording_to_dict(csharp_recording)

        if render:
            plotter = EpisodePlotter(map_size=150)
            save_path = Path(debug_images_dir) / f"debug_episode{ep+1}.png"
            plotter.plot_trajectory(recording, save_path=str(save_path))
            print(f"  Saved visualization to: {save_path}")

        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)

        # Check if target reached (independent of C# reward function's success distance)
        # Only check final distance - ignore why episode ended (C# might have different SUCCESS_DISTANCE)
        success = info["target_distance"] < success_distance_threshold
        if success:
            success_count += 1

        # Debug: Print episode results
        if not render and ep < 5:  # Only print first 5 episodes if not rendering
            result = "SUCCESS" if success else "FAILED"
            print(f"Episode {ep+1}: {result}, dist={info['target_distance']:.2f}m, reward={episode_reward:.2f}", flush=True)

        # Store episode summary (without full trajectory to keep JSON small)
        episode_recordings.append({
            "episode": ep + 1,
            "reward": float(episode_reward),
            "length": int(steps),
            "final_distance": float(info["target_distance"]),
            "success": bool(success)
            # Full trajectory saved as PNG images in debug_images/
        })

        print(f"Episode {ep+1}: reward={episode_reward:.2f}, steps={steps}, dist={info['target_distance']:.2f}m", flush=True)

    env.close()

    # Print summary
    print("\n" + "="*60, flush=True)
    print("Test Results", flush=True)
    print("="*60, flush=True)
    print(f"Episodes: {n_episodes}", flush=True)
    print(f"Average reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}", flush=True)
    print(f"Average length: {np.mean(episode_lengths):.1f} steps", flush=True)
    print(f"Success rate: {success_count}/{n_episodes} ({100*success_count/n_episodes:.1f}%)", flush=True)
    print("="*60 + "\n", flush=True)

    # Save comprehensive results to JSON for automated analysis
    # Normalize model_path to be relative to python scripts directory
    # (Use PathConfig to resolve path relative to script directory)
    from pathlib import Path as PathLib
    from path_utils import resolve_relative_path

    script_dir = PathLib(__file__).parent
    model_path_normalized = resolve_relative_path(PathLib(model_path), script_dir)
    model_path_str = str(model_path_normalized).replace('\\', '/')

    results = {
        "model_path": model_path_str,
        "n_episodes": n_episodes,
        "success_count": success_count,
        "success_rate": float(success_count / n_episodes),
        "avg_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "min_reward": float(np.min(episode_rewards)),
        "max_reward": float(np.max(episode_rewards)),
        "avg_length": float(np.mean(episode_lengths)),
        "std_length": float(np.std(episode_lengths)),
        "episodes": episode_recordings  # Detailed per-episode data with trajectories
    }

    # Ensure debug_images_dir exists before writing results
    results_path = Path(debug_images_dir) / "test_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
        f.flush()  # Ensure file is written to disk
        os.fsync(f.fileno())  # Force write to disk
    print(f"Detailed results saved to: {results_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Train ProtoCar RL agent")
    parser.add_argument("--timesteps", type=int, default=200_000,
                        help="Total training timesteps (default: 200,000)")
    parser.add_argument("--config", type=str, default="configs/training_config.yaml",
                        help="Path to training config file (paths, environment, training settings)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed (default: from config or 42)")
    parser.add_argument("--max-steps", type=int, default=1000,
                        help="Maximum steps per episode")
    parser.add_argument("--log-dir", type=str, default="logs",
                        help="Directory for tensorboard logs")
    parser.add_argument("--model-dir", type=str, default="models",
                        help="Directory to save models")
    parser.add_argument("--checkpoint-freq", type=int, default=10000,
                        help="Steps between model checkpoints")
    parser.add_argument("--no-normalize", action="store_true",
                        help="Disable observation normalization")
    parser.add_argument("--num-envs", type=int, default=8,
                        help="Number of parallel environments (default: 8, use 1 to disable)")
    parser.add_argument("--no-subproc", action="store_true",
                        help="Use DummyVecEnv instead of SubprocVecEnv (slower, for debugging)")
    parser.add_argument("--no-tensorboard-viz", action="store_true",
                        help="Disable TensorBoard trajectory visualization")
    parser.add_argument("--tensorboard-log-freq", type=int, default=50,
                        help="Record and log episode every N episodes (default: 50)")
    parser.add_argument("--test", type=str, default=None,
                        help="Test a trained model (provide model path)")
    parser.add_argument("--test-episodes", type=int, default=None,
                        help="Number of test episodes (default: 10, or from config)")
    parser.add_argument("--success-distance", type=float, default=None,
                        help="Success distance threshold in meters (overrides reward_config.json)")
    parser.add_argument("--render", action='store_true',
                        help="Render results with plotter")
    parser.add_argument("--vehicle-config", type=str, default=None,
                        help="Vehicle configuration name (e.g., 'DefaultVehicle')")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume training from existing model (provide path to model.zip)")
    parser.add_argument("--lr", type=float, default=None,
                        help="Override learning rate (useful for fine-tuning, e.g., 1e-4)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override batch size (must divide n_steps evenly)")
    parser.add_argument("--n-epochs", type=int, default=None,
                        help="Override number of epochs per update")
    parser.add_argument("--clip-range", type=float, default=None,
                        help="Override PPO clip range")
    parser.add_argument("--scenario-level", type=int, default=None,
                        help="Training scenario difficulty: 0=StaticTarget (no obstacles), 2=StaticObstacles (5 static enemies)")
    parser.add_argument("--episodes-per-scenario", type=int, default=None,
                        help="Number of episodes to use same enemy spawn pattern (default: 5 from config, 1=change every episode)")

    args = parser.parse_args()

    # Initialize path configuration early
    paths = PathConfig.get_instance()

    # CRITICAL: Restore reward parameters BEFORE loading DLL (if resuming or testing)
    # The DLL is loaded when we import vehicle_env, so we must do this first
    model_path_for_params = args.resume or args.test
    saved_success_distance = None  # Will be set if reward params are loaded
    if model_path_for_params:
        reward_params_path = paths.get_reward_params_path(str(model_path_for_params))
        if reward_params_path.exists():
            print(f"Found reward parameters at: {reward_params_path}")
            with open(reward_params_path, 'r') as f:
                saved_params = json.load(f)

            # Save success_distance for later use in testing
            saved_success_distance = saved_params.get('success_distance')

            # Restore RewardCalculator.cs and rebuild BEFORE DLL is loaded
            restore_reward_params_and_rebuild(saved_params, str(paths.reward_calculator_cs), str(paths.rl_environment_dir))
        else:
            mode = "testing" if args.test else "training"
            print(f"[WARNING] No reward_params.json found for model in {mode} mode")
            print("  Using current RewardCalculator.cs - this may cause inconsistent results!")

    # Now safe to load DLL - reward parameters have been restored if needed
    # (DLL is loaded lazily when vehicle_env is first imported in functions)

    if args.test:
        # Resolve model path to absolute BEFORE load_config changes working directory
        test_model_path = Path(args.test)
        if not test_model_path.is_absolute():
            test_model_path = Path.cwd() / test_model_path
        test_model_path = str(test_model_path.resolve())

        # Load config to get settings for tests
        config = None
        # Use absolute path from PathConfig (working directory is now project root)
        debug_images_dir = str(paths.debug_images_dir)
        vehicle_type = "Simple"  # Default
        if args.config and os.path.exists(args.config):
            config = load_config(args.config)

            # If testing, also get test settings from config
            testing_config = config.get('testing', {})
            # Use config values if command line args were not explicitly provided
            if args.test_episodes is None:
                args.test_episodes = testing_config.get('test_episodes', 10)
            if not args.render:  # Default is False
                args.render = testing_config.get('render', args.render)
            # Get vehicle config and type from config if not specified
            vehicle_config_data = config.get('vehicle', {})
            if args.vehicle_config is None:
                args.vehicle_config = vehicle_config_data.get('config_name', None)
            vehicle_type = vehicle_config_data.get('vehicle_type', vehicle_type)

        # Ensure test_episodes has a valid value if not set by config
        if args.test_episodes is None:
            args.test_episodes = 10

        # Use saved success_distance from model if not explicitly provided
        if args.success_distance is None and saved_success_distance is not None:
            args.success_distance = saved_success_distance
            print(f"Using success_distance from model: {args.success_distance}m")

        # Test mode
        try:
            test_trained_model(test_model_path, n_episodes=args.test_episodes, render=args.render,
                              vehicle_config=args.vehicle_config, vehicle_type=vehicle_type,
                              debug_images_dir=debug_images_dir, success_distance=args.success_distance,
                              scenario_level=args.scenario_level)
        finally:
            # Flush all output before exiting to ensure logs are visible
            sys.stdout.flush()
            sys.stderr.flush()
            # Force immediate exit (pythonnet CLR doesn't always shut down automatically)
            # Using os._exit() instead of sys.exit() to bypass cleanup that might hang
            os._exit(0)
    else:
        # Training mode
        # Build kwargs for train_ppo, conditionally adding scenario_level if specified
        train_kwargs = {
            'total_timesteps': args.timesteps,
            'config_path': args.config,
            'seed': args.seed,
            'max_steps': args.max_steps,
            'log_dir': args.log_dir,
            'model_dir': args.model_dir,
            'checkpoint_freq': args.checkpoint_freq,
            'normalize_obs': not args.no_normalize,
            'num_envs': args.num_envs,
            'use_subproc': not args.no_subproc,
            'tensorboard_visualization': not args.no_tensorboard_viz,
            'tensorboard_log_freq': args.tensorboard_log_freq,
            'vehicle_config': args.vehicle_config,
            'resume_model': args.resume,
            'override_learning_rate': args.lr,
            'override_batch_size': args.batch_size,
            'override_n_epochs': args.n_epochs,
            'override_clip_range': args.clip_range,
        }

        # Add scenario_level if specified via command line
        if args.scenario_level is not None:
            train_kwargs['scenario_level'] = args.scenario_level

        # Add episodes_per_scenario if specified via command line
        if args.episodes_per_scenario is not None:
            train_kwargs['episodes_per_scenario'] = args.episodes_per_scenario

        train_ppo(**train_kwargs)


if __name__ == "__main__":
    main()
