"""
Reward Function Optimization System

This script provides utilities for:
1. Generating C# RewardCalculator.cs from parameter configurations
2. Tracking experiments and results
3. Suggesting next parameters using Bayesian Optimization
4. Saving/extracting reward parameters for model reproducibility
"""

import json
import os
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import numpy as np

# Import path configuration
from path_utils import PathConfig


def extract_reward_params_from_cs(cs_file_path: str) -> Dict[str, float]:
    """
    Extract reward parameters from RewardCalculator.cs

    Args:
        cs_file_path: Path to RewardCalculator.cs

    Returns:
        Dict of parameter names to values
    """
    if not os.path.exists(cs_file_path):
        return {}

    with open(cs_file_path, 'r') as f:
        content = f.read()

    params = {}
    # Match const float PARAM_NAME = value;
    pattern = r'private const float (\w+) = ([\d.eE+-]+)f;'
    matches = re.findall(pattern, content)

    for name, value in matches:
        # Convert parameter names from UPPER_CASE to lower_case
        param_name = name.lower()
        params[param_name] = float(value)

    return params


def save_reward_params_to_model(params: Dict[str, float], model_dir: str) -> None:
    """
    Save reward parameters to JSON file alongside model

    Args:
        params: Dict of parameter names to values
        model_dir: Directory containing model.zip (will create reward_params.json there)
    """
    save_path = Path(model_dir) / "reward_params.json"
    with open(save_path, 'w') as f:
        json.dump(params, f, indent=2)
    print(f"Saved reward parameters to: {save_path}")


class RewardCodeGenerator:
    """Generates C# RewardCalculator.cs code from parameters"""

    @staticmethod
    def generate_reward_calculator(params: Dict[str, float], output_path: str) -> None:
        """Generate RewardCalculator.cs with specified parameters"""

        # Extract parameters with defaults
        progress_weight = params.get('progress_weight', 1.0)
        speed_bonus_factor = params.get('speed_bonus_factor', 0.01)
        alignment_threshold = params.get('alignment_threshold', 0.8)
        alignment_bonus_weight = params.get('alignment_bonus_weight', 0.2)
        success_distance = params.get('success_distance', 1.5)
        success_reward = params.get('success_reward', 50.0)
        timeout_penalty = params.get('timeout_penalty', -10.0)
        reverse_penalty = params.get('reverse_penalty', 0.0)
        steering_smoothness_penalty = params.get('steering_smoothness_penalty', 0.0)
        negative_progress_penalty = params.get('negative_progress_penalty', 0.0)
        low_speed_threshold = params.get('low_speed_threshold', 0.0)
        low_speed_penalty = params.get('low_speed_penalty', 0.0)
        no_progress_threshold = params.get('no_progress_threshold', 0.0)
        no_progress_penalty = params.get('no_progress_penalty', 0.0)
        enemy_collision_penalty = params.get('enemy_collision_penalty', 0.0)
        front_obstacle_penalty = params.get('front_obstacle_penalty', 0.0)
        throttle_factor = params.get('throttle_factor', 0.5)
        obstacle_danger_radius = params.get('obstacle_danger_radius', 0.3)
        obstacle_proximity_weight = params.get('obstacle_proximity_weight', 2.0)
        progress_gate_factor = params.get('progress_gate_factor', 0.5)

        # Generate optional code sections
        reverse_penalty_code = ""
        if reverse_penalty > 0:
            reverse_penalty_code = f"\n        // Penalty for driving backward\n        if (input.Throttle < 0)\n            reward -= {reverse_penalty}f * Math.Abs(input.Throttle);"

        steering_smoothness_code = ""
        if steering_smoothness_penalty > 0:
            steering_smoothness_code = f"\n        // Penalty for aggressive steering (encourages smooth control)\n        reward -= {steering_smoothness_penalty}f * Math.Abs(input.Steer);"

        negative_progress_code = ""
        if negative_progress_penalty > 0:
            negative_progress_code = f"\n        // Penalty for moving away from target\n        if (progress < 0)\n            reward += progress * {negative_progress_penalty}f;"

        low_speed_code = ""
        if low_speed_threshold > 0 and low_speed_penalty > 0:
            low_speed_code = f"\n        // Penalty for low speed\n        if (speed < {low_speed_threshold}f)\n            reward -= {low_speed_penalty}f;"

        no_progress_code = ""
        if no_progress_threshold > 0 and no_progress_penalty > 0:
            no_progress_code = f"\n        // Penalty for making no progress\n        if (Math.Abs(progress) < {no_progress_threshold}f)\n            reward -= {no_progress_penalty}f;"

        # Obstacle proximity penalty and progress gating (replaces old throttle-dependent penalty)
        obstacle_code = ""
        if obstacle_proximity_weight > 0 or progress_gate_factor > 0:
            obstacle_code = f"""
        // Obstacle proximity penalty (smooth, max-based across all 6 sensors)
        float[] sensors = {{sensor0, sensor1, sensor2, sensor3, sensor4, sensor5}};
        float[] sensorWeights = {{1.0f, 1.0f, 0.5f, 1.0f, 0.5f, 0.25f}};
        float maxPenalty = 0f;
        float minDist = 1.0f;

        for (int i = 0; i < 6; i++)
        {{
            if (sensors[i] < OBSTACLE_DANGER_RADIUS)
            {{
                float proximity = 1f - sensors[i] / OBSTACLE_DANGER_RADIUS;
                float penalty = OBSTACLE_PROXIMITY_WEIGHT * sensorWeights[i] * proximity * proximity;
                if (penalty > maxPenalty) maxPenalty = penalty;
            }}
            if (sensors[i] < minDist) minDist = sensors[i];
        }}

        reward -= maxPenalty;

        // Progress gating: scale down progress/alignment rewards near obstacles
        float progressScale = 1.0f;
        if (PROGRESS_GATE_FACTOR > 0 && minDist < OBSTACLE_DANGER_RADIUS)
        {{
            float normalizedProximity = 1f - minDist / OBSTACLE_DANGER_RADIUS;
            progressScale = 1f - PROGRESS_GATE_FACTOR * normalizedProximity;
        }}"""

        code = f'''using System;
using CarsProto.Infrastructure.Math;
using CarsProto.RLEnvironment.Sensors;
using CarsProto.Vehicle.Interfaces;

namespace CarsProto.RLEnvironment;

/// <summary>
/// Calculates rewards for RL training.
///
/// AUTO-GENERATED CODE:
/// This file is automatically generated by RLTraining/python/reward_optimizer.py
/// The RewardCodeGenerator class creates this file from reward parameter configurations.
///
/// DO NOT EDIT MANUALLY:
/// - Manual changes will be overwritten during optimization experiments
/// - To modify reward logic, update RewardCodeGenerator.generate_reward_calculator() in reward_optimizer.py
/// - To tune parameters, modify reward_config.json or use run_batch_optimization.py
///
/// RELATIONSHIP:
/// reward_optimizer.py (generates) -> RewardCalculator.cs (builds) -> CarsProto.RLEnvironment.dll (loads) -> vehicle_env.py
///
/// Parameters optimized via Bayesian Optimization
/// </summary>
public class RewardCalculator
{{
    // Optimized reward parameters
    private const float PROGRESS_WEIGHT = {progress_weight}f;
    private const float SPEED_BONUS_FACTOR = {speed_bonus_factor}f;
    private const float ALIGNMENT_THRESHOLD = {alignment_threshold}f;
    private const float ALIGNMENT_BONUS_WEIGHT = {alignment_bonus_weight}f;
    private const float SUCCESS_DISTANCE = {success_distance}f;
    private const float SUCCESS_REWARD = {success_reward}f;
    private const float TIMEOUT_PENALTY = {timeout_penalty}f;
    private const float STEERING_SMOOTHNESS_PENALTY = {steering_smoothness_penalty}f;
    private const float ENEMY_COLLISION_PENALTY = {enemy_collision_penalty}f;
    private const float OBSTACLE_DANGER_RADIUS = {obstacle_danger_radius}f;
    private const float OBSTACLE_PROXIMITY_WEIGHT = {obstacle_proximity_weight}f;
    private const float PROGRESS_GATE_FACTOR = {progress_gate_factor}f;
    private int _maxSteps;
    private int _stepCount;

    public RewardCalculator(int maxSteps = 1000)
    {{
        _maxSteps = maxSteps;
        _stepCount = 0;
    }}

    /// <summary>
    /// Reset step counter for new episode.
    /// </summary>
    public void Reset()
    {{
        _stepCount = 0;
    }}

    /// <summary>
    /// Calculate reward for current step.
    /// Optimized reward function with tuned parameters.
    /// </summary>
    /// <param name="isSubstep">If true, don't increment step count (for multi-step physics per RL decision)</param>
    public float CalculateReward(Vector3 prevPos,
        Vector3 currPos,
        Quaternion currentRotation,
        float speed,
        TargetPoint targetPoint,
        VehicleInput input,
        bool enemyCollision,
        float sensor0,
        float sensor1,
        float sensor2,
        float sensor3,
        float sensor4,
        float sensor5,
        out bool done,
        bool isSubstep = false)
    {{
        done = false;

        var normalizedSpeed = speed / 25f;
        var targetPos = targetPoint.Position;

        float prevDist = (prevPos - targetPos).Length();
        float currDist = (currPos - targetPos).Length();
        float progress = prevDist - currDist;

        float reward = 0f;{obstacle_code}

        // 1. Progress reward with speed bonus (gated by obstacle proximity)
        reward += progress * (PROGRESS_WEIGHT * progressScale + SPEED_BONUS_FACTOR * normalizedSpeed);{reverse_penalty_code}{steering_smoothness_code}{negative_progress_code}{low_speed_code}{no_progress_code}

        // 2. Alignment bonus (reward for facing toward target, also gated by obstacle proximity)
        if (currDist > 0.1f)
        {{
            Vector3 toTarget = (targetPos - currPos).Normalized();
            var basis = new Matrix3(currentRotation);
            Vector3 forward = basis.Z;
            float alignment = forward.Normalized().Dot(toTarget);

            if (alignment > ALIGNMENT_THRESHOLD)
                reward += (alignment - ALIGNMENT_THRESHOLD) / (1f - ALIGNMENT_THRESHOLD) * ALIGNMENT_BONUS_WEIGHT * progressScale;
        }}

        // 3. Success reward
        if (currDist < SUCCESS_DISTANCE)
        {{
            reward += SUCCESS_REWARD;
            done = true;
        }}

        // 4. Enemy collision penalty
        if (enemyCollision && ENEMY_COLLISION_PENALTY > 0)
        {{
            reward -= ENEMY_COLLISION_PENALTY; // Collision penalty
            done = true; // Terminate episode on collision
        }}

        // 5. Timeout penalty
        // Only increment step count on actual RL steps, not physics substeps
        if (!isSubstep)
        {{
            ++_stepCount;
        }}

        if (_stepCount >= _maxSteps)
        {{
            reward += TIMEOUT_PENALTY;
            done = true;
        }}

        return reward;
    }}

    /// <summary>
    /// Get current step count.
    /// </summary>
    public int GetStepCount() => _stepCount;

    /// <summary>
    /// Get max steps per episode.
    /// </summary>
    public int GetMaxSteps() => _maxSteps;

    /// <summary>
    /// Set max steps per episode.
    /// </summary>
    public void SetMaxSteps(int maxSteps)
    {{
        _maxSteps = maxSteps;
    }}
}}
'''

        # Write to file
        with open(output_path, 'w') as f:
            f.write(code)

        print(f"Generated RewardCalculator.cs with optimized parameters")


class ExperimentTracker:
    """Tracks training experiments and results"""

    def __init__(self, db_path: Optional[str] = None):
        """
        Initialize experiment tracker.

        Args:
            db_path: Path to experiments.json file. If None, uses PathConfig.get_instance().experiments_json
        """
        if db_path is None:
            paths = PathConfig.get_instance()
            self.db_path = str(paths.experiments_json)
        else:
            self.db_path = db_path
        self.load()

    def load(self):
        """Load experiment database"""
        if os.path.exists(self.db_path):
            with open(self.db_path, 'r') as f:
                data = json.load(f)
                self.experiments = data.get('experiment_history', [])
                self.best_experiment = data.get('best_experiment')
                self.experiment_sets = data.get('experiment_sets', [])
                self.refinement_sets = data.get('refinement_sets', [])
        else:
            self.experiments = []
            self.best_experiment = None
            self.experiment_sets = []
            self.refinement_sets = []

    def save(self):
        """Save experiment database"""
        data = {
            'experiment_history': self.experiments,
            'best_experiment': self.best_experiment,
            'notes': 'Tracks all training experiments with parameters, results, and models'
        }

        # Include experiment_sets if they exist
        if hasattr(self, 'experiment_sets'):
            data['experiment_sets'] = self.experiment_sets

        # Include refinement_sets if they exist
        if hasattr(self, 'refinement_sets'):
            data['refinement_sets'] = self.refinement_sets

        with open(self.db_path, 'w') as f:
            json.dump(data, f, indent=2)
            f.flush()           # Flush Python buffers
            os.fsync(f.fileno()) # Force OS to write to disk

    def add_experiment(
        self,
        params: Dict[str, float],
        results: Dict,
        model_path: str,
        parent_id: Optional[int] = None,
        refinement_config: Optional[Dict] = None,
        seed: Optional[int] = None,
        experiment_set_id: Optional[int] = None,
        scenario_level: Optional[int] = None
    ) -> int:
        """
        Add new experiment to database

        Args:
            params: Reward parameters used in experiment
            results: Test results (success_rate, avg_reward, etc.)
            model_path: Path to trained model
            parent_id: ID of parent experiment if this is a refinement
            refinement_config: Refinement metadata (train_steps, refinement_type, etc.)
            seed: Random seed used for this experiment (optional)
            experiment_set_id: ID of experiment set this belongs to (optional)
            scenario_level: Scenario level used for training (optional, 0-2)

        Returns:
            Experiment ID
        """
        experiment_id = len(self.experiments) + 1

        experiment = {
            'id': experiment_id,
            'timestamp': datetime.now().isoformat(),
            'parameters': params,
            'results': {
                'success_rate': results.get('success_rate', 0.0),
                'avg_reward': results.get('avg_reward', 0.0),
                'std_reward': results.get('std_reward', 0.0),
                'avg_length': results.get('avg_length', 0.0),
                'n_episodes': results.get('n_episodes', 0)
            },
            'model_path': model_path
        }

        # Add refinement tracking
        if parent_id is not None:
            experiment['parent_id'] = parent_id
        if refinement_config is not None:
            experiment['refinement_config'] = refinement_config

        # Add experiment set tracking (optional fields)
        if seed is not None:
            experiment['seed'] = seed
        if experiment_set_id is not None:
            experiment['experiment_set_id'] = experiment_set_id
        if scenario_level is not None:
            experiment['scenario_level'] = scenario_level

        self.experiments.append(experiment)

        # Update best experiment using combined score (80% success rate, 20% normalized reward)
        def calculate_score(exp):
            success_rate = exp['results']['success_rate']
            avg_reward = exp['results'].get('avg_reward', 0.0)
            normalized_reward = max(0, min(1, (avg_reward + 20) / 120))
            return 0.8 * success_rate + 0.2 * normalized_reward

        current_score = calculate_score(experiment)
        if (self.best_experiment is None or
            current_score > calculate_score(self.best_experiment)):
            self.best_experiment = experiment
            print(f"\n[NEW BEST!] Success: {experiment['results']['success_rate']:.1%}, "
                  f"Reward: {experiment['results']['avg_reward']:.2f}, "
                  f"Score: {current_score:.3f}")

        self.save()
        return experiment_id

    def get_best(self) -> Optional[Dict]:
        """Get best experiment so far"""
        return self.best_experiment

    def get_history(self) -> List[Dict]:
        """Get all experiments"""
        return self.experiments

    def get_experiment_by_id(self, exp_id: int) -> Optional[Dict]:
        """
        Get experiment by ID

        Args:
            exp_id: Experiment ID to retrieve

        Returns:
            Experiment dict if found, None otherwise
        """
        for exp in self.experiments:
            if exp['id'] == exp_id:
                return exp
        return None

    def get_refinements(self, parent_id: int) -> List[Dict]:
        """
        Get all refinements of an experiment

        Args:
            parent_id: Parent experiment ID

        Returns:
            List of experiments that have this parent_id
        """
        return [exp for exp in self.experiments if exp.get('parent_id') == parent_id]


class ExperimentSetManager:
    """Manages multi-run experiment sets for statistical comparison"""

    def __init__(self, tracker: Optional[ExperimentTracker] = None):
        """
        Initialize experiment set manager.

        Args:
            tracker: ExperimentTracker instance to use. If None, creates new instance.
        """
        self.tracker = tracker if tracker is not None else ExperimentTracker()

    def create_set(
        self,
        reward_params: Dict[str, float],
        train_steps: int = 1000000,
        test_episodes: int = 100,
        seeds: List[int] = None,
        name: Optional[str] = None,
        scenario_level: Optional[int] = None
    ) -> int:
        """
        Create new experiment set.

        Args:
            reward_params: Reward parameters for this set
            train_steps: Training timesteps per experiment
            test_episodes: Test episodes per experiment
            seeds: List of seeds to use (default: [101, 202, 303, 404, 505, 606, 707, 808])
            name: Optional name for this set
            scenario_level: Optional scenario level override (0-2)

        Returns:
            Set ID
        """
        if seeds is None:
            seeds = [101, 202, 303, 404, 505, 606, 707, 808]

        set_id = len(self.tracker.experiment_sets) + 1

        # Auto-generate name if not provided
        if name is None:
            # Use first 2 varying parameters for name
            name = f"set_{set_id}"

        experiment_set = {
            'set_id': set_id,
            'name': name,
            'created_at': datetime.now().isoformat(),
            'reward_params': reward_params,
            'training_config': {
                'train_steps': train_steps,
                'test_episodes': test_episodes,
                'seeds': seeds
            },
            'experiment_ids': [],
            'statistics': {},
            'status': 'pending'
        }

        # Add scenario_level to training_config if provided
        if scenario_level is not None:
            experiment_set['training_config']['scenario_level'] = scenario_level

        self.tracker.experiment_sets.append(experiment_set)
        self.tracker.save()

        print(f"Created experiment set #{set_id}: {name}")
        print(f"  Seeds: {seeds}")
        print(f"  Train steps: {train_steps:,}")
        print(f"  Test episodes: {test_episodes}")

        return set_id

    def add_experiment_to_set(self, set_id: int, experiment_id: int) -> None:
        """
        Link an experiment to a set.

        Args:
            set_id: Experiment set ID
            experiment_id: Experiment ID to link
        """
        experiment_set = self._get_set_by_id(set_id)
        if experiment_set is None:
            raise ValueError(f"Experiment set #{set_id} not found")

        if experiment_id not in experiment_set['experiment_ids']:
            experiment_set['experiment_ids'].append(experiment_id)

            # Update status
            total_runs = len(experiment_set['training_config']['seeds'])
            completed_runs = len(experiment_set['experiment_ids'])

            if completed_runs == total_runs:
                experiment_set['status'] = 'completed'
                # Compute final statistics
                experiment_set['statistics'] = self.compute_statistics(set_id)
            elif completed_runs > 0:
                experiment_set['status'] = 'in_progress'

            self.tracker.save()

    def get_set(self, set_id: int) -> Optional[Dict]:
        """
        Retrieve set by ID with computed statistics.

        Args:
            set_id: Experiment set ID

        Returns:
            Set dict with statistics, or None if not found
        """
        experiment_set = self._get_set_by_id(set_id)
        if experiment_set is None:
            return None

        # Return copy with fresh statistics
        result = experiment_set.copy()
        result['statistics'] = self.compute_statistics(set_id)
        return result

    def compute_statistics(self, set_id: int) -> Dict:
        """
        Compute statistics for a set.

        Args:
            set_id: Experiment set ID

        Returns:
            Statistics dict with median, best/worst runs, std_dev
        """
        experiment_set = self._get_set_by_id(set_id)
        if experiment_set is None:
            raise ValueError(f"Experiment set #{set_id} not found")

        experiment_ids = experiment_set['experiment_ids']
        if not experiment_ids:
            return {
                'completed_runs': 0,
                'total_runs': len(experiment_set['training_config']['seeds'])
            }

        # Gather results from linked experiments
        success_rates = []
        avg_rewards = []
        avg_lengths = []
        experiments_data = []

        for exp_id in experiment_ids:
            exp = self.tracker.get_experiment_by_id(exp_id)
            if exp:
                success_rates.append(exp['results']['success_rate'])
                avg_rewards.append(exp['results']['avg_reward'])
                avg_lengths.append(exp['results']['avg_length'])
                experiments_data.append(exp)

        if not success_rates:
            return {
                'completed_runs': 0,
                'total_runs': len(experiment_set['training_config']['seeds'])
            }

        # Compute statistics using median (robust to outliers)
        stats = {
            'median_success_rate': float(np.median(success_rates)),
            'median_avg_reward': float(np.median(avg_rewards)),
            'median_avg_length': float(np.median(avg_lengths)),
            'std_dev_success_rate': float(np.std(success_rates)),
            'std_dev_avg_reward': float(np.std(avg_rewards)),
            'std_dev_avg_length': float(np.std(avg_lengths)),
            'completed_runs': len(experiments_data),
            'total_runs': len(experiment_set['training_config']['seeds'])
        }

        # Find best and worst runs (by success rate)
        if experiments_data:
            best_exp = max(experiments_data, key=lambda e: e['results']['success_rate'])
            worst_exp = min(experiments_data, key=lambda e: e['results']['success_rate'])

            stats['best_run'] = {
                'experiment_id': best_exp['id'],
                'success_rate': best_exp['results']['success_rate'],
                'avg_reward': best_exp['results']['avg_reward']
            }
            stats['worst_run'] = {
                'experiment_id': worst_exp['id'],
                'success_rate': worst_exp['results']['success_rate'],
                'avg_reward': worst_exp['results']['avg_reward']
            }

        return stats

    def compare_sets(self, set_ids: List[int]) -> Dict:
        """
        Compare multiple sets side-by-side.

        Args:
            set_ids: List of experiment set IDs to compare

        Returns:
            Comparison dict with sets and summary
        """
        sets_data = []
        for set_id in set_ids:
            experiment_set = self.get_set(set_id)
            if experiment_set:
                sets_data.append(experiment_set)

        return {
            'sets': sets_data,
            'comparison_count': len(sets_data)
        }

    def _get_set_by_id(self, set_id: int) -> Optional[Dict]:
        """Internal helper to find set by ID"""
        for experiment_set in self.tracker.experiment_sets:
            if experiment_set['set_id'] == set_id:
                return experiment_set
        return None


class RefinementSetManager:
    """Manages refinement sets for refining existing models with different seeds"""

    def __init__(self, tracker: Optional[ExperimentTracker] = None):
        """
        Initialize refinement set manager.

        Args:
            tracker: ExperimentTracker instance to use. If None, creates new instance.
        """
        self.tracker = tracker if tracker is not None else ExperimentTracker()

    def create_refinement_set(
        self,
        parent_id: int,
        reward_params: Dict[str, float],
        train_steps: int,
        test_episodes: int = 100,
        seeds: List[int] = None,
        name: Optional[str] = None,
        learning_rate: Optional[float] = None,
        batch_size: Optional[int] = None,
        n_epochs: Optional[int] = None,
        clip_range: Optional[float] = None,
        scenario_level: Optional[int] = None
    ) -> int:
        """
        Create new refinement set.

        Args:
            parent_id: Parent experiment ID to refine
            reward_params: Reward parameters (copied from parent)
            train_steps: Training timesteps per refinement
            test_episodes: Test episodes per refinement
            seeds: List of seeds to use (default: [101, 202, 303, 404, 505, 606, 707, 808])
            name: Optional name for this refinement set
            learning_rate: Optional PPO learning rate override
            batch_size: Optional PPO batch size override
            n_epochs: Optional PPO n_epochs override
            clip_range: Optional PPO clip_range override
            scenario_level: Optional scenario level override (0-2)

        Returns:
            Refinement set ID
        """
        if seeds is None:
            seeds = [101, 202, 303, 404, 505, 606, 707, 808]

        set_id = len(self.tracker.refinement_sets) + 1

        # Auto-generate name if not provided
        if name is None:
            name = f"refinement_of_exp_{parent_id}"

        # Build training_config with optional PPO parameters
        training_config = {
            'train_steps': train_steps,
            'test_episodes': test_episodes,
            'seeds': seeds
        }

        # Add PPO parameters if provided
        if learning_rate is not None:
            training_config['learning_rate'] = learning_rate
        if batch_size is not None:
            training_config['batch_size'] = batch_size
        if n_epochs is not None:
            training_config['n_epochs'] = n_epochs
        if clip_range is not None:
            training_config['clip_range'] = clip_range
        if scenario_level is not None:
            training_config['scenario_level'] = scenario_level

        refinement_set = {
            'set_id': set_id,
            'parent_experiment_id': parent_id,
            'name': name,
            'created_at': datetime.now().isoformat(),
            'reward_params': reward_params,
            'training_config': training_config,
            'experiment_ids': [],
            'statistics': {},
            'status': 'pending'
        }

        self.tracker.refinement_sets.append(refinement_set)
        self.tracker.save()

        print(f"Created refinement set #{set_id}: {name}")
        print(f"  Parent experiment: #{parent_id}")
        print(f"  Seeds: {seeds}")
        print(f"  Train steps: {train_steps:,}")
        print(f"  Test episodes: {test_episodes}")

        return set_id

    def add_experiment_to_refinement_set(self, set_id: int, experiment_id: int) -> None:
        """
        Link an experiment to a refinement set.

        Args:
            set_id: Refinement set ID
            experiment_id: Experiment ID to link
        """
        refinement_set = self._get_set_by_id(set_id)
        if refinement_set is None:
            raise ValueError(f"Refinement set #{set_id} not found")

        if experiment_id not in refinement_set['experiment_ids']:
            refinement_set['experiment_ids'].append(experiment_id)

            # Update status
            total_runs = len(refinement_set['training_config']['seeds'])
            completed_runs = len(refinement_set['experiment_ids'])

            if completed_runs == total_runs:
                refinement_set['status'] = 'completed'
                # Compute final statistics
                refinement_set['statistics'] = self.compute_statistics(set_id)
            elif completed_runs > 0:
                refinement_set['status'] = 'in_progress'

            self.tracker.save()

    def get_refinement_set(self, set_id: int) -> Optional[Dict]:
        """
        Retrieve refinement set by ID with computed statistics.

        Args:
            set_id: Refinement set ID

        Returns:
            Refinement set dict with statistics, or None if not found
        """
        refinement_set = self._get_set_by_id(set_id)
        if refinement_set is None:
            return None

        # Return copy with fresh statistics
        result = refinement_set.copy()
        result['statistics'] = self.compute_statistics(set_id)
        return result

    def get_refinement_sets(self) -> List[Dict]:
        """
        Get all refinement sets.

        Returns:
            List of all refinement sets
        """
        return self.tracker.refinement_sets

    def compute_statistics(self, set_id: int) -> Dict:
        """
        Compute statistics for a refinement set.

        Args:
            set_id: Refinement set ID

        Returns:
            Statistics dict with median, best/worst runs, std_dev
        """
        refinement_set = self._get_set_by_id(set_id)
        if refinement_set is None:
            raise ValueError(f"Refinement set #{set_id} not found")

        experiment_ids = refinement_set['experiment_ids']
        if not experiment_ids:
            return {
                'completed_runs': 0,
                'total_runs': len(refinement_set['training_config']['seeds'])
            }

        # Gather results from linked experiments
        success_rates = []
        avg_rewards = []
        avg_lengths = []
        experiments_data = []

        for exp_id in experiment_ids:
            exp = self.tracker.get_experiment_by_id(exp_id)
            if exp:
                success_rates.append(exp['results']['success_rate'])
                avg_rewards.append(exp['results']['avg_reward'])
                avg_lengths.append(exp['results']['avg_length'])
                experiments_data.append(exp)

        if not success_rates:
            return {
                'completed_runs': 0,
                'total_runs': len(refinement_set['training_config']['seeds'])
            }

        # Compute statistics using median (robust to outliers)
        stats = {
            'median_success_rate': float(np.median(success_rates)),
            'median_avg_reward': float(np.median(avg_rewards)),
            'median_avg_length': float(np.median(avg_lengths)),
            'std_dev_success_rate': float(np.std(success_rates)),
            'std_dev_avg_reward': float(np.std(avg_rewards)),
            'std_dev_avg_length': float(np.std(avg_lengths)),
            'completed_runs': len(experiments_data),
            'total_runs': len(refinement_set['training_config']['seeds'])
        }

        # Find best and worst runs (by success rate)
        if experiments_data:
            best_exp = max(experiments_data, key=lambda e: e['results']['success_rate'])
            worst_exp = min(experiments_data, key=lambda e: e['results']['success_rate'])

            stats['best_run'] = {
                'experiment_id': best_exp['id'],
                'success_rate': best_exp['results']['success_rate'],
                'avg_reward': best_exp['results']['avg_reward']
            }
            stats['worst_run'] = {
                'experiment_id': worst_exp['id'],
                'success_rate': worst_exp['results']['success_rate'],
                'avg_reward': worst_exp['results']['avg_reward']
            }

        return stats

    def update_set_status(self, set_id: int, status: str) -> None:
        """
        Update refinement set status.

        Args:
            set_id: Refinement set ID to update
            status: New status ('pending', 'in_progress', 'completed')
        """
        # CRITICAL: Reload tracker to get latest data from disk
        # This prevents overwriting experiments saved by subprocesses
        self.tracker.load()

        refinement_set = self._get_set_by_id(set_id)
        if refinement_set is None:
            raise ValueError(f"Refinement set #{set_id} not found")

        refinement_set['status'] = status
        self.tracker.save()

    def _get_set_by_id(self, set_id: int) -> Optional[Dict]:
        """Internal helper to find refinement set by ID"""
        for refinement_set in self.tracker.refinement_sets:
            if refinement_set['set_id'] == set_id:
                return refinement_set
        return None


def get_matching_pending_sets(
    sets_list: List[Dict],
    train_steps: int,
    seeds: List[int],
    learning_rate: Optional[float] = None,
    batch_size: Optional[int] = None,
    n_epochs: Optional[int] = None,
    clip_range: Optional[float] = None,
    scenario_level: Optional[int] = None
) -> Tuple[List[Dict], List[int]]:
    """
    Find pending/in_progress sets matching the given config.

    Generic function for both experiment sets and refinement sets.
    Ensures resume uses correct parameters.

    Args:
        sets_list: List of sets to search (experiment_sets or refinement_sets)
        train_steps: Training steps to match
        seeds: Seed list to match
        learning_rate: Optional learning rate to match (None = any)
        batch_size: Optional batch size to match (None = any)
        n_epochs: Optional n_epochs to match (None = any)
        clip_range: Optional clip_range to match (None = any)
        scenario_level: Optional scenario_level to match (None = any)

    Returns:
        Tuple of (matching_sets, completed_set_ids)
        - matching_sets: List of pending/in_progress sets matching config
        - completed_set_ids: List of IDs for completed sets
    """
    matching = []
    completed_ids = []

    for set_item in sets_list:
        config = set_item.get('training_config', {})
        status = set_item.get('status', 'pending')  # Default for old sets

        # Match on core config (REQUIRED)
        if config.get('train_steps') != train_steps:
            continue
        if config.get('seeds') != seeds:
            continue

        # Match on PPO parameters (if specified)
        # None means "don't care" - accept any value
        if learning_rate is not None and config.get('learning_rate') != learning_rate:
            continue
        if batch_size is not None and config.get('batch_size') != batch_size:
            continue
        if n_epochs is not None and config.get('n_epochs') != n_epochs:
            continue
        if clip_range is not None and config.get('clip_range') != clip_range:
            continue
        if scenario_level is not None and config.get('scenario_level') != scenario_level:
            continue

        # Categorize by status
        if status == 'completed':
            completed_ids.append(set_item['set_id'])
        else:  # pending or in_progress
            matching.append(set_item)

    return matching, completed_ids


def get_matching_pending_refinement_sets(
    ref_manager: 'RefinementSetManager',
    train_steps: int,
    seeds: List[int],
    learning_rate: Optional[float] = None,
    batch_size: Optional[int] = None,
    n_epochs: Optional[int] = None,
    clip_range: Optional[float] = None,
    scenario_level: Optional[int] = None
) -> Tuple[List[Dict], List[int]]:
    """
    Find pending/in_progress refinement sets matching the given config.

    Convenience wrapper around get_matching_pending_sets() for refinement sets.

    Args:
        ref_manager: RefinementSetManager instance
        train_steps: Training steps to match
        seeds: Seed list to match
        learning_rate: Optional learning rate to match (None = any)
        batch_size: Optional batch size to match (None = any)
        n_epochs: Optional n_epochs to match (None = any)
        clip_range: Optional clip_range to match (None = any)
        scenario_level: Optional scenario_level to match (None = any)

    Returns:
        Tuple of (matching_sets, completed_set_ids)
    """
    return get_matching_pending_sets(
        ref_manager.tracker.refinement_sets,
        train_steps,
        seeds,
        learning_rate,
        batch_size,
        n_epochs,
        clip_range,
        scenario_level
    )


class BayesianOptimizer:
    """Bayesian Optimization for reward parameters"""

    def __init__(self, param_ranges: Dict[str, Tuple[float, float]]):
        """
        Args:
            param_ranges: Dict mapping parameter names to (min, max) tuples
        """
        # Separate active parameters (variable) from fixed parameters (min == max)
        self.active_ranges = {}
        self.fixed_params = {}

        for name, (min_val, max_val) in param_ranges.items():
            if min_val < max_val:
                self.active_ranges[name] = (min_val, max_val)
            else:
                # Fixed parameter (disabled or constant)
                self.fixed_params[name] = min_val

        self.param_ranges = param_ranges  # Keep original for reference
        self.param_names = list(self.active_ranges.keys())  # Only variable params

        # Try to import scikit-optimize
        try:
            from skopt import gp_minimize
            from skopt.space import Real
            from skopt.utils import use_named_args
            self.has_skopt = True
            self.gp_minimize = gp_minimize
            self.Real = Real
            self.use_named_args = use_named_args
        except ImportError:
            print("Warning: scikit-optimize not installed. Using random search instead.")
            print("Install with: pip install scikit-optimize")
            self.has_skopt = False

    def suggest_next_params(self, experiments: List[Dict], scenario_level: Optional[int] = None) -> Dict[str, float]:
        """
        Suggest next parameters to try.

        Args:
            experiments: List of past experiments
            scenario_level: Optional scenario level to filter by (0-2). If provided, only uses
                          experiments from the same scenario. If None, uses all experiments.

        Returns:
            Dict of parameter names to suggested values
        """
        # Filter experiments by scenario if specified
        if scenario_level is not None:
            filtered_experiments = [
                exp for exp in experiments
                if exp.get('scenario_level') == scenario_level
            ]
            print(f"[INFO] Filtering by scenario_level={scenario_level}: {len(filtered_experiments)}/{len(experiments)} experiments")
            experiments = filtered_experiments

        if not experiments:
            # First experiment or no matching experiments - use defaults from middle of ranges
            params = {name: (range[0] + range[1]) / 2
                     for name, range in self.active_ranges.items()}
            # Add fixed parameters
            params.update(self.fixed_params)
            return params

        if not self.has_skopt or len(experiments) < 3:
            # Fall back to random search for first few experiments
            return self._random_search()

        # Use Bayesian Optimization
        return self._bayesian_search(experiments)

    def _random_search(self) -> Dict[str, float]:
        """Random parameter selection"""
        params = {}
        for name, (min_val, max_val) in self.active_ranges.items():
            params[name] = np.random.uniform(min_val, max_val)
        # Add fixed parameters
        params.update(self.fixed_params)
        return params

    def _bayesian_search(self, experiments: List[Dict]) -> Dict[str, float]:
        """Bayesian Optimization using Gaussian Processes"""

        # Keep full history for duplicate detection
        all_experiments = list(experiments)  # Create explicit copy

        # Limit experiments to prevent computational explosion (GP complexity is O(n³))
        MAX_EXPERIMENTS = 50
        if len(experiments) > MAX_EXPERIMENTS:
            # Hybrid strategy: keep top performers + recent experiments
            # This balances learning from good results with exploring recent search regions
            top_n = MAX_EXPERIMENTS // 2  # Half are top performers
            recent_n = MAX_EXPERIMENTS - top_n  # Half are most recent

            # Get top N best experiments by combined score (80% success + 20% reward)
            def calculate_score(exp):
                success_rate = exp['results']['success_rate']
                avg_reward = exp['results'].get('avg_reward', 0.0)
                normalized_reward = max(0, min(1, (avg_reward + 20) / 120))
                return 0.8 * success_rate + 0.2 * normalized_reward

            sorted_by_score = sorted(experiments, key=calculate_score, reverse=True)
            top_experiments = sorted_by_score[:top_n]

            # Get most recent N experiments (excluding duplicates from top)
            top_ids = {e['id'] for e in top_experiments}
            recent_experiments = [e for e in experiments[-recent_n*2:] if e['id'] not in top_ids][-recent_n:]

            # Combine and sort by ID to maintain chronological order
            experiments = sorted(top_experiments + recent_experiments, key=lambda e: e['id'])

            print(f"Using {len(experiments)} experiments: {top_n} top performers + {len(recent_experiments)} recent (out of {len(sorted_by_score)} total)")

        # Extract X (parameters) and y (optimization score, for minimization)
        # Filter out experiments with parameters outside current bounds
        X = []
        y = []
        for exp in experiments:
            # Check if all parameters are within current bounds
            param_vector = []
            valid = True
            for name in self.param_names:
                value = exp['parameters'].get(name, 0.0)
                min_val, max_val = self.active_ranges[name]
                if value < min_val or value > max_val:
                    valid = False
                    break
                param_vector.append(value)

            if valid:
                X.append(param_vector)

                # Combined optimization score:
                # - Primary: Success rate (0-1) - most important metric
                # - Secondary: Normalized avg reward - for tie-breaking and gradient
                # Weight: 80% success rate, 20% normalized reward
                success_rate = exp['results']['success_rate']
                avg_reward = exp['results'].get('avg_reward', 0.0)

                # Normalize avg_reward to 0-1 range (assuming typical range -20 to 100)
                # Successful episodes get ~50-100 reward, failed get -20 to 20
                normalized_reward = max(0, min(1, (avg_reward + 20) / 120))

                # Combined score (higher is better)
                combined_score = 0.8 * success_rate + 0.2 * normalized_reward

                y.append(-combined_score)  # Negative because we minimize

        # If no valid experiments, fall back to random search
        if len(X) == 0:
            print("No experiments within current parameter bounds. Using random search.")
            return self._random_search()

        # Show how many experiments are being used
        total_experiments = len(experiments)
        valid_experiments = len(X)
        if valid_experiments < total_experiments:
            print(f"Using {valid_experiments}/{total_experiments} experiments (filtered {total_experiments - valid_experiments} outside current bounds)")

        # Define search space (only for active parameters)
        space = [self.Real(self.active_ranges[name][0], self.active_ranges[name][1], name=name)
                 for name in self.param_names]

        # Create objective function
        @self.use_named_args(space)
        def objective(**params):
            # This is just a placeholder - we use tell/ask pattern instead
            return 0.0

        # Run Bayesian Optimization
        try:
            from skopt import Optimizer
            import time

            print(f"[INFO] Training Bayesian Optimizer with {len(X)} experiments")

            # Configure optimizer with numerical stability
            # Use dynamic random state based on number of experiments to avoid duplicate suggestions
            dynamic_seed = int(time.time() * 1000) % (2**31)  # Millisecond timestamp
            opt = Optimizer(
                space,
                n_initial_points=0,
                acq_func="EI",  # Expected Improvement
                acq_optimizer="sampling",  # Use sampling instead of LBFGS (faster)
                random_state=dynamic_seed
            )

            # Tell optimizer about previous experiments
            for x, y_val in zip(X, y):
                opt.tell(x, y_val)

            # Ask for next point to evaluate
            next_point = opt.ask()

            # Convert to dict for logging
            suggested_params = {name: float(val) for name, val in zip(self.param_names, next_point)}
            print(f"[INFO] BO suggested parameters: {suggested_params}")

            # Check if this point is too similar to ANY experiment in full history
            # (Sometimes skopt's duplicate detection doesn't work perfectly)
            print(f"[INFO] Checking duplicate distance against {len(all_experiments)} experiments")
            is_duplicate = False
            for exp in all_experiments:
                # Extract parameter vector for this experiment
                prev_params = [exp['parameters'].get(name, 0.0) for name in self.param_names]

                # Calculate Euclidean distance to previous point
                distance = sum((a - b) ** 2 for a, b in zip(next_point, prev_params)) ** 0.5

                if distance < 0.25:  # Threshold scaled for ~10 parameters
                    is_duplicate = True
                    print(f"[WARNING] Duplicate detection triggered: distance {distance:.4f} < threshold 0.25")
                    print(f"[WARNING] Too similar to experiment #{exp['id']}")
                    print(f"[WARNING] Falling back to random search instead of BO suggestion")
                    break

            if is_duplicate:
                # Fall back to random search
                return self._random_search()

            # Use already-converted dict from logging above
            next_params = suggested_params
            # Add fixed parameters
            next_params.update(self.fixed_params)
            return next_params

        except Exception as e:
            print(f"Bayesian optimization failed: {e}")
            print("Falling back to random search")
            return self._random_search()


def load_reward_config(config_path: Optional[str] = None) -> Tuple[Dict[str, float], Dict[str, Tuple[float, float]]]:
    """
    Load reward configuration from JSON.

    Args:
        config_path: Path to reward_config.json. If None, uses PathConfig.get_instance().reward_config_json

    Returns:
        Tuple of (parameters dict, ranges dict)
    """
    if config_path is None:
        paths = PathConfig.get_instance()
        config_path = str(paths.reward_config_json)

    with open(config_path, 'r') as f:
        config = json.load(f)

    params = {}
    ranges = {}

    for name, spec in config['parameters'].items():
        params[name] = spec['value']
        ranges[name] = tuple(spec['range'])

    return params, ranges


if __name__ == "__main__":
    # Example usage
    print("Reward Optimizer - Example Usage")
    print("="*60)

    # Load configuration
    params, ranges = load_reward_config()
    print(f"Loaded {len(params)} parameters")

    # Initialize tracker and optimizer
    tracker = ExperimentTracker()
    optimizer = BayesianOptimizer(ranges)

    # Suggest next parameters
    next_params = optimizer.suggest_next_params(tracker.get_history())
    print("\nSuggested parameters for next experiment:")
    for name, value in next_params.items():
        print(f"  {name}: {value:.4f}")

    # Show best experiment if any
    best = tracker.get_best()
    if best:
        print(f"\nBest experiment so far: #{best['id']}")
        print(f"  Success rate: {best['results']['success_rate']:.1%}")
        print(f"  Avg reward: {best['results']['avg_reward']:.2f}")
