"""
TensorBoard logging utilities for RL training visualization.
Logs episode metrics, trajectories, and action distributions.
"""
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from io import BytesIO
from PIL import Image


class RLTensorBoardLogger:
    """Logger for RL training metrics with TensorBoard integration."""

    def __init__(self, writer):
        """
        Initialize TensorBoard logger.

        Args:
            log_dir: Directory for TensorBoard logs
        """
        self.writer = writer
        self.episode_count = 0

    def log_episode(self, recording, step):
        """
        Log episode metrics from a recording.

        Args:
            recording: Dictionary with episode data (from C# GetRecording)
            step: Global training step number
        """
        # Scalar metrics
        self.writer.add_scalar('Episode/Reward', recording['TotalReward'], step)
        self.writer.add_scalar('Episode/Length', len(recording['Frames']), step)
        self.writer.add_scalar('Episode/Success', int(recording['Success']), step)
        self.writer.add_scalar('Episode/Collisions', recording['CollisionCount'], step)

        # Average speed
        speeds = [f['State']['vehicle_speed'] for f in recording['Frames']]
        self.writer.add_scalar('Episode/AvgSpeed', np.mean(speeds), step)

        # Distance to target at end
        final_frame = recording['Frames'][-1]
        vehicle_pos = np.array(final_frame['State']['vehicle_pos'])
        target_pos = np.array(final_frame['State']['target_pos'])
        final_distance = np.linalg.norm(vehicle_pos - target_pos)
        self.writer.add_scalar('Episode/FinalDistance', final_distance, step)

    def log_training_batch(self, episode_rewards, episode_lengths, step):
        """
        Log batch statistics from stable-baselines3.

        Args:
            episode_rewards: List of episode rewards from batch
            episode_lengths: List of episode lengths from batch
            step: Global training step number
        """
        if len(episode_rewards) == 0:
            return

        self.writer.add_scalar('Training/MeanReward', np.mean(episode_rewards), step)
        self.writer.add_scalar('Training/StdReward', np.std(episode_rewards), step)
        self.writer.add_scalar('Training/MeanLength', np.mean(episode_lengths), step)
        self.writer.add_scalar('Training/SuccessRate',
                              np.mean([r > 50 for r in episode_rewards]), step)

    def log_trajectory_image(self, recording, step):
        """
        Log trajectory as image to TensorBoard.

        Args:
            recording: Dictionary with episode data
            step: Global training step number
        """
        # Create matplotlib figure
        fig, ax = plt.subplots(figsize=(6, 6))

        positions = np.array([f['State']['vehicle_pos'] for f in recording['Frames']])
        target = recording['Frames'][0]['State']['target_pos']

        # Plot trajectory
        ax.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2, alpha=0.7)
        ax.plot(positions[0, 0], positions[0, 1], 'go', markersize=10, label='Start')
        ax.plot(positions[-1, 0], positions[-1, 1], 'ro', markersize=10, label='End')
        ax.plot(target[0], target[1], 'y*', markersize=15, label='Target')

        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(f"Reward: {recording['TotalReward']:.1f}")
        ax.legend()

        # Convert to image
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        buf.seek(0)
        img = Image.open(buf)
        img_array = np.array(img)
        plt.close(fig)

        # Log to tensorboard (HWC format)
        self.writer.add_image('Trajectories/Episode', img_array, step, dataformats='HWC')

    def log_action_distribution(self, actions, step):
        """
        Log action distribution histogram.

        Args:
            actions: Array of actions (N, action_dim)
            step: Global training step number
        """
        actions = np.array(actions)
        if len(actions.shape) == 1:
            actions = actions.reshape(-1, 1)

        if actions.shape[1] >= 1:
            self.writer.add_histogram('Actions/Throttle', actions[:, 0], step)
        if actions.shape[1] >= 2:
            self.writer.add_histogram('Actions/Steer', actions[:, 1], step)
        if actions.shape[1] >= 3:
            self.writer.add_histogram('Actions/Brake', actions[:, 2], step)

    def log_distance_to_target(self, distances, step):
        """
        Log distance to target over episode.

        Args:
            distances: List of distances to target
            step: Global training step number
        """
        if len(distances) == 0:
            return

        self.writer.add_scalar('Episode/MinDistance', np.min(distances), step)
        self.writer.add_scalar('Episode/MeanDistance', np.mean(distances), step)

    def close(self):
        """Close the TensorBoard writer."""
        self.writer.close()
