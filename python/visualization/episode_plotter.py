import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from matplotlib.animation import FuncAnimation
import json

class EpisodePlotter:
    """Static visualization of recorded episodes"""

    def __init__(self, map_size=100):
        self.map_size = map_size

    def _finalize_plot(self, fig, save_path=None):
        """Save or show the plot, then return the figure."""
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved plot to {save_path}")
            plt.close(fig)
        else:
            plt.show()
        return fig

    def plot_trajectory(self, recording, save_path=None):
        """Plot complete episode trajectory with overlays"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        # Extract data from recording
        positions = np.array([f['State']['vehicle_pos'] for f in recording['Frames']])
        target = recording['Frames'][0]['State']['target_pos']
        rewards = [f['Reward'] for f in recording['Frames']]
        timestamps = [f['Timestamp'] for f in recording['Frames']]

        segment_values = np.array([
            np.asarray(f['Observation'])[9:15]
            for f in recording['Frames']
        ])

        # Plot 1: Top-down trajectory view
        ax1 = axes[0, 0]
        ax1.set_title(f"Episode Trajectory (Reward: {recording['TotalReward']:.1f})")
        ax1.set_xlim(-self.map_size/2, self.map_size/2)
        ax1.set_ylim(-self.map_size/2, self.map_size/2)
        ax1.set_aspect('equal')
        ax1.grid(True, alpha=0.3)

        # Draw trajectory with color gradient (blue=start, red=end)
        colors = plt.cm.coolwarm(np.linspace(0, 1, len(positions)))
        for i in range(len(positions)-1):
            ax1.plot(positions[i:i+2, 0], positions[i:i+2, 1],
                    color=colors[i], linewidth=2, alpha=0.7)

        # Mark start and end
        ax1.plot(positions[0, 0], positions[0, 1], 'go', markersize=12, label='Start')
        ax1.plot(positions[-1, 0], positions[-1, 1], 'ro', markersize=12, label='End')

        # Mark target
        ax1.plot(target[0], target[1], 'y*', markersize=20, label='Target')
        ax1.add_patch(plt.Circle(target, 5, color='yellow', alpha=0.2))

        # Draw enemies (from first frame) - Phase 1: will be empty
        for enemy in recording['Frames'][0]['State']['enemies']:
            ax1.plot(enemy['pos'][0], enemy['pos'][1], 'rx', markersize=8)

        # Draw attacks if any - Phase 1: will be empty
        if recording['Frames'][0]['State']['attacks']:
            for attack in recording['Frames'][0]['State']['attacks']:
                circle = plt.Circle(attack['pos'], attack['radius'],
                                   color='red', alpha=0.3, linestyle='--')
                ax1.add_patch(circle)

        ax1.legend()

        # Plot 2: Reward over time
        ax2 = axes[0, 1]
        ax2.set_title("Reward per Step")
        ax2.plot(timestamps, rewards, linewidth=1.5)
        ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Reward")
        ax2.grid(True, alpha=0.3)

        # Plot 3: Segment values over time (0,2)
        ax3 = axes[0, 2]
        ax3.set_title("Segment values (Observation[9–11])")
        seg_colors = ['tab:blue', 'tab:orange', 'tab:green',
                      'tab:red', 'tab:purple', 'tab:brown']

        for seg_idx in range(3):
            ax3.plot(
                timestamps,
                segment_values[:, seg_idx],
                color=seg_colors[seg_idx],
                label=f"Segment {seg_idx}"
            )

        ax3.set_xlabel("Time (s)")
        ax3.set_ylabel("Value (0–1)")
        ax3.set_ylim(0, 1)
        ax3.grid(True, alpha=0.3)
        ax3.legend()

        # Plot 4: Speed over time
        ax4 = axes[1, 0]
        speeds = [f['State']['vehicle_speed'] for f in recording['Frames']]
        ax4.set_title("Vehicle Speed")
        ax4.plot(timestamps, speeds, linewidth=1.5, color='green')
        ax4.set_xlabel("Time (s)")
        ax4.set_ylabel("Speed (m/s)")
        ax4.grid(True, alpha=0.3)

        # Plot 5: Actions over time
        ax5 = axes[1, 1]
        actions = np.array([f['Action'] for f in recording['Frames']])
        ax5.set_title("Actions")
        ax5.plot(timestamps, actions[:, 0], label='Throttle', alpha=0.7)
        ax5.plot(timestamps, actions[:, 1], label='Steer', alpha=0.7)
        # Phase 1: Only 2 actions (throttle, steer), no brake
        if actions.shape[1] > 2:
            ax5.plot(timestamps, actions[:, 2], label='Brake', alpha=0.7)
        ax5.set_xlabel("Time (s)")
        ax5.set_ylabel("Action Value")
        ax5.legend()
        ax5.grid(True, alpha=0.3)

        # Plot 6: Free slot (1,2) – you can use later
        ax6 = axes[1, 2]
        ax6.set_title("Segment values (Observation[12–14])")
        for seg_idx in range(3, 6):  # 3,4,5
            ax6.plot(
                timestamps,
                segment_values[:, seg_idx],
                color=seg_colors[seg_idx],
                label=f"Segment {seg_idx}"
            )

        ax6.set_xlabel("Time (s)")
        ax6.set_ylabel("Value (0–1)")
        ax6.set_ylim(0, 1)
        ax6.grid(True, alpha=0.3)
        ax6.legend()

        plt.tight_layout()
        return self._finalize_plot(fig, save_path)

    def plot_raycast_visualization(self, frame_data, save_path=None):
        """Visualize raycasts from a specific frame"""
        fig, ax = plt.subplots(figsize=(10, 10))

        vehicle_pos = frame_data['State']['vehicle_pos']
        vehicle_rot = frame_data['State']['vehicle_rotation']

        # Draw vehicle
        ax.plot(vehicle_pos[0], vehicle_pos[1], 'bo', markersize=15, label='Vehicle')

        # Draw forward direction arrow
        forward_x = np.cos(vehicle_rot) * 5
        forward_y = np.sin(vehicle_rot) * 5
        ax.arrow(vehicle_pos[0], vehicle_pos[1], forward_x, forward_y,
                head_width=2, head_length=1, fc='blue', ec='blue', alpha=0.5)

        # Draw raycasts - Phase 1: will be empty
        if 'raycasts' in frame_data['State'] and frame_data['State']['raycasts']:
            for i, raycast in enumerate(frame_data['State']['raycasts']):
                angle = raycast['angle']
                distance = raycast['distance']
                hit = raycast['hit']

                end_x = vehicle_pos[0] + np.cos(angle) * distance
                end_y = vehicle_pos[1] + np.sin(angle) * distance

                color = 'red' if hit else 'green'
                alpha = 1.0 if hit else 0.3

                ax.plot([vehicle_pos[0], end_x], [vehicle_pos[1], end_y],
                       color=color, linewidth=1, alpha=alpha)

        # Draw enemies - Phase 1: will be empty
        for enemy in frame_data['State']['enemies']:
            ax.plot(enemy['pos'][0], enemy['pos'][1], 'rx', markersize=10)

        # Draw target
        target = frame_data['State']['target_pos']
        ax.plot(target[0], target[1], 'y*', markersize=20)

        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_title(f"Raycast Visualization (t={frame_data['Timestamp']:.2f}s)")

        return self._finalize_plot(fig, save_path)

    def compare_episodes(self, recordings, save_path=None):
        """Compare multiple episodes side by side"""
        fig, axes = plt.subplots(1, len(recordings), figsize=(6*len(recordings), 6))

        if len(recordings) == 1:
            axes = [axes]

        for idx, recording in enumerate(recordings):
            ax = axes[idx]
            positions = np.array([f['State']['vehicle_pos'] for f in recording['Frames']])
            target = recording['Frames'][0]['State']['target_pos']

            # Draw trajectory
            colors = plt.cm.coolwarm(np.linspace(0, 1, len(positions)))
            for i in range(len(positions)-1):
                ax.plot(positions[i:i+2, 0], positions[i:i+2, 1],
                       color=colors[i], linewidth=2, alpha=0.7)

            ax.plot(positions[0, 0], positions[0, 1], 'go', markersize=10)
            ax.plot(positions[-1, 0], positions[-1, 1], 'ro', markersize=10)
            ax.plot(target[0], target[1], 'y*', markersize=15)

            success = "✓" if recording['Success'] else "✗"
            ax.set_title(f"Episode {idx+1} {success}\nReward: {recording['TotalReward']:.1f}")
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return self._finalize_plot(fig, save_path)
