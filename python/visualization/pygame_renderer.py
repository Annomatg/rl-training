"""
PyGame real-time renderer for RL training visualization.
Provides live visualization of vehicle navigation episodes.
"""
import pygame
import numpy as np
from collections import deque


class RealTimeRenderer:
    """Real-time PyGame renderer for debugging trained agents."""

    def __init__(self, width=1200, height=900, fps=30, map_size=100):
        """
        Initialize PyGame renderer.

        Args:
            width: Window width in pixels
            height: Window height in pixels
            fps: Target frames per second
            map_size: Size of the map in meters (for scaling)
        """
        pygame.init()
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("ProtoCar RL Training - Live View")
        self.clock = pygame.time.Clock()
        self.fps = fps

        # Window layout
        self.width = width
        self.height = height
        self.map_area_width = width - 300  # Leave 300px for stats panel
        self.map_area_height = height

        # Colors
        self.BLACK = (0, 0, 0)
        self.WHITE = (255, 255, 255)
        self.BLUE = (0, 100, 255)
        self.GREEN = (0, 255, 0)
        self.RED = (255, 0, 0)
        self.YELLOW = (255, 255, 0)
        self.ORANGE = (255, 165, 0)
        self.GRAY = (100, 100, 100)
        self.DARK_GRAY = (40, 40, 40)
        self.LIGHT_BLUE = (100, 150, 255)

        # Rendering config
        self.map_size = map_size
        self.scale = min(self.map_area_width, self.map_area_height) / map_size * 0.9
        self.offset = (self.map_area_width // 2, self.map_area_height // 2)

        # Trail
        self.trail = deque(maxlen=200)

        # Fonts
        self.font_large = pygame.font.Font(None, 32)
        self.font_medium = pygame.font.Font(None, 24)
        self.font_small = pygame.font.Font(None, 18)

        # Running flag
        self.running = True

    def world_to_screen(self, world_pos):
        """
        Convert world coordinates to screen coordinates.

        Args:
            world_pos: (x, z) position in world space

        Returns:
            (x, y) position in screen space
        """
        x = int(world_pos[0] * self.scale + self.offset[0])
        y = int(world_pos[1] * self.scale + self.offset[1])
        return (x, y)

    def render(self, state, episode_info=None):
        """
        Render current state.

        Args:
            state: Dictionary with vehicle, target, enemies, attacks, raycasts
            episode_info: Dictionary with episode statistics

        Returns:
            True to continue, False to quit
        """
        # Handle pygame events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE or event.key == pygame.K_q:
                    self.running = False
                    return False
                elif event.key == pygame.K_SPACE:
                    # Pause functionality (could be extended)
                    pass

        # Clear screen
        self.screen.fill(self.BLACK)

        # Draw map area background
        pygame.draw.rect(self.screen, self.DARK_GRAY,
                        (0, 0, self.map_area_width, self.map_area_height))

        # Draw grid
        self._draw_grid()

        # Draw target
        target_screen = self.world_to_screen(state['target_pos'])
        pygame.draw.circle(self.screen, self.YELLOW, target_screen, 20, 3)
        pygame.draw.circle(self.screen, self.YELLOW, target_screen,
                          int(5 * self.scale), 1)  # Target radius (5m)

        # Draw enemies
        for enemy in state.get('enemies', []):
            enemy_screen = self.world_to_screen(enemy['pos'])
            pygame.draw.circle(self.screen, self.RED, enemy_screen, 10)

            # Draw velocity vector
            vel = enemy['vel']
            if np.linalg.norm(vel) > 0.1:
                end_pos = [enemy['pos'][0] + vel[0], enemy['pos'][1] + vel[1]]
                end_screen = self.world_to_screen(end_pos)
                pygame.draw.line(self.screen, self.ORANGE, enemy_screen,
                               end_screen, 2)

        # Draw attacks
        for attack in state.get('attacks', []):
            attack_screen = self.world_to_screen(attack['pos'])
            radius_screen = int(attack['radius'] * self.scale)

            # Pulsing effect based on time to impact
            alpha = min(255, int(255 * (1 - attack.get('time_to_impact', 0) / 5.0)))
            alpha = max(50, alpha)

            # Draw attack zone
            pygame.draw.circle(self.screen, (255, 100, 100),
                             attack_screen, radius_screen, 3)

        # Draw vehicle trail
        vehicle_screen = self.world_to_screen(state['vehicle_pos'])
        self.trail.append(vehicle_screen)

        if len(self.trail) > 1:
            pygame.draw.lines(self.screen, self.LIGHT_BLUE, False,
                            list(self.trail), 3)

        # Draw vehicle
        pygame.draw.circle(self.screen, self.BLUE, vehicle_screen, 12)
        pygame.draw.circle(self.screen, self.WHITE, vehicle_screen, 12, 2)

        # Draw forward direction arrow
        rotation = state['vehicle_rotation']
        forward_len = 20
        forward_end = (
            vehicle_screen[0] + int(np.cos(rotation) * forward_len),
            vehicle_screen[1] + int(np.sin(rotation) * forward_len)
        )
        pygame.draw.line(self.screen, self.GREEN, vehicle_screen,
                        forward_end, 4)
        # Arrow head
        pygame.draw.circle(self.screen, self.GREEN, forward_end, 4)

        # Draw raycasts (if available)
        if 'raycasts' in state and state['raycasts']:
            for raycast in state['raycasts']:
                if raycast.get('hit', False):
                    angle = raycast['angle']
                    distance = raycast['distance']
                    end_x = state['vehicle_pos'][0] + np.cos(angle) * distance
                    end_y = state['vehicle_pos'][1] + np.sin(angle) * distance
                    end_screen = self.world_to_screen([end_x, end_y])
                    pygame.draw.line(self.screen, (255, 150, 150),
                                   vehicle_screen, end_screen, 1)

        # Draw stats panel
        self._draw_stats_panel(state, episode_info)

        # Draw controls hint
        self._draw_controls()

        # Update display
        pygame.display.flip()
        self.clock.tick(self.fps)

        return True

    def _draw_grid(self):
        """Draw reference grid on map."""
        grid_size = int(10 * self.scale)  # 10 meter grid

        # Vertical lines
        for x in range(0, self.map_area_width, grid_size):
            pygame.draw.line(self.screen, (50, 50, 50), (x, 0),
                           (x, self.map_area_height), 1)

        # Horizontal lines
        for y in range(0, self.map_area_height, grid_size):
            pygame.draw.line(self.screen, (50, 50, 50), (0, y),
                           (self.map_area_width, y), 1)

        # Center crosshair
        pygame.draw.line(self.screen, self.GRAY,
                        (self.offset[0] - 20, self.offset[1]),
                        (self.offset[0] + 20, self.offset[1]), 2)
        pygame.draw.line(self.screen, self.GRAY,
                        (self.offset[0], self.offset[1] - 20),
                        (self.offset[0], self.offset[1] + 20), 2)

    def _draw_stats_panel(self, state, info):
        """Draw statistics panel on the right side."""
        panel_x = self.map_area_width + 10
        panel_y = 20

        # Panel background
        pygame.draw.rect(self.screen, (20, 20, 20),
                        (self.map_area_width, 0, 300, self.height))

        # Title
        title = self.font_large.render("Episode Info", True, self.WHITE)
        self.screen.blit(title, (panel_x, panel_y))
        panel_y += 50

        if info is None:
            info = {}

        # Episode stats
        stats = [
            ("Episode", info.get('episode', 'N/A')),
            ("Step", info.get('step', 0)),
            ("", ""),  # Spacer
            ("Reward", f"{info.get('total_reward', 0):.1f}"),
            ("Last Step", f"{info.get('last_reward', 0):.2f}"),
            ("", ""),  # Spacer
            ("Speed", f"{state.get('vehicle_speed', 0):.1f} m/s"),
            ("", ""),  # Spacer
        ]

        # Calculate distance to target
        vehicle_pos = np.array(state['vehicle_pos'])
        target_pos = np.array(state['target_pos'])
        distance = np.linalg.norm(vehicle_pos - target_pos)

        stats.append(("Distance", f"{distance:.1f} m"))
        stats.append(("", ""))  # Spacer

        if 'success_rate' in info:
            stats.append(("Success Rate", f"{info['success_rate']:.1%}"))

        # Draw stats
        for label, value in stats:
            if label == "":
                panel_y += 15
                continue

            label_text = self.font_small.render(label + ":", True, self.GRAY)
            self.screen.blit(label_text, (panel_x, panel_y))

            value_text = self.font_medium.render(str(value), True, self.WHITE)
            self.screen.blit(value_text, (panel_x + 120, panel_y - 3))

            panel_y += 30

        # Draw velocity vector indicator
        panel_y += 20
        vel_label = self.font_small.render("Velocity:", True, self.GRAY)
        self.screen.blit(vel_label, (panel_x, panel_y))
        panel_y += 25

        vel = state.get('vehicle_velocity', [0, 0])
        vel_scale = 3
        vel_center = (panel_x + 75, panel_y + 50)
        pygame.draw.circle(self.screen, self.DARK_GRAY, vel_center, 50, 1)
        if np.linalg.norm(vel) > 0.1:
            vel_end = (
                vel_center[0] + int(vel[0] * vel_scale),
                vel_center[1] + int(vel[1] * vel_scale)
            )
            pygame.draw.line(self.screen, self.LIGHT_BLUE, vel_center, vel_end, 3)
            pygame.draw.circle(self.screen, self.LIGHT_BLUE, vel_end, 5)

    def _draw_controls(self):
        """Draw control hints at bottom."""
        hints = [
            "ESC/Q: Quit",
            "SPACE: Pause (future)",
        ]

        y = self.height - 60
        for hint in hints:
            text = self.font_small.render(hint, True, self.GRAY)
            self.screen.blit(text, (10, y))
            y += 20

    def reset_trail(self):
        """Clear trajectory trail."""
        self.trail.clear()

    def close(self):
        """Close PyGame window."""
        pygame.quit()
        self.running = False
