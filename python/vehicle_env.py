"""
Gymnasium environment wrapper for ProtoCar RL training.
Uses pythonnet to interface with C# VehicleGymEnv.

IMPORTANT: This module changes the working directory to the project root
when imported. This is required so the C# code can find CSV config files
at "config/csv/" (e.g., VehicleConfig.csv).
"""
import os
import sys
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# Import path configuration
from path_utils import PathConfig

# Set .NET runtime configuration for better compatibility
os.environ["DOTNET_ROLL_FORWARD"] = "LatestMajor"

# Import pythonnet and configure for .NET Core runtime
try:
    # Must set runtime BEFORE importing clr (pythonnet requires explicit runtime selection)
    import pythonnet
    pythonnet.load("coreclr")

    import clr
except ImportError:
    print("ERROR: pythonnet not found. Install with: pip install pythonnet==3.0.3")
    sys.exit(1)

# Get paths from PathConfig singleton
paths = PathConfig.get_instance()

# Set working directory to project root so C# code can find CSV config files
# C# CsvConfigRepository looks for files at "config/csv/" (relative path from working directory)
# When running from RLTraining/python, we need to change to project root before loading the DLL
original_cwd = os.getcwd()
os.chdir(paths.project_root)
print(f"[INFO] Changed working directory to project root: {paths.project_root}")

dll_path = paths.dll_dir

# Verify DLL path exists
if not dll_path.exists():
    print(f"ERROR: DLL path not found: {dll_path}")
    print("\nPlease build the C# project first:")
    print("  dotnet build CarsProto.sln")
    print("\nOr run the diagnostic script:")
    print("  python check_dll.py")
    sys.exit(1)

# Check if required DLLs exist
# Note: RLEnvironment now depends on CarsProto.Vehicle (shared library) instead of CarsProto (game)
# This eliminates the GodotSharp.dll dependency that caused pythonnet compatibility issues
required_dlls = ["CarsProto.RLEnvironment.dll", "CarsProto.Vehicle.dll"]
missing_dlls = []
for dll_name in required_dlls:
    dll_file = dll_path / dll_name
    if not dll_file.exists():
        missing_dlls.append(dll_name)

if missing_dlls:
    print(f"ERROR: Required DLL(s) not found:")
    for dll in missing_dlls:
        print(f"  [X] {dll}")
    print(f"\nExpected location: {dll_path}")
    print("\nPlease build the C# project with NuGet restore:")
    print("  dotnet restore CarsProto.sln")
    print("  dotnet build CarsProto.sln")
    print("\nOr run the diagnostic script:")
    print("  python check_dll.py")
    sys.exit(1)

# Add to sys.path
sys.path.append(str(dll_path))

# Load C# assemblies
# Note: CarsProto.Vehicle.dll is loaded automatically as a dependency of CarsProto.RLEnvironment.dll
# We only need to load the RLEnvironment assembly explicitly
try:
    # Load RLEnvironment assembly (which automatically loads CarsProto.Vehicle.dll)
    clr.AddReference(str(paths.rl_environment_dll))
    print("[OK] Successfully loaded CarsProto.RLEnvironment.dll")
except Exception as e:
    print(f"ERROR: Failed to load .NET assemblies: {e}")
    print(f"\nDLL path: {dll_path}")
    print(f"\nRL Environment DLL: {paths.rl_environment_dll}")
    print("\nTroubleshooting:")
    print("1. Build RLEnvironment and Vehicle libraries:")
    print("   dotnet build RLTraining/CarsProto.RLEnvironment/CarsProto.RLEnvironment.csproj")
    print("   dotnet build CarsProto.Vehicle/CarsProto.Vehicle.csproj")
    print("2. Run diagnostic: python check_dll.py")
    print("3. Check .NET SDK: dotnet --version (need 8.0+)")
    sys.exit(1)

# Import C# types
try:
    from CarsProto.RLEnvironment import VehicleGymEnv, VehicleType
except ImportError as e:
    print(f"ERROR: Failed to import C# types: {e}")
    print("\nThis usually means:")
    print("1. DLLs are not built correctly")
    print("2. Dependency DLLs are missing")
    print("3. pythonnet + .NET 9 compatibility issue")
    print("\nRun enhanced diagnostic: python check_dotnet_compat.py")
    print("\nIf you have .NET 9, install .NET 8 SDK:")
    print("  https://dotnet.microsoft.com/download/dotnet/8.0")
    sys.exit(1)


def _parse_vehicle_type(vehicle_type_str):
    """
    Parse vehicle type string to C# VehicleType enum.

    Args:
        vehicle_type_str: "Simple" or "VehicleService" (case-insensitive)

    Returns:
        VehicleType enum value
    """
    if vehicle_type_str is None:
        return VehicleType.Simple

    vehicle_type_str = vehicle_type_str.strip().lower()
    if vehicle_type_str == "simple":
        return VehicleType.Simple
    elif vehicle_type_str == "vehicleservice":
        return VehicleType.VehicleService
    else:
        print(f"WARNING: Unknown vehicle_type '{vehicle_type_str}', defaulting to Simple")
        return VehicleType.Simple


class ProtoCarsVehicleEnv(gym.Env):
    """
    Gymnasium environment for ProtoCar vehicle training.

    Observation Space (Phase 1):
        - Vehicle state (6): velX, velY, velZ, rotY, speed, angularVel
        - Target info (3): distanceNorm, angleRad, heightDiff
        - Adaptive enemy segments (6): distance per segment with velocity-adaptive layout:
            * Forward: [FC, FL, SL, FR, SR, Back] - 3 front sensors (150°), 2 sides (90°), 1 back (120°)
            * Neutral: [S0, S1, S2, S3, S4, S5] - all equal (60° each)
            * Reverse: [Front, SL, BL, SR, BR, BC] - 1 front (120°), 2 sides (90°), 3 back sensors (150°)
        Total: 15 dimensions

    Action Space (Phase 1):
        - Throttle (continuous): [-1, 1]
        - Steer (continuous): [-1, 1]
        Total: 2 dimensions
    """

    metadata = {"render_modes": []}

    def __init__(self, seed=42, max_steps=1000, scenario_level=2, vehicle_config=None, vehicle_type="Simple", physics_steps_per_rl_step=1, episodes_per_scenario=5, env_id=-1):
        """
        Initialize the environment.

        Args:
            seed: Random seed for reproducibility
            max_steps: Maximum steps per episode (in RL decisions, not physics steps)
            scenario_level: Training scenario difficulty (0=StaticTarget)
            vehicle_config: Optional vehicle configuration name (e.g., "DefaultVehicle")
            vehicle_type: Vehicle simulation type ("Simple" or "VehicleService")
            physics_steps_per_rl_step: Number of physics simulation steps per RL decision (1-3 recommended)
                                        This simulates realistic control latency and speeds up training.
            episodes_per_scenario: Number of episodes to use the same enemy spawn pattern (default: 5)
                                   Higher values = more stable training, lower values = more pattern exploration.
            env_id: Environment ID for debugging (-1 if not set, useful for parallel training)
        """
        super().__init__()

        # Parse vehicle type to C# enum
        vehicle_type_enum = _parse_vehicle_type(vehicle_type)

        # Create C# environment
        self.env = VehicleGymEnv(
            vehicleType=vehicle_type_enum,
            seed=seed,
            maxSteps=max_steps,
            vehicleConfigName=vehicle_config,
            scenarioLevel=scenario_level,
            physicsStepsPerRLStep=physics_steps_per_rl_step,
            episodesPerScenario=episodes_per_scenario,
            envId=env_id
        )

        # Get observation and action space sizes from C# env
        obs_size = self.env.GetObservationSize()
        action_size = self.env.GetActionSize()

        # Define spaces (Phase 1: 9-dim obs, 2-dim action)
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(obs_size,),
            dtype=np.float32
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(action_size,),
            dtype=np.float32
        )

        self.scenario_level = scenario_level
        self._episode_count = 0
        self._total_reward = 0.0

    def reset(self, seed=None, options=None):
        """
        Reset the environment to initial state.

        Returns:
            observation (np.array): Initial observation
            info (dict): Additional information
        """
        # Handle seeding (gymnasium requirement)
        super().reset(seed=seed)

        # Reset C# environment
        obs_csharp = self.env.Reset()

        # Convert C# array to numpy array (optimized: direct list conversion)
        obs = np.array(list(obs_csharp), dtype=np.float32)

        self._episode_count += 1
        self._total_reward = 0.0

        info = {
            "episode": self._episode_count,
        }

        return obs, info

    def step(self, action):
        """
        Execute one step in the environment.

        Args:
            action (np.array): Action to take [throttle, steer]

        Returns:
            observation (np.array): New observation
            reward (float): Reward for this step
            terminated (bool): Whether episode ended
            truncated (bool): Whether episode was truncated
            info (dict): Additional information
        """
        # Convert numpy array to Python list (pythonnet doesn't auto-convert numpy arrays)
        action_list = action.tolist()

        # Execute step in C# environment
        result = self.env.Step(action_list)

        # Unpack result tuple (obs, reward, done, info)
        # Note: C# ValueTuple in pythonnet uses Item1, Item2, Item3, Item4 properties
        obs_csharp = result.Item1
        reward = float(result.Item2)
        done = bool(result.Item3)
        info_dict = result.Item4

        # Convert observation to numpy (optimized: direct conversion)
        obs = np.array(list(obs_csharp), dtype=np.float32)

        # Update tracking
        self._total_reward += reward

        # Build info dictionary
        info = {
            "step_count": int(info_dict["step_count"]),
            "target_distance": float(info_dict["target_distance"]),
            "vehicle_speed": float(info_dict["vehicle_speed"]),
            "episode_reward": self._total_reward,
        }

        # Gymnasium uses terminated/truncated instead of done
        terminated = done
        truncated = False  # We handle timeout in C# via done flag

        return obs, reward, terminated, truncated, info

    def get_curriculum_episode_count(self):
        """
        Get current curriculum episode count from C# environment.
        Can be called remotely via SubprocVecEnv.

        Returns:
            int: Current curriculum episode count
        """
        return int(self.env.GetCurriculumEpisodeCount())

    def set_curriculum_episode_count(self, count):
        """
        Set curriculum episode count in C# environment.
        Can be called remotely via SubprocVecEnv for curriculum restoration.

        Args:
            count (int): Curriculum episode count to set
        """
        self.env.SetCurriculumEpisodeCount(int(count))

    def close(self):
        """Clean up environment resources."""
        pass

    def render(self):
        """Rendering not implemented for Phase 1."""
        pass


def make_env(seed=42, max_steps=1000, scenario_level=2, vehicle_config=None, vehicle_type="Simple", physics_steps_per_rl_step=1, episodes_per_scenario=5, env_id=-1):
    """
    Factory function to create environment instances.
    Useful for vectorized environments.

    Args:
        seed: Random seed
        max_steps: Maximum steps per episode (in RL decisions)
        scenario_level: Training scenario difficulty (0=StaticTarget, 2=StaticObstacles)
        vehicle_config: Optional vehicle configuration name
        vehicle_type: Vehicle simulation type ("Simple" or "VehicleService")
        physics_steps_per_rl_step: Number of physics steps per RL decision (1-3 recommended)
        episodes_per_scenario: Number of episodes to use the same enemy spawn pattern (default: 5)
        env_id: Environment ID for debugging (-1 if not set)

    Returns:
        Callable that creates environment
    """
    def _init():
        return ProtoCarsVehicleEnv(seed=seed, max_steps=max_steps, scenario_level=scenario_level, vehicle_config=vehicle_config, vehicle_type=vehicle_type, physics_steps_per_rl_step=physics_steps_per_rl_step, episodes_per_scenario=episodes_per_scenario, env_id=env_id)
    return _init


if __name__ == "__main__":
    # Test environment creation and basic interaction
    print("Testing ProtoCarsVehicleEnv...")

    env = ProtoCarsVehicleEnv(seed=42, max_steps=100)

    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")

    # Test reset
    obs, info = env.reset()
    print(f"\nInitial observation shape: {obs.shape}")
    print(f"Initial observation: {obs}")

    # Test a few steps
    print("\nTesting 5 random steps...")
    for i in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Step {i+1}: reward={reward:.3f}, dist={info['target_distance']:.2f}m, speed={info['vehicle_speed']:.2f}m/s")

        if terminated or truncated:
            print("Episode ended")
            break

    env.close()
    print("\n[OK] Environment test successful!")
