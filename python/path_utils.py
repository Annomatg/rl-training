"""
Path Utilities for RL Training Scripts

Provides reusable, testable path handling operations for model directories,
timestamped folders, and path resolution to avoid duplication.

Two-layer design:
1. Pure utility functions (resolve_relative_path, extract_model_path_from_output, etc.)
2. PathConfig class - config-aware convenience layer that uses the utilities
"""

import re
import os
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
from datetime import datetime

# Module logger
logger = logging.getLogger(__name__)

# Configure logging if not already configured
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('[%(levelname)s] %(name)s: %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def resolve_relative_path(path: Path, base_dir: Path) -> Path:
    """
    Resolve a path to be relative to base_dir, avoiding duplication.

    This handles cases where:
    - path is already absolute and contains base_dir
    - path is relative but would duplicate base_dir when joined
    - path doesn't overlap with base_dir at all

    Args:
        path: The path to resolve (can be absolute or relative)
        base_dir: The base directory to make the path relative to

    Returns:
        Path object relative to base_dir (or original path if no overlap)

    Examples:
        >>> base = Path("/home/user/project")
        >>> resolve_relative_path(Path("/home/user/project/models/foo.zip"), base)
        Path("models/foo.zip")

        >>> resolve_relative_path(Path("models/foo.zip"), base)
        Path("models/foo.zip")
    """
    try:
        # If path is absolute, try to make it relative to base_dir
        if path.is_absolute():
            return path.relative_to(base_dir)
        else:
            # For relative paths, check if they contain components that overlap with base_dir
            # E.g., if path is "RLTraining/python/models/foo" and base_dir ends with "RLTraining/python"
            base_parts = base_dir.resolve().parts
            path_parts = path.parts

            # Find if there's an overlap by checking if any suffix of base_parts matches a prefix of path_parts
            for i in range(len(base_parts)):
                base_suffix = base_parts[i:]
                if len(path_parts) >= len(base_suffix):
                    if path_parts[:len(base_suffix)] == base_suffix:
                        # Found overlap, remove the overlapping prefix from path
                        return Path(*path_parts[len(base_suffix):]) if len(path_parts) > len(base_suffix) else path

            # No overlap found, resolve normally
            abs_path = (base_dir / path).resolve()
            # Try to make the resolved absolute path relative to base_dir
            return abs_path.relative_to(base_dir.resolve())
    except ValueError:
        # Path doesn't contain base_dir, return as-is
        return path


def extract_model_path_from_output(
    stdout: str,
    base_dir: Path,
    fallback: str = "models/latest.zip"
) -> str:
    """
    Extract timestamped model path from training script output.

    Searches for patterns like:
    - "Final model saved to: path/to/model.zip" (new training)
    - "Fine-tuned model saved to NEW folder: path/to/model.zip" (refinement)
    and resolves it relative to base_dir to avoid path duplication.

    Args:
        stdout: Standard output from training script
        base_dir: Base directory for path resolution (typically script directory)
        fallback: Fallback path if extraction fails

    Returns:
        String path with forward slashes for portability

    Examples:
        >>> output = "Final model saved to: /home/user/project/models/20260107_120000/model.zip"
        >>> extract_model_path_from_output(output, Path("/home/user/project"))
        'models/20260107_120000/model.zip'
    """
    # Search for model path in training output (try both patterns)
    # Pattern 1: New training (no --resume flag)
    model_path_match = re.search(r'Final model saved to: (.+?)\.zip', stdout)

    # Pattern 2: Refinement/fine-tuning (with --resume flag)
    if not model_path_match:
        model_path_match = re.search(r'Fine-tuned model saved to NEW folder: (.+?)\.zip', stdout)

    if model_path_match:
        # Extract path and convert to Path object
        extracted_path = Path(model_path_match.group(1) + ".zip")

        # Resolve relative to base_dir to avoid duplication
        resolved_path = resolve_relative_path(extracted_path, base_dir)

        # Convert to string with forward slashes for portability
        return str(resolved_path).replace('\\', '/')
    else:
        # Fallback to default
        return fallback


def get_model_directory(model_path: str) -> Path:
    """
    Get the directory containing a model file.

    Handles both .zip and non-.zip paths.

    Args:
        model_path: Path to model (e.g., "models/20260107_120000/model.zip")

    Returns:
        Path object pointing to the directory

    Examples:
        >>> get_model_directory("models/20260107_120000/model.zip")
        Path("models/20260107_120000")

        >>> get_model_directory("models/20260107_120000/model")
        Path("models/20260107_120000")
    """
    path_str = str(model_path)
    if path_str.endswith('.zip'):
        return Path(path_str[:-4]).parent
    else:
        return Path(path_str).parent


def strip_zip_extension(model_path: str) -> str:
    """
    Strip .zip extension if present (PPO.load adds it automatically).

    Args:
        model_path: Path to model file

    Returns:
        Path without .zip extension

    Examples:
        >>> strip_zip_extension("models/model.zip")
        'models/model'

        >>> strip_zip_extension("models/model")
        'models/model'
    """
    if model_path.endswith('.zip'):
        return model_path[:-4]
    return model_path


def normalize_path_separators(path: str) -> str:
    """
    Normalize path separators to forward slashes for portability.

    Args:
        path: Path string with any separator style

    Returns:
        Path string with forward slashes

    Examples:
        >>> normalize_path_separators("models\\\\20260107_120000\\\\model.zip")
        'models/20260107_120000/model.zip'
    """
    return path.replace('\\', '/')


def resolve_model_path(
    model_path_or_dir: str,
    base_dir: Optional[Path] = None
) -> Tuple[Path, Path]:
    """
    Resolve a model path to both the model file and its directory.

    Args:
        model_path_or_dir: Path to model.zip or directory containing it
        base_dir: Optional base directory for relative paths

    Returns:
        Tuple of (model_file_path, model_directory_path)

    Examples:
        >>> resolve_model_path("models/20260107_120000/model.zip")
        (Path("models/20260107_120000/model.zip"), Path("models/20260107_120000"))
    """
    if base_dir:
        model_path = base_dir / model_path_or_dir
    else:
        model_path = Path(model_path_or_dir)

    model_dir = get_model_directory(str(model_path))

    # Ensure model path has .zip extension
    if not str(model_path).endswith('.zip'):
        model_file = model_path.parent / f"{model_path.name}.zip"
    else:
        model_file = model_path

    return model_file, model_dir


def detect_project_root(
    start_dir: Optional[Path] = None,
    markers: Tuple[str, ...] = ("RLTraining.sln", ".git")
) -> Optional[Path]:
    """
    Auto-detect project root by searching upward for marker files.

    Searches from start_dir (or current directory) upward through parent
    directories until finding one of the marker files/directories.

    Args:
        start_dir: Directory to start search from (defaults to current dir)
        markers: Tuple of filenames/dirnames to search for (e.g., "RLTraining.sln", ".git")

    Returns:
        Path to project root, or None if not found

    Examples:
        >>> detect_project_root()  # Search from current directory
        Path("/home/user/rl-training")

        >>> detect_project_root(Path("/home/user/rl-training/python"))
        Path("/home/user/rl-training")
    """
    if start_dir is None:
        start_dir = Path.cwd()
    else:
        start_dir = Path(start_dir).resolve()

    current = start_dir
    logger.debug(f"Searching for project root from: {current}")

    # Traverse upward until we find a marker or reach filesystem root
    while True:
        for marker in markers:
            marker_path = current / marker
            if marker_path.exists():
                logger.info(f"Project root detected at: {current} (found {marker})")
                return current

        # Check if we've reached filesystem root
        parent = current.parent
        if parent == current:
            # Reached filesystem root without finding marker
            logger.warning(f"Project root not found (searched from {start_dir})")
            return None

        current = parent


# =============================================================================
# PathConfig Class - Config-aware convenience layer
# =============================================================================

class PathConfig:
    """
    Singleton path manager for RL training scripts.

    Provides centralized, absolute path management with auto-detection of
    project root. All paths are resolved to absolute paths to support
    running scripts from any directory.

    Singleton pattern ensures consistent path configuration across all modules.

    Examples:
        # Get singleton instance (auto-detects project root)
        paths = PathConfig.get_instance()

        # Access properties
        print(paths.project_root)
        print(paths.models_dir)
        print(paths.rl_environment_dll)

        # Use methods
        model_dir = paths.get_model_path("models/20260107_120000/model.zip")
        params_path = paths.get_reward_params_path("models/20260107_120000/model.zip")
        session_dir = paths.create_session_dir()

        # Reset singleton (useful for testing)
        PathConfig.reset_instance()
    """

    _instance: Optional['PathConfig'] = None

    def __init__(
        self,
        project_root: Optional[Path] = None,
        config_path: Optional[str] = None,
        _skip_config_load: bool = False
    ):
        """
        Initialize PathConfig (use get_instance() instead for singleton access).

        Args:
            project_root: Explicit project root (defaults to auto-detection)
            config_path: Path to training_config.yaml (defaults to configs/training_config.yaml)
            _skip_config_load: Internal flag to skip config loading (for testing)
        """
        # Detect project root
        if project_root:
            self._project_root = Path(project_root).resolve()
            logger.info(f"Using explicit project root: {self._project_root}")
        else:
            # Auto-detect from current file location
            script_dir = Path(__file__).parent.resolve()
            detected_root = detect_project_root(start_dir=script_dir)
            if detected_root is None:
                # Fallback: assume script is in python/
                logger.warning("Project root auto-detection failed, using fallback")
                self._project_root = script_dir.parent
            else:
                self._project_root = detected_root

        # Load configuration
        if not _skip_config_load:
            self._load_config(config_path)
        else:
            # Use defaults for testing
            self._python_scripts_dir = "python"
            self._rl_environment_dir = "CarsProto.RLEnvironment"
            self._models_dir = "models"
            self._logs_dir = "logs"
            self._debug_images_dir = "debug_images"
            self._configs_dir = "configs"
            self._experiments_file = "experiments.json"
            self._reward_config_file = "reward_config.json"
            self._build_config = "Debug"
            self._target_framework = "net8.0"

    def _load_config(self, config_path: Optional[str] = None) -> None:
        """Load configuration from YAML file."""
        import yaml

        # Determine config file path
        if config_path is None:
            # Default: configs/training_config.yaml relative to project root
            python_dir = self._project_root / "python"
            config_file = python_dir / "configs" / "training_config.yaml"
        else:
            config_file = Path(config_path)
            if not config_file.is_absolute():
                python_dir = self._project_root / "python"
                config_file = python_dir / config_file

        if not config_file.exists():
            logger.warning(f"Config file not found: {config_file}, using defaults")
            self._use_default_config()
            return

        logger.info(f"Loading config from: {config_file}")
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)

        # Extract paths configuration
        paths_config = config.get('paths', {})

        # Override project root if specified in config
        if paths_config.get('project_root'):
            self._project_root = Path(paths_config['project_root']).resolve()
            logger.info(f"Using project root from config: {self._project_root}")

        # Load path components (all relative to project_root or python_scripts_dir)
        self._python_scripts_dir = paths_config.get('python_scripts_dir', 'python')
        self._rl_environment_dir = paths_config.get('rl_environment_dir', 'CarsProto.RLEnvironment')
        self._models_dir = paths_config.get('models_dir', 'models')
        self._logs_dir = paths_config.get('logs_dir', 'logs')
        self._debug_images_dir = paths_config.get('debug_images_dir', 'debug_images')
        self._configs_dir = paths_config.get('configs_dir', 'configs')
        self._experiments_file = paths_config.get('experiments_file', 'experiments.json')
        self._reward_config_file = paths_config.get('reward_config_file', 'reward_config.json')
        self._build_config = paths_config.get('build_config', 'Debug')
        self._target_framework = paths_config.get('target_framework', 'net8.0')

    def _use_default_config(self) -> None:
        """Use default configuration values."""
        self._python_scripts_dir = "python"
        self._rl_environment_dir = "CarsProto.RLEnvironment"
        self._models_dir = "models"
        self._logs_dir = "logs"
        self._debug_images_dir = "debug_images"
        self._configs_dir = "configs"
        self._experiments_file = "experiments.json"
        self._reward_config_file = "reward_config.json"
        self._build_config = "Debug"
        self._target_framework = "net8.0"

    @classmethod
    def get_instance(cls, reset: bool = False) -> 'PathConfig':
        """
        Get singleton instance of PathConfig.

        Args:
            reset: If True, reset and recreate the singleton instance

        Returns:
            PathConfig singleton instance

        Example:
            paths = PathConfig.get_instance()
            print(paths.project_root)
        """
        if reset or cls._instance is None:
            cls._instance = cls()
            logger.debug("Created new PathConfig singleton instance")
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """
        Reset singleton instance (useful for testing).

        Example:
            PathConfig.reset_instance()
            paths = PathConfig.get_instance()  # Creates new instance
        """
        cls._instance = None
        logger.debug("Reset PathConfig singleton instance")

    @classmethod
    def from_config(cls, config_path: str = "configs/training_config.yaml") -> "PathConfig":
        """
        Create PathConfig from a YAML config file (deprecated, use get_instance instead).

        Args:
            config_path: Path to training_config.yaml

        Returns:
            PathConfig instance

        Example:
            paths = PathConfig.from_config("configs/training_config.yaml")
        """
        logger.warning("PathConfig.from_config() is deprecated, use PathConfig.get_instance() instead")
        return cls(config_path=config_path)

    # =============================================================================
    # Properties - Absolute paths to key directories and files
    # =============================================================================

    @property
    def project_root(self) -> Path:
        """Absolute path to project root (where CarsProto.sln is located)."""
        return self._project_root

    @property
    def python_dir(self) -> Path:
        """Absolute path to RLTraining/python directory."""
        return self._project_root / self._python_scripts_dir

    @property
    def rl_environment_dir(self) -> Path:
        """Absolute path to CarsProto.RLEnvironment directory."""
        return self._project_root / self._rl_environment_dir

    @property
    def models_dir(self) -> Path:
        """Absolute path to models directory."""
        return self.python_dir / self._models_dir

    @property
    def logs_dir(self) -> Path:
        """Absolute path to logs directory."""
        return self.python_dir / self._logs_dir

    @property
    def debug_images_dir(self) -> Path:
        """Absolute path to debug_images directory."""
        return self.python_dir / self._debug_images_dir

    @property
    def configs_dir(self) -> Path:
        """Absolute path to configs directory."""
        return self.python_dir / self._configs_dir

    @property
    def dll_dir(self) -> Path:
        """Absolute path to DLL output directory."""
        return self.rl_environment_dir / "bin" / self._build_config / self._target_framework

    @property
    def rl_environment_dll(self) -> Path:
        """Absolute path to CarsProto.RLEnvironment.dll."""
        return self.dll_dir / "CarsProto.RLEnvironment.dll"

    @property
    def reward_calculator_cs(self) -> Path:
        """Absolute path to RewardCalculator.cs."""
        return self.rl_environment_dir / "RewardCalculator.cs"

    @property
    def experiments_json(self) -> Path:
        """Absolute path to experiments.json."""
        return self.python_dir / self._experiments_file

    @property
    def reward_config_json(self) -> Path:
        """Absolute path to reward_config.json."""
        return self.python_dir / self._reward_config_file

    # =============================================================================
    # Methods - Path operations and utilities
    # =============================================================================

    def get_model_path(self, model_path: str) -> Path:
        """
        Resolve model path to absolute path.

        Args:
            model_path: Relative or absolute path to model

        Returns:
            Absolute path to model file

        Example:
            paths = PathConfig.get_instance()
            model = paths.get_model_path("models/20260107_120000/model.zip")
        """
        path = Path(model_path)
        if path.is_absolute():
            return path
        return self.python_dir / path

    def get_model_dir(self, model_path: str) -> Path:
        """
        Get directory containing a model file.

        Args:
            model_path: Path to model (e.g., "models/20260107_120000/model.zip")

        Returns:
            Absolute path to directory

        Example:
            paths = PathConfig.get_instance()
            model_dir = paths.get_model_dir("models/20260107_120000/model.zip")
        """
        abs_path = self.get_model_path(model_path)
        return get_model_directory(str(abs_path))

    def get_reward_params_path(self, model_path: str) -> Path:
        """
        Get path to reward_params.json for a given model.

        Args:
            model_path: Path to model.zip

        Returns:
            Absolute path to reward_params.json in the same directory

        Example:
            paths = PathConfig.get_instance()
            params_path = paths.get_reward_params_path("models/20260107_120000/model.zip")
        """
        model_dir = self.get_model_dir(model_path)
        return model_dir / "reward_params.json"

    def get_vec_normalize_path(self, model_path: str) -> Path:
        """
        Get path to vec_normalize.pkl for a given model.

        Args:
            model_path: Path to model.zip

        Returns:
            Absolute path to vec_normalize.pkl in the same directory

        Example:
            paths = PathConfig.get_instance()
            normalize_path = paths.get_vec_normalize_path("models/20260107_120000/model.zip")
        """
        model_dir = self.get_model_dir(model_path)
        return model_dir / "vec_normalize.pkl"

    def create_session_dir(self, base_name: str = "session") -> Path:
        """
        Create timestamped session directory for training runs.

        Args:
            base_name: Base name for directory (default: "session")

        Returns:
            Absolute path to created directory

        Example:
            paths = PathConfig.get_instance()
            session_dir = paths.create_session_dir("training")
            # Returns: models/training_20260107_120000/
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = self.models_dir / f"{base_name}_{timestamp}"
        session_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created session directory: {session_dir}")
        return session_dir

    def strip_zip(self, model_path: str) -> str:
        """
        Strip .zip extension if present (PPO.load adds it automatically).

        Args:
            model_path: Path to model file

        Returns:
            Path without .zip extension

        Example:
            paths = PathConfig.get_instance()
            clean_path = paths.strip_zip("models/model.zip")  # "models/model"
        """
        return strip_zip_extension(model_path)

    def ensure_directories(self) -> None:
        """
        Create all configured directories if they don't exist.

        Example:
            paths = PathConfig.get_instance()
            paths.ensure_directories()
        """
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.debug_images_dir.mkdir(parents=True, exist_ok=True)
        self.configs_dir.mkdir(parents=True, exist_ok=True)
        logger.debug("Ensured all directories exist")

    def verify_dll_exists(self) -> bool:
        """
        Verify that the RL environment DLL exists.

        Returns:
            True if DLL exists, False otherwise

        Example:
            paths = PathConfig.get_instance()
            if not paths.verify_dll_exists():
                print("DLL not found, please build the C# project")
        """
        exists = self.rl_environment_dll.exists()
        if exists:
            logger.info(f"DLL verified: {self.rl_environment_dll}")
        else:
            logger.error(f"DLL not found: {self.rl_environment_dll}")
        return exists

    def log_paths(self) -> None:
        """
        Log all configured paths for debugging.

        Example:
            paths = PathConfig.get_instance()
            paths.log_paths()
        """
        logger.info("=" * 80)
        logger.info("PathConfig - Configured Paths")
        logger.info("=" * 80)
        logger.info(f"Project Root:        {self.project_root}")
        logger.info(f"Python Scripts:      {self.python_dir}")
        logger.info(f"RL Environment:      {self.rl_environment_dir}")
        logger.info(f"Models:              {self.models_dir}")
        logger.info(f"Logs:                {self.logs_dir}")
        logger.info(f"Debug Images:        {self.debug_images_dir}")
        logger.info(f"Configs:             {self.configs_dir}")
        logger.info(f"DLL Directory:       {self.dll_dir}")
        logger.info(f"RL Environment DLL:  {self.rl_environment_dll}")
        logger.info(f"Reward Calculator:   {self.reward_calculator_cs}")
        logger.info(f"Experiments JSON:    {self.experiments_json}")
        logger.info(f"Reward Config JSON:  {self.reward_config_json}")
        logger.info("=" * 80)

    def __repr__(self) -> str:
        """String representation showing key paths."""
        return (
            f"PathConfig(\n"
            f"  project_root={self.project_root},\n"
            f"  python_dir={self.python_dir},\n"
            f"  models_dir={self.models_dir},\n"
            f"  rl_environment_dir={self.rl_environment_dir}\n"
            f")"
        )
