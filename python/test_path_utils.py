"""
Unit tests for path_utils module

Run with: python -m pytest test_path_utils.py -v
Or: python test_path_utils.py
"""

import unittest
from pathlib import Path
import tempfile
import os
from path_utils import (
    resolve_relative_path,
    extract_model_path_from_output,
    get_model_directory,
    strip_zip_extension,
    normalize_path_separators,
    resolve_model_path,
    detect_project_root,
    PathConfig,
)


class TestResolveRelativePath(unittest.TestCase):
    """Test resolve_relative_path function"""

    def setUp(self):
        # Use a consistent base directory for testing
        self.base_dir = Path("/home/user/project")

    def test_absolute_path_within_base(self):
        """Absolute path that contains base_dir should become relative"""
        path = Path("/home/user/project/models/foo.zip")
        result = resolve_relative_path(path, self.base_dir)
        self.assertEqual(result, Path("models/foo.zip"))

    def test_simple_relative_path(self):
        """Simple relative path should remain relative"""
        path = Path("models/foo.zip")
        result = resolve_relative_path(path, self.base_dir)
        self.assertEqual(result, Path("models/foo.zip"))

    def test_absolute_path_outside_base(self):
        """Absolute path outside base_dir should return as-is"""
        path = Path("/other/location/model.zip")
        result = resolve_relative_path(path, self.base_dir)
        # Should return original path since it doesn't contain base_dir
        self.assertEqual(result, path)

    def test_nested_subdirectories(self):
        """Handle paths with multiple nested subdirectories"""
        path = Path("/home/user/project/models/20260107_120000/model.zip")
        result = resolve_relative_path(path, self.base_dir)
        self.assertEqual(result, Path("models/20260107_120000/model.zip"))

    def test_relative_path_with_base_dir_overlap(self):
        """Handle relative path that contains base_dir components as prefix"""
        # Simulates case where train.py outputs "RLTraining/python/models/..."
        # and base_dir is "/home/user/project/RLTraining/python"
        base_dir = Path("/home/user/project/RLTraining/python")
        path = Path("RLTraining/python/models/20260107_120000/model.zip")
        result = resolve_relative_path(path, base_dir)
        self.assertEqual(result, Path("models/20260107_120000/model.zip"))


class TestExtractModelPathFromOutput(unittest.TestCase):
    """Test extract_model_path_from_output function"""

    def setUp(self):
        self.base_dir = Path("/home/user/project/RLTraining/python")

    def test_extract_from_output(self):
        """Extract timestamped model path from training output"""
        stdout = "Training...\nFinal model saved to: /home/user/project/RLTraining/python/models/20260107_120000/model.zip\nDone"
        result = extract_model_path_from_output(stdout, self.base_dir)
        self.assertEqual(result, "models/20260107_120000/model.zip")

    def test_extract_from_refinement_output(self):
        """Extract timestamped model path from refinement training output (with --resume)"""
        stdout = "Training...\n[OK] Fine-tuned model saved to NEW folder: /home/user/project/RLTraining/python/models/20260107_130000/model.zip\n[OK] Original model preserved"
        result = extract_model_path_from_output(stdout, self.base_dir)
        self.assertEqual(result, "models/20260107_130000/model.zip")

    def test_extract_with_relative_path(self):
        """Extract when output contains relative path"""
        stdout = "Final model saved to: models/20260107_120000/model.zip"
        result = extract_model_path_from_output(stdout, self.base_dir)
        self.assertEqual(result, "models/20260107_120000/model.zip")

    def test_no_match_uses_fallback(self):
        """When pattern doesn't match, use fallback"""
        stdout = "Training... Done"
        result = extract_model_path_from_output(stdout, self.base_dir)
        self.assertEqual(result, "models/latest.zip")

    def test_custom_fallback(self):
        """Can specify custom fallback"""
        stdout = "No model path here"
        result = extract_model_path_from_output(stdout, self.base_dir, fallback="custom/fallback.zip")
        self.assertEqual(result, "custom/fallback.zip")

    def test_windows_path_normalization(self):
        """Windows backslashes are converted to forward slashes"""
        stdout = "Final model saved to: models\\20260107_120000\\model.zip"
        result = extract_model_path_from_output(stdout, self.base_dir)
        # Should have forward slashes
        self.assertNotIn('\\', result)
        self.assertIn('/', result)

    def test_extract_with_overlapping_relative_path(self):
        """Extract path that contains base_dir components as prefix"""
        # Simulates case where train.py outputs "RLTraining/python/models/..."
        stdout = "Final model saved to: RLTraining/python/models/20260107_120000/model.zip"
        result = extract_model_path_from_output(stdout, self.base_dir)
        # Should strip the overlapping "RLTraining/python" prefix
        self.assertEqual(result, "models/20260107_120000/model.zip")


class TestGetModelDirectory(unittest.TestCase):
    """Test get_model_directory function"""

    def test_with_zip_extension(self):
        """Get directory from path with .zip extension"""
        result = get_model_directory("models/20260107_120000/model.zip")
        self.assertEqual(result, Path("models/20260107_120000"))

    def test_without_zip_extension(self):
        """Get directory from path without .zip extension"""
        result = get_model_directory("models/20260107_120000/model")
        self.assertEqual(result, Path("models/20260107_120000"))

    def test_nested_path(self):
        """Handle deeply nested paths"""
        result = get_model_directory("a/b/c/d/model.zip")
        self.assertEqual(result, Path("a/b/c/d"))


class TestStripZipExtension(unittest.TestCase):
    """Test strip_zip_extension function"""

    def test_with_zip(self):
        """Strip .zip extension when present"""
        result = strip_zip_extension("models/model.zip")
        self.assertEqual(result, "models/model")

    def test_without_zip(self):
        """Leave path unchanged when no .zip"""
        result = strip_zip_extension("models/model")
        self.assertEqual(result, "models/model")

    def test_zip_in_middle(self):
        """Don't strip .zip if it's not at the end"""
        result = strip_zip_extension("models/model.zip.backup")
        self.assertEqual(result, "models/model.zip.backup")


class TestNormalizePathSeparators(unittest.TestCase):
    """Test normalize_path_separators function"""

    def test_windows_separators(self):
        """Convert Windows backslashes to forward slashes"""
        result = normalize_path_separators("models\\20260107_120000\\model.zip")
        self.assertEqual(result, "models/20260107_120000/model.zip")

    def test_unix_separators(self):
        """Unix paths remain unchanged"""
        result = normalize_path_separators("models/20260107_120000/model.zip")
        self.assertEqual(result, "models/20260107_120000/model.zip")

    def test_mixed_separators(self):
        """Handle mixed separators"""
        result = normalize_path_separators("models\\20260107_120000/model.zip")
        self.assertEqual(result, "models/20260107_120000/model.zip")


class TestResolveModelPath(unittest.TestCase):
    """Test resolve_model_path function"""

    def test_with_zip_extension(self):
        """Resolve path with .zip extension"""
        model_file, model_dir = resolve_model_path("models/20260107_120000/model.zip")
        self.assertEqual(model_file, Path("models/20260107_120000/model.zip"))
        self.assertEqual(model_dir, Path("models/20260107_120000"))

    def test_without_zip_extension(self):
        """Resolve path without .zip extension (adds it)"""
        model_file, model_dir = resolve_model_path("models/20260107_120000/model")
        self.assertEqual(model_file, Path("models/20260107_120000/model.zip"))
        self.assertEqual(model_dir, Path("models/20260107_120000"))

    def test_with_base_dir(self):
        """Resolve with base directory"""
        base = Path("/home/user/project")
        model_file, model_dir = resolve_model_path("models/model.zip", base_dir=base)
        self.assertEqual(model_file, Path("/home/user/project/models/model.zip"))
        self.assertEqual(model_dir, Path("/home/user/project/models"))


class TestPathUtilsIntegration(unittest.TestCase):
    """Integration tests using real filesystem"""

    def test_real_filesystem_operations(self):
        """Test with actual temporary directories"""
        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = Path(tmpdir)
            models_dir = base_dir / "models" / "20260107_120000"
            models_dir.mkdir(parents=True, exist_ok=True)

            # Create a dummy model file
            model_file = models_dir / "model.zip"
            model_file.touch()

            # Test resolve_relative_path with real paths
            result = resolve_relative_path(model_file, base_dir)
            self.assertEqual(result, Path("models/20260107_120000/model.zip"))

            # Test get_model_directory
            model_dir = get_model_directory(str(result))
            self.assertEqual(model_dir, Path("models/20260107_120000"))


class TestPathConfig(unittest.TestCase):
    """Test PathConfig class (legacy tests for backward compatibility)"""

    def setUp(self):
        """Reset singleton before each test"""
        PathConfig.reset_instance()

    def tearDown(self):
        """Reset singleton after each test"""
        PathConfig.reset_instance()

    def test_default_initialization(self):
        """PathConfig with default parameters"""
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = PathConfig(project_root=tmpdir, _skip_config_load=True)

            self.assertEqual(paths.project_root, Path(tmpdir).resolve())
            self.assertEqual(paths.models_dir, Path(tmpdir) / "RLTraining" / "python" / "models")
            self.assertEqual(paths.logs_dir, Path(tmpdir) / "RLTraining" / "python" / "logs")
            self.assertEqual(paths.debug_images_dir, Path(tmpdir) / "RLTraining" / "python" / "debug_images")

    def test_custom_directories(self):
        """PathConfig with custom directory names (via config)"""
        # This test is no longer applicable with new design - directories come from config
        # Keeping as placeholder or converting to config-based test
        pass

    def test_env_paths(self):
        """PathConfig sets up C# environment paths correctly"""
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = PathConfig(project_root=tmpdir, _skip_config_load=True)

            # rl_environment_dir should be under project root
            expected_env_dir = Path(tmpdir) / "RLTraining" / "CarsProto.RLEnvironment"
            self.assertEqual(paths.rl_environment_dir, expected_env_dir)
            self.assertEqual(paths.reward_calculator_cs, expected_env_dir / "RewardCalculator.cs")
            self.assertTrue(str(paths.rl_environment_dll).endswith("CarsProto.RLEnvironment.dll"))

    def test_get_model_dir(self):
        """PathConfig.get_model_dir extracts directory from model path"""
        PathConfig.reset_instance()
        paths = PathConfig.get_instance()

        result = paths.get_model_dir("models/20260107_120000/model.zip")
        # Result should be absolute path
        self.assertTrue(result.is_absolute())
        self.assertTrue(str(result).endswith("20260107_120000"))

    def test_get_reward_params_path(self):
        """PathConfig.get_reward_params_path constructs correct path"""
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = PathConfig(project_root=tmpdir, _skip_config_load=True)

            result = paths.get_reward_params_path("models/20260107_120000/model.zip")
            # Result should be absolute
            self.assertTrue(result.is_absolute())
            self.assertEqual(result.name, "reward_params.json")

    def test_get_vec_normalize_path(self):
        """PathConfig.get_vec_normalize_path constructs correct path"""
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = PathConfig(project_root=tmpdir, _skip_config_load=True)

            result = paths.get_vec_normalize_path("models/20260107_120000/model.zip")
            # Result should be absolute
            self.assertTrue(result.is_absolute())
            self.assertEqual(result.name, "vec_normalize.pkl")

    def test_strip_zip(self):
        """PathConfig.strip_zip removes .zip extension"""
        paths = PathConfig.get_instance()

        self.assertEqual(paths.strip_zip("models/model.zip"), "models/model")
        self.assertEqual(paths.strip_zip("models/model"), "models/model")

    def test_ensure_directories(self):
        """PathConfig.ensure_directories creates all configured directories"""
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = PathConfig(project_root=tmpdir, _skip_config_load=True)

            # Directories shouldn't exist yet
            self.assertFalse(paths.models_dir.exists())
            self.assertFalse(paths.logs_dir.exists())

            # Create them
            paths.ensure_directories()

            # Now they should exist
            self.assertTrue(paths.models_dir.exists())
            self.assertTrue(paths.logs_dir.exists())
            self.assertTrue(paths.debug_images_dir.exists())
            self.assertTrue(paths.configs_dir.exists())

    def test_repr(self):
        """PathConfig has useful string representation"""
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = PathConfig(project_root=tmpdir, _skip_config_load=True)
            repr_str = repr(paths)

            self.assertIn("PathConfig", repr_str)
            self.assertIn("project_root", repr_str)
            self.assertIn("models_dir", repr_str)

    def test_from_config_fallback_when_no_file(self):
        """PathConfig.from_config falls back to defaults when config doesn't exist"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create PathConfig with explicit project root
            paths = PathConfig(project_root=tmpdir, _skip_config_load=True)

            # Should use defaults
            self.assertEqual(paths.models_dir, Path(tmpdir) / "RLTraining" / "python" / "models")
            self.assertEqual(paths.logs_dir, Path(tmpdir) / "RLTraining" / "python" / "logs")


class TestDetectProjectRoot(unittest.TestCase):
    """Test detect_project_root function"""

    def test_find_solution_file(self):
        """Detect project root by finding CarsProto.sln"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create project structure
            project_root = Path(tmpdir)
            (project_root / "CarsProto.sln").touch()
            subdir = project_root / "RLTraining" / "python"
            subdir.mkdir(parents=True)

            # Detect from subdirectory
            result = detect_project_root(start_dir=subdir)
            self.assertEqual(result, project_root)

    def test_find_git_directory(self):
        """Detect project root by finding .git directory"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create project structure
            project_root = Path(tmpdir)
            (project_root / ".git").mkdir()
            subdir = project_root / "RLTraining" / "python"
            subdir.mkdir(parents=True)

            # Detect from subdirectory
            result = detect_project_root(start_dir=subdir)
            self.assertEqual(result, project_root)

    def test_not_found_returns_none(self):
        """Returns None when no marker found"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Empty directory with no markers
            result = detect_project_root(start_dir=Path(tmpdir))
            self.assertIsNone(result)

    def test_custom_markers(self):
        """Can specify custom marker files"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create custom marker
            project_root = Path(tmpdir)
            (project_root / "custom_marker.txt").touch()
            subdir = project_root / "subdir"
            subdir.mkdir()

            # Detect with custom marker
            result = detect_project_root(start_dir=subdir, markers=("custom_marker.txt",))
            self.assertEqual(result, project_root)


class TestPathConfigSingleton(unittest.TestCase):
    """Test PathConfig singleton pattern"""

    def setUp(self):
        """Reset singleton before each test"""
        PathConfig.reset_instance()

    def tearDown(self):
        """Reset singleton after each test"""
        PathConfig.reset_instance()

    def test_get_instance_returns_same_object(self):
        """get_instance() returns the same singleton instance"""
        instance1 = PathConfig.get_instance()
        instance2 = PathConfig.get_instance()
        self.assertIs(instance1, instance2)

    def test_reset_instance(self):
        """reset_instance() clears the singleton"""
        instance1 = PathConfig.get_instance()
        PathConfig.reset_instance()
        instance2 = PathConfig.get_instance()
        self.assertIsNot(instance1, instance2)

    def test_get_instance_with_reset_flag(self):
        """get_instance(reset=True) creates new instance"""
        instance1 = PathConfig.get_instance()
        instance2 = PathConfig.get_instance(reset=True)
        self.assertIsNot(instance1, instance2)


class TestPathConfigNewProperties(unittest.TestCase):
    """Test new PathConfig properties"""

    def setUp(self):
        """Reset singleton and create test instance"""
        PathConfig.reset_instance()
        self.tmpdir = tempfile.mkdtemp()

        # Create mock project structure
        project_root = Path(self.tmpdir)
        (project_root / "CarsProto.sln").touch()

        self.paths = PathConfig(project_root=project_root, _skip_config_load=True)

    def tearDown(self):
        """Clean up"""
        PathConfig.reset_instance()
        import shutil
        shutil.rmtree(self.tmpdir)

    def test_project_root_property(self):
        """project_root property returns correct path"""
        self.assertEqual(self.paths.project_root, Path(self.tmpdir))

    def test_python_dir_property(self):
        """python_dir property returns correct path"""
        expected = Path(self.tmpdir) / "RLTraining" / "python"
        self.assertEqual(self.paths.python_dir, expected)

    def test_rl_environment_dir_property(self):
        """rl_environment_dir property returns correct path"""
        expected = Path(self.tmpdir) / "RLTraining" / "CarsProto.RLEnvironment"
        self.assertEqual(self.paths.rl_environment_dir, expected)

    def test_models_dir_property(self):
        """models_dir property returns correct absolute path"""
        expected = Path(self.tmpdir) / "RLTraining" / "python" / "models"
        self.assertEqual(self.paths.models_dir, expected)

    def test_dll_dir_property(self):
        """dll_dir property returns correct path"""
        expected = Path(self.tmpdir) / "RLTraining" / "CarsProto.RLEnvironment" / "bin" / "Debug" / "net8.0"
        self.assertEqual(self.paths.dll_dir, expected)

    def test_rl_environment_dll_property(self):
        """rl_environment_dll property returns correct DLL path"""
        expected = Path(self.tmpdir) / "RLTraining" / "CarsProto.RLEnvironment" / "bin" / "Debug" / "net8.0" / "CarsProto.RLEnvironment.dll"
        self.assertEqual(self.paths.rl_environment_dll, expected)

    def test_reward_calculator_cs_property(self):
        """reward_calculator_cs property returns correct path"""
        expected = Path(self.tmpdir) / "RLTraining" / "CarsProto.RLEnvironment" / "RewardCalculator.cs"
        self.assertEqual(self.paths.reward_calculator_cs, expected)

    def test_experiments_json_property(self):
        """experiments_json property returns correct path"""
        expected = Path(self.tmpdir) / "RLTraining" / "python" / "experiments.json"
        self.assertEqual(self.paths.experiments_json, expected)

    def test_reward_config_json_property(self):
        """reward_config_json property returns correct path"""
        expected = Path(self.tmpdir) / "RLTraining" / "python" / "reward_config.json"
        self.assertEqual(self.paths.reward_config_json, expected)


class TestPathConfigNewMethods(unittest.TestCase):
    """Test new PathConfig methods"""

    def setUp(self):
        """Reset singleton and create test instance"""
        PathConfig.reset_instance()
        self.tmpdir = tempfile.mkdtemp()

        # Create mock project structure
        project_root = Path(self.tmpdir)
        (project_root / "CarsProto.sln").touch()

        self.paths = PathConfig(project_root=project_root, _skip_config_load=True)

    def tearDown(self):
        """Clean up"""
        PathConfig.reset_instance()
        import shutil
        shutil.rmtree(self.tmpdir)

    def test_get_model_path_relative(self):
        """get_model_path resolves relative paths to absolute"""
        result = self.paths.get_model_path("models/test/model.zip")
        expected = Path(self.tmpdir) / "RLTraining" / "python" / "models" / "test" / "model.zip"
        self.assertEqual(result, expected)

    def test_get_model_path_absolute(self):
        """get_model_path preserves absolute paths"""
        # Use a valid absolute path for the current OS
        if os.name == 'nt':  # Windows
            abs_path = Path("C:/absolute/path/model.zip")
        else:  # Unix-like
            abs_path = Path("/absolute/path/model.zip")
        result = self.paths.get_model_path(str(abs_path))
        self.assertEqual(result, abs_path)

    def test_create_session_dir(self):
        """create_session_dir creates timestamped directory"""
        session_dir = self.paths.create_session_dir("test")

        # Should exist
        self.assertTrue(session_dir.exists())

        # Should be in models_dir
        self.assertTrue(str(session_dir).startswith(str(self.paths.models_dir)))

        # Should contain timestamp
        self.assertIn("test_", session_dir.name)

    def test_verify_dll_exists_when_missing(self):
        """verify_dll_exists returns False when DLL doesn't exist"""
        result = self.paths.verify_dll_exists()
        self.assertFalse(result)

    def test_verify_dll_exists_when_present(self):
        """verify_dll_exists returns True when DLL exists"""
        # Create the DLL file
        dll_path = self.paths.rl_environment_dll
        dll_path.parent.mkdir(parents=True, exist_ok=True)
        dll_path.touch()

        result = self.paths.verify_dll_exists()
        self.assertTrue(result)

    def test_log_paths(self):
        """log_paths logs all configured paths without error"""
        # Should not raise any exceptions
        try:
            self.paths.log_paths()
        except Exception as e:
            self.fail(f"log_paths() raised exception: {e}")

    def test_get_reward_params_path_absolute(self):
        """get_reward_params_path returns absolute path"""
        result = self.paths.get_reward_params_path("models/test/model.zip")

        # Should be absolute
        self.assertTrue(result.is_absolute())

        # Should end with reward_params.json
        self.assertEqual(result.name, "reward_params.json")

    def test_get_vec_normalize_path_absolute(self):
        """get_vec_normalize_path returns absolute path"""
        result = self.paths.get_vec_normalize_path("models/test/model.zip")

        # Should be absolute
        self.assertTrue(result.is_absolute())

        # Should end with vec_normalize.pkl
        self.assertEqual(result.name, "vec_normalize.pkl")


class TestPathConfigConfigLoading(unittest.TestCase):
    """Test PathConfig configuration loading"""

    def setUp(self):
        """Reset singleton"""
        PathConfig.reset_instance()

    def tearDown(self):
        """Reset singleton"""
        PathConfig.reset_instance()

    def test_load_from_yaml_config(self):
        """PathConfig loads values from YAML config"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create project structure
            project_root = Path(tmpdir)
            (project_root / "CarsProto.sln").touch()

            python_dir = project_root / "RLTraining" / "python"
            python_dir.mkdir(parents=True)

            configs_dir = python_dir / "configs"
            configs_dir.mkdir(parents=True)

            # Create config file
            config_path = configs_dir / "training_config.yaml"
            config_content = """
paths:
  project_root: null
  python_scripts_dir: "RLTraining/python"
  rl_environment_dir: "RLTraining/CarsProto.RLEnvironment"
  models_dir: "models"
  logs_dir: "logs"
  debug_images_dir: "debug_images"
  configs_dir: "configs"
  experiments_file: "experiments.json"
  reward_config_file: "reward_config.json"
  build_config: "Debug"
  target_framework: "net8.0"
"""
            with open(config_path, 'w') as f:
                f.write(config_content)

            # Create PathConfig
            paths = PathConfig(project_root=project_root)

            # Verify loaded values
            self.assertEqual(paths.project_root, project_root)
            self.assertEqual(paths.models_dir, python_dir / "models")
            self.assertEqual(paths.logs_dir, python_dir / "logs")

    def test_fallback_to_defaults_when_config_missing(self):
        """PathConfig uses defaults when config file missing"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create project structure without config
            project_root = Path(tmpdir)
            (project_root / "CarsProto.sln").touch()

            # Create PathConfig (config doesn't exist)
            paths = PathConfig(project_root=project_root)

            # Should use defaults
            self.assertIsNotNone(paths.models_dir)
            self.assertIsNotNone(paths.logs_dir)


if __name__ == "__main__":
    unittest.main()
