"""
ML Pipeline Orchestrator

Automates the full training → evaluation → deployment cycle for ProtoCar RL models.

Usage:
    # Train new model and auto-deploy if better
    python run_pipeline.py --config configs/training_config.yaml --auto-deploy

    # Evaluate and deploy existing model
    python run_pipeline.py --no-train --model models/v20250101_120000/ppo_vehicle_final.zip --force-deploy

    # Train without deployment
    python run_pipeline.py --config configs/training_config.yaml
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

# Import path configuration
from path_utils import PathConfig


class MLPipeline:
    """
    Orchestrates ML training, evaluation, and deployment pipeline.
    """

    def __init__(self, config_path: str, models_dir: str = "models", verbose: int = 1):
        """
        Initialize pipeline.

        Args:
            config_path: Path to training configuration YAML
            models_dir: Directory for model storage (default: "models")
            verbose: Verbosity level (0=quiet, 1=normal, 2=detailed)
        """
        self.config_path = config_path
        self.models_dir = Path(models_dir)
        self.verbose = verbose

        # Ensure models directory exists
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # Registry file
        self.registry_path = self.models_dir / "registry.json"

        # Production directory
        self.production_dir = self.models_dir / "production"

    def get_version_name(self) -> str:
        """Generate version name based on current UTC timestamp."""
        return datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")

    def train_model(self, version: str, timesteps: int = None) -> Path:
        """
        Train a new model.

        Args:
            version: Version name for this training run
            timesteps: Total training timesteps (None = use config)

        Returns:
            Path to trained model directory
        """
        self._log("="*60)
        self._log(f"TRAINING NEW MODEL: {version}")
        self._log("="*60)

        # Create version directory
        version_dir = self.models_dir / version
        version_dir.mkdir(parents=True, exist_ok=True)

        # Run training
        train_cmd = [
            sys.executable, "train.py",
            "--config", self.config_path,
            "--model-dir", str(version_dir),
            "--log-dir", str(version_dir / "logs"),
        ]

        if timesteps is not None:
            train_cmd.extend(["--timesteps", str(timesteps)])

        self._log(f"Running: {' '.join(train_cmd)}")

        result = subprocess.run(train_cmd, cwd=PathConfig.get_instance().python_dir)

        if result.returncode != 0:
            raise RuntimeError(f"Training failed with exit code {result.returncode}")

        # Verify model was created
        model_path = version_dir / "ppo_vehicle_final.zip"
        if not model_path.exists():
            raise RuntimeError(f"Model not found at {model_path}")

        self._log(f"✓ Training complete: {model_path}")

        return version_dir

    def export_onnx(self, version_dir: Path, obs_size: int = 9) -> Path:
        """
        Export model to ONNX format.

        Args:
            version_dir: Directory containing trained model
            obs_size: Observation space size (default: 9 for Phase 1)

        Returns:
            Path to exported ONNX model
        """
        self._log("="*60)
        self._log("EXPORTING TO ONNX")
        self._log("="*60)

        model_path = version_dir / "ppo_vehicle_final.zip"
        onnx_path = version_dir / "vehicle_model.onnx"

        export_cmd = [
            sys.executable, "export_onnx.py",
            str(model_path),
            "--output", str(onnx_path),
            "--obs-size", str(obs_size),
        ]

        self._log(f"Running: {' '.join(export_cmd)}")

        result = subprocess.run(export_cmd, cwd=PathConfig.get_instance().python_dir)

        if result.returncode != 0:
            raise RuntimeError(f"ONNX export failed with exit code {result.returncode}")

        if not onnx_path.exists():
            raise RuntimeError(f"ONNX model not found at {onnx_path}")

        self._log(f"✓ ONNX export complete: {onnx_path}")

        return onnx_path

    def evaluate_model(self, version_dir: Path, n_episodes: int = 100) -> Dict:
        """
        Evaluate model on benchmark suite.

        Args:
            version_dir: Directory containing trained model
            n_episodes: Number of evaluation episodes

        Returns:
            Evaluation results dictionary
        """
        self._log("="*60)
        self._log("EVALUATING MODEL")
        self._log("="*60)

        model_path = version_dir / "ppo_vehicle_final.zip"
        eval_output = version_dir / "evaluation.json"

        eval_cmd = [
            sys.executable, "evaluate_model.py",
            "--model", str(model_path),
            "--episodes", str(n_episodes),
            "--output", str(eval_output),
            "--verbose", str(self.verbose),
        ]

        self._log(f"Running: {' '.join(eval_cmd)}")

        result = subprocess.run(eval_cmd, cwd=PathConfig.get_instance().python_dir)

        if result.returncode != 0:
            raise RuntimeError(f"Evaluation failed with exit code {result.returncode}")

        # Load results
        with open(eval_output, 'r') as f:
            results = json.load(f)

        self._log(f"✓ Evaluation complete: {eval_output}")

        return results

    def compare_with_baseline(self, new_results: Dict) -> Tuple[bool, Optional[Dict]]:
        """
        Compare new model with current production baseline.

        Args:
            new_results: Evaluation results for new model

        Returns:
            Tuple of (is_better, baseline_results)
        """
        # Load registry
        registry = self._load_registry()

        # Check if production model exists
        if "production" not in registry or registry["production"] is None:
            self._log("No production model found. New model will become baseline.")
            return True, None

        production_info = registry["production"]
        baseline_eval_path = Path(production_info["evaluation_path"])

        if not baseline_eval_path.exists():
            self._log(f"Warning: Baseline evaluation not found at {baseline_eval_path}")
            self._log("Deploying new model as baseline.")
            return True, None

        # Load baseline results
        with open(baseline_eval_path, 'r') as f:
            baseline_results = json.load(f)

        # Compare
        new_metrics = new_results["metrics"]
        baseline_metrics = baseline_results["metrics"]

        new_success = new_metrics["success_rate"]
        baseline_success = baseline_metrics["success_rate"]

        new_reward = new_metrics["reward"]["mean"]
        baseline_reward = baseline_metrics["reward"]["mean"]

        is_better = (new_success >= baseline_success) and (new_reward >= baseline_reward)

        # Print comparison
        self._log("\n" + "="*60)
        self._log("MODEL COMPARISON")
        self._log("="*60)
        self._log(f"Success Rate:   {baseline_success*100:6.1f}% → {new_success*100:6.1f}%  "
                 f"({'✓ Better' if new_success >= baseline_success else '✗ Worse'})")
        self._log(f"Avg Reward:     {baseline_reward:8.2f} → {new_reward:8.2f}  "
                 f"({'✓ Better' if new_reward >= baseline_reward else '✗ Worse'})")
        self._log("="*60)
        self._log(f"Decision: {'✓ DEPLOY' if is_better else '✗ DO NOT DEPLOY'}")
        self._log("")

        return is_better, baseline_results

    def deploy_model(self, version: str, version_dir: Path, evaluation_results: Dict, force: bool = False):
        """
        Deploy model to production.

        Args:
            version: Version name
            version_dir: Directory containing model files
            evaluation_results: Evaluation results
            force: Force deployment even if not better
        """
        self._log("="*60)
        self._log(f"DEPLOYING MODEL: {version}")
        self._log("="*60)

        # Update registry
        self._update_registry(version, version_dir, evaluation_results, deployed=True)

        # Update production symlink/copy
        self.production_dir.mkdir(parents=True, exist_ok=True)

        # Copy model files to production
        model_files = [
            "ppo_vehicle_final.zip",
            "vehicle_model.onnx",
            "vec_normalize.pkl",
            "evaluation.json",
        ]

        for filename in model_files:
            src = version_dir / filename
            if src.exists():
                dst = self.production_dir / filename
                shutil.copy2(src, dst)
                self._log(f"  Copied: {filename}")

        # Copy ONNX to game assets
        paths = PathConfig.get_instance()
        game_models_dir = paths.project_root / "Modules" / "Vehicles" / "Models"
        game_models_dir.mkdir(parents=True, exist_ok=True)

        onnx_src = version_dir / "vehicle_model.onnx"
        onnx_dst = game_models_dir / "vehicle_model.onnx"

        shutil.copy2(onnx_src, onnx_dst)
        self._log(f"  Deployed ONNX to: {onnx_dst}")

        self._log(f"✓ Deployment complete: {version}")

        # Auto-commit deployed model with metrics
        self._commit_deployment(version, evaluation_results)

    def _load_registry(self) -> Dict:
        """Load model registry from JSON file."""
        if not self.registry_path.exists():
            return {"production": None, "history": []}

        with open(self.registry_path, 'r') as f:
            return json.load(f)

    def _save_registry(self, registry: Dict):
        """Save model registry to JSON file."""
        with open(self.registry_path, 'w') as f:
            json.dump(registry, f, indent=2)

    def _update_registry(self, version: str, version_dir: Path, evaluation_results: Dict, deployed: bool):
        """Update model registry with new model information."""
        registry = self._load_registry()

        # Get git commit hash if available
        git_commit = self._get_git_commit()

        # Create model entry
        model_entry = {
            "version": version,
            "model_path": str(version_dir / "ppo_vehicle_final.zip"),
            "onnx_path": str(version_dir / "vehicle_model.onnx"),
            "evaluation_path": str(version_dir / "evaluation.json"),
            "metrics": evaluation_results["metrics"],
            "training_config": self.config_path,
            "git_commit": git_commit,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "deployed": deployed,
        }

        # Update production if deployed
        if deployed:
            registry["production"] = model_entry

        # Add to history
        registry["history"].append(model_entry)

        # Save registry
        self._save_registry(registry)
        self._log(f"✓ Registry updated: {self.registry_path}")

    def _get_git_commit(self) -> Optional[str]:
        """Get current git commit hash."""
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=PathConfig.get_instance().python_dir,
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except Exception:
            pass
        return None

    def _commit_deployment(self, version: str, evaluation_results: Dict):
        """
        Commit deployed model to git with detailed metrics in commit message.

        Args:
            version: Model version name
            evaluation_results: Evaluation results with metrics
        """
        try:
            # Navigate to repository root
            paths = PathConfig.get_instance()
            repo_root = paths.project_root

            # Extract metrics
            metrics = evaluation_results["metrics"]
            success_rate = metrics["success_rate"] * 100
            avg_reward = metrics["reward"]["mean"]
            avg_steps = metrics["episode_length"]["mean"]
            avg_distance = metrics["final_distance"]["mean"]

            # Build commit message with detailed metrics
            commit_message = f"""Deploy RL model {version}

Performance Metrics:
- Success Rate: {success_rate:.1f}% ({metrics['success_count']}/{evaluation_results['n_episodes']} episodes)
- Avg Reward: {avg_reward:.2f} (±{metrics['reward']['std']:.2f})
- Avg Steps: {avg_steps:.1f} (±{metrics['episode_length']['std']:.1f})
- Avg Final Distance: {avg_distance:.2f}m (±{metrics['final_distance']['std']:.2f}m)

Percentiles:
- Reward: p10={metrics['reward']['p10']:.2f}, p50={metrics['reward']['p50']:.2f}, p90={metrics['reward']['p90']:.2f}
- Steps: p10={metrics['episode_length']['p10']:.0f}, p50={metrics['episode_length']['p50']:.0f}, p90={metrics['episode_length']['p90']:.0f}

Automated deployment from ML pipeline
Evaluation episodes: {evaluation_results['n_episodes']}
Evaluation time: {evaluation_results['evaluation_time_seconds']:.1f}s
"""

            self._log("\n" + "="*60)
            self._log("COMMITTING DEPLOYMENT TO GIT")
            self._log("="*60)

            # Stage files
            files_to_commit = [
                "Modules/Vehicles/Models/vehicle_model.onnx",
                "RLTraining/python/models/registry.json",
                "RLTraining/python/models/production/",
            ]

            for file_path in files_to_commit:
                full_path = repo_root / file_path
                if full_path.exists():
                    result = subprocess.run(
                        ["git", "add", str(file_path)],
                        cwd=repo_root,
                        capture_output=True,
                        text=True
                    )
                    if result.returncode == 0:
                        self._log(f"  Staged: {file_path}")

            # Check if there are changes to commit
            result = subprocess.run(
                ["git", "diff", "--staged", "--quiet"],
                cwd=repo_root,
                capture_output=True
            )

            if result.returncode != 0:  # Non-zero means there are changes
                # Commit with detailed message
                result = subprocess.run(
                    ["git", "commit", "-m", commit_message, "--no-verify"],
                    cwd=repo_root,
                    capture_output=True,
                    text=True
                )

                if result.returncode == 0:
                    # Get the commit hash
                    commit_hash_result = subprocess.run(
                        ["git", "rev-parse", "HEAD"],
                        cwd=repo_root,
                        capture_output=True,
                        text=True
                    )
                    commit_hash = commit_hash_result.stdout.strip()[:8] if commit_hash_result.returncode == 0 else "unknown"

                    self._log(f"✅ Committed: {commit_hash}")
                    self._log(f"\nCommit message:")
                    self._log(commit_message)
                    self._log("="*60 + "\n")
                else:
                    self._log(f"⚠️  Git commit failed: {result.stderr}")
            else:
                self._log("ℹ️  No changes to commit (files already up to date)")
                self._log("="*60 + "\n")

        except Exception as e:
            self._log(f"⚠️  Failed to commit deployment: {e}")
            self._log("Model was still deployed successfully, just not auto-committed")

    def _create_rejection_report(self, version: str, version_dir: Path, new_results: Dict, baseline_results: Optional[Dict]):
        """
        Create a detailed comparison report for models that were not deployed.

        Args:
            version: Model version name
            version_dir: Directory containing model files
            new_results: Evaluation results for new model
            baseline_results: Evaluation results for baseline model (or None if no baseline)
        """
        try:
            report_path = version_dir / "rejection_report.md"

            # Extract metrics
            new_metrics = new_results["metrics"]
            new_success = new_metrics["success_rate"] * 100
            new_reward = new_metrics["reward"]["mean"]
            new_steps = new_metrics["episode_length"]["mean"]
            new_distance = new_metrics["final_distance"]["mean"]

            # Build report
            report_lines = []
            report_lines.append(f"# Model Rejection Report: {version}")
            report_lines.append(f"\n**Status:** ❌ NOT DEPLOYED")
            report_lines.append(f"\n**Timestamp:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

            if baseline_results:
                baseline_metrics = baseline_results["metrics"]
                baseline_success = baseline_metrics["success_rate"] * 100
                baseline_reward = baseline_metrics["reward"]["mean"]
                baseline_steps = baseline_metrics["episode_length"]["mean"]
                baseline_distance = baseline_metrics["final_distance"]["mean"]

                report_lines.append(f"\n## Reason")
                report_lines.append(f"\nModel did not outperform baseline on all key metrics.")

                report_lines.append(f"\n## Comparison")
                report_lines.append(f"\n| Metric | Baseline | New Model | Verdict |")
                report_lines.append(f"|--------|----------|-----------|---------|")

                # Success rate
                success_verdict = "✅ Better" if new_success >= baseline_success else "❌ Worse"
                report_lines.append(f"| Success Rate | {baseline_success:.1f}% | {new_success:.1f}% | {success_verdict} |")

                # Avg reward
                reward_verdict = "✅ Better" if new_reward >= baseline_reward else "❌ Worse"
                report_lines.append(f"| Avg Reward | {baseline_reward:.2f} | {new_reward:.2f} | {reward_verdict} |")

                # Avg steps (lower is better for efficiency)
                steps_verdict = "✅ Better" if new_steps <= baseline_steps else "⚠️ Worse"
                report_lines.append(f"| Avg Steps | {baseline_steps:.1f} | {new_steps:.1f} | {steps_verdict} |")

                # Final distance (lower is better)
                distance_verdict = "✅ Better" if new_distance <= baseline_distance else "⚠️ Worse"
                report_lines.append(f"| Avg Final Distance | {baseline_distance:.2f}m | {new_distance:.2f}m | {distance_verdict} |")

                # Detailed diff
                report_lines.append(f"\n## Detailed Differences")
                report_lines.append(f"\n### Success Rate")
                report_lines.append(f"- Baseline: {baseline_success:.1f}% ({baseline_metrics['success_count']}/{baseline_results['n_episodes']} episodes)")
                report_lines.append(f"- New Model: {new_success:.1f}% ({new_metrics['success_count']}/{new_results['n_episodes']} episodes)")
                report_lines.append(f"- **Difference: {new_success - baseline_success:+.1f} percentage points**")

                report_lines.append(f"\n### Average Reward")
                report_lines.append(f"- Baseline: {baseline_reward:.2f} (±{baseline_metrics['reward']['std']:.2f})")
                report_lines.append(f"- New Model: {new_reward:.2f} (±{new_metrics['reward']['std']:.2f})")
                report_lines.append(f"- **Difference: {new_reward - baseline_reward:+.2f}**")

                report_lines.append(f"\n### Percentile Comparison")
                report_lines.append(f"\n**Reward Distribution:**")
                report_lines.append(f"- p10: {baseline_metrics['reward']['p10']:.2f} → {new_metrics['reward']['p10']:.2f} ({new_metrics['reward']['p10'] - baseline_metrics['reward']['p10']:+.2f})")
                report_lines.append(f"- p50: {baseline_metrics['reward']['p50']:.2f} → {new_metrics['reward']['p50']:.2f} ({new_metrics['reward']['p50'] - baseline_metrics['reward']['p50']:+.2f})")
                report_lines.append(f"- p90: {baseline_metrics['reward']['p90']:.2f} → {new_metrics['reward']['p90']:.2f} ({new_metrics['reward']['p90'] - baseline_metrics['reward']['p90']:+.2f})")

            else:
                report_lines.append(f"\n## Reason")
                report_lines.append(f"\nNo baseline model exists. Auto-deploy was not enabled.")

            # New model metrics
            report_lines.append(f"\n## New Model Performance")
            report_lines.append(f"\n- **Success Rate:** {new_success:.1f}% ({new_metrics['success_count']}/{new_results['n_episodes']} episodes)")
            report_lines.append(f"- **Avg Reward:** {new_reward:.2f} (±{new_metrics['reward']['std']:.2f})")
            report_lines.append(f"- **Avg Steps:** {new_steps:.1f} (±{new_metrics['episode_length']['std']:.1f})")
            report_lines.append(f"- **Avg Final Distance:** {new_distance:.2f}m (±{new_metrics['final_distance']['std']:.2f}m)")

            report_lines.append(f"\n### Reward Percentiles")
            report_lines.append(f"- p10: {new_metrics['reward']['p10']:.2f}")
            report_lines.append(f"- p50: {new_metrics['reward']['p50']:.2f}")
            report_lines.append(f"- p90: {new_metrics['reward']['p90']:.2f}")

            # Recommendations
            report_lines.append(f"\n## Recommendations")
            if baseline_results:
                if new_success < baseline_success:
                    report_lines.append(f"\n- ⚠️ **Success rate decreased** - Consider reviewing reward function or training scenarios")
                if new_reward < baseline_reward:
                    report_lines.append(f"\n- ⚠️ **Average reward decreased** - Check for reward shaping issues or observation quality")
                if new_steps > baseline_steps * 1.1:
                    report_lines.append(f"\n- ⚠️ **Episode length increased significantly** - Model may be less efficient")

            report_lines.append(f"\n## Next Steps")
            report_lines.append(f"\n1. Review changes that led to this model (git log)")
            report_lines.append(f"2. Analyze training logs for issues")
            report_lines.append(f"3. Consider adjusting hyperparameters or reverting changes")
            report_lines.append(f"4. Run additional evaluation episodes for statistical confidence")

            # Write report
            with open(report_path, 'w') as f:
                f.write('\n'.join(report_lines))

            self._log(f"\n📄 Rejection report saved: {report_path}")

        except Exception as e:
            self._log(f"⚠️  Failed to create rejection report: {e}")

    def _log(self, message: str):
        """Log message if verbose."""
        if self.verbose > 0:
            print(message)


def main():
    parser = argparse.ArgumentParser(description="ML Pipeline Orchestrator")
    parser.add_argument("--config", type=str, default="configs/training_config.yaml",
                        help="Training configuration file (default: configs/training_config.yaml)")
    parser.add_argument("--models-dir", type=str, default="models",
                        help="Models directory (default: models)")
    parser.add_argument("--timesteps", type=int, default=None,
                        help="Total training timesteps (default: use config)")
    parser.add_argument("--eval-episodes", type=int, default=100,
                        help="Evaluation episodes (default: 100)")
    parser.add_argument("--no-train", action="store_true",
                        help="Skip training, use existing model")
    parser.add_argument("--model", type=str, default=None,
                        help="Existing model path (for --no-train mode)")
    parser.add_argument("--auto-deploy", action="store_true",
                        help="Automatically deploy if better than baseline")
    parser.add_argument("--force-deploy", action="store_true",
                        help="Deploy regardless of performance")
    parser.add_argument("--verbose", type=int, default=1,
                        help="Verbosity level: 0=quiet, 1=normal, 2=detailed (default: 1)")

    args = parser.parse_args()

    # Initialize pipeline
    pipeline = MLPipeline(args.config, models_dir=args.models_dir, verbose=args.verbose)

    try:
        if args.no_train:
            # Use existing model
            if not args.model:
                print("Error: --model required with --no-train")
                return 1

            model_path = Path(args.model)
            if not model_path.exists():
                print(f"Error: Model not found at {model_path}")
                return 1

            version_dir = model_path.parent
            version = version_dir.name

            # Check if evaluation exists, otherwise run it
            eval_path = version_dir / "evaluation.json"
            if not eval_path.exists():
                pipeline._log("Evaluation not found, running evaluation...")
                evaluation_results = pipeline.evaluate_model(version_dir, n_episodes=args.eval_episodes)
            else:
                pipeline._log(f"Loading existing evaluation: {eval_path}")
                with open(eval_path, 'r') as f:
                    evaluation_results = json.load(f)

        else:
            # Full training pipeline
            version = pipeline.get_version_name()
            pipeline._log(f"Starting pipeline for version: {version}")

            # Step 1: Train model
            version_dir = pipeline.train_model(version, timesteps=args.timesteps)

            # Step 2: Export to ONNX
            pipeline.export_onnx(version_dir)

            # Step 3: Evaluate model
            evaluation_results = pipeline.evaluate_model(version_dir, n_episodes=args.eval_episodes)

        # Step 4: Compare with baseline
        is_better, baseline_results = pipeline.compare_with_baseline(evaluation_results)

        # Step 5: Deploy if conditions met
        should_deploy = args.force_deploy or (args.auto_deploy and is_better)

        if should_deploy:
            pipeline.deploy_model(version, version_dir, evaluation_results, force=args.force_deploy)
        else:
            # Update registry without deploying
            pipeline._update_registry(version, version_dir, evaluation_results, deployed=False)

            # Create comparison report for rejected model
            pipeline._create_rejection_report(version, version_dir, evaluation_results, baseline_results)

            pipeline._log("\n" + "="*60)
            pipeline._log("MODEL NOT DEPLOYED")
            if not args.auto_deploy and not args.force_deploy:
                pipeline._log("Reason: Auto-deploy not enabled (use --auto-deploy or --force-deploy)")
            else:
                pipeline._log("Reason: New model did not outperform baseline")
            pipeline._log("="*60)

        pipeline._log("\n✓ Pipeline complete")
        return 0

    except Exception as e:
        print(f"\n✗ Pipeline failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
