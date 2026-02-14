"""
Custom callback for TensorBoard visualization during training.
Records and logs episode trajectories periodically.
"""
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import TensorBoardOutputFormat
from .tensorboard_logger import RLTensorBoardLogger
from debug_episode import convert_csharp_recording_to_dict


class TensorBoardVisualizationCallback(BaseCallback):
    """
    Callback that records and visualizes episodes during training.
    Logs trajectory images and detailed metrics to TensorBoard.
    """

    def __init__(self, env, log_dir="runs/vehicle_training", log_freq=50, verbose=0):
        """
        Initialize callback.

        Args:
            env: Training environment (must have env.env.EnableRecording)
            log_dir: Directory for TensorBoard logs
            log_freq: Record and log every N episodes
            verbose: Verbosity level (0=silent, 1=info)
        """
        super().__init__(verbose)
        self.env = env
        self.tb_logger = None
        self.log_freq = log_freq
        self.episode_count = 0
        self.last_logged_episode = 0
        self.tb_formatter = None  # <- SummaryWriter-Hülle

    def _on_training_start(self) -> None:
        # aktuelles Logverzeichnis aus SB3-Logger lesen
        output_formats = self.logger.output_formats
        self.tb_formatter = next(
            f for f in output_formats if isinstance(f, TensorBoardOutputFormat)
        )
        self.tb_logger = RLTensorBoardLogger(self.tb_formatter.writer)

    def _on_step(self) -> bool:
        """
        Called at each training step.
        We check if an episode just finished to log it.
        """
        # Check if any episodes finished
        dones = self.locals.get('dones', [])

        if any(dones):
            self.episode_count += sum(dones)

            # Log every N episodes
            if self.episode_count - self.last_logged_episode >= self.log_freq:
                self._record_and_log_episode()
                self.last_logged_episode = self.episode_count

        return True  # Continue training

    def _get_csharp_env(self):
        """
        Hole die C#-Env aus dem ersten VecEnv-Slot, egal wie viele Wrapper davor sind.
        Erwartet Struktur: DummyVecEnv -> Monitor -> ProtoCarsVehicleEnv -> csharp_env
        """
		
        base = self.env
		
        # 1) VecNormalize: envs[0] holen
        if hasattr(base, "envs"):          # VecNormalize/DummyVecEnv/SubprocVecEnv
            env0 = base.envs[0]
        else:
            env0 = base
    
        # 2) Dein Python-Wrapper (ProtoCarsVehicleEnv)
        # 3) C#-Env hängt in env0.env
        if hasattr(env0, "env") and hasattr(env0.env, "EnableRecording") and hasattr(env0.env, "GetRecording"):
            return env0.env
    
        return None

    def _record_and_log_episode(self):
        """Record one episode and log it to TensorBoard."""
        if self.verbose >= 1:
            print(f"\n[TensorBoard] Recording episode at step {self.num_timesteps}...")

        # Get the base environment (unwrap vectorized env)
        # For VecEnv, we need to access the first environment
        try:
            csharp_env = self._get_csharp_env()
            if csharp_env is None:
                if self.verbose >= 1:
                    print("[TensorBoard] C# env with GetRecording not found")
                return
					
            csharp_env.EnableRecording(True)

            # Run one episode
            obs, info = self.env.envs[0].reset()
            done = False
            actions_collected = []
            distances_collected = []

            while not done:
                action, _ = self.model.predict(obs, deterministic=False)
                obs, reward, terminated, truncated, info = self.env.envs[0].step(action)
                done = terminated or truncated

                actions_collected.append(action)
                if isinstance(info, dict) and 'target_distance' in info:
                    distances_collected.append(info['target_distance'])

            # Get recording
            csharp_recording = csharp_env.GetRecording()
            recording = convert_csharp_recording_to_dict(csharp_recording)

            # Log to TensorBoard
            self.tb_logger.log_episode(recording, self.num_timesteps)
            self.tb_logger.log_trajectory_image(recording, self.num_timesteps)

            if actions_collected:
                self.tb_logger.log_action_distribution(actions_collected, self.num_timesteps)

            if distances_collected:
                self.tb_logger.log_distance_to_target(distances_collected, self.num_timesteps)

            if self.verbose >= 1:
                print(f"[TensorBoard] Episode logged: Reward={recording['TotalReward']:.1f}, "
                      f"Success={recording['Success']}")

        except Exception as e:
            if self.verbose >= 1:
                print(f"[TensorBoard] Warning: Could not record episode: {e}")

    def _on_training_end(self) -> None:
        """Called at the end of training."""
        self.tb_logger.close()
        if self.verbose >= 1:
            print("\n[TensorBoard] Logger closed")
