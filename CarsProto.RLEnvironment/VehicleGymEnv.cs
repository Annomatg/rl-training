using System;
using System.Collections.Generic;
using CarsProto.Enemies.Components;
using CarsProto.Infrastructure.IO;
using CarsProto.Infrastructure.Lifecycle;
using CarsProto.Infrastructure.Logging;
using CarsProto.Infrastructure.Math;
using CarsProto.RLEnvironment.Sensors;
using CarsProto.Vehicle.Config;

namespace CarsProto.RLEnvironment;

/// <summary>
/// Gym-like environment for RL training.
/// Supports both simple kinematic vehicle and full VehicleService physics.
/// Uses fixed delta time for deterministic, reproducible training.
/// </summary>
public class VehicleGymEnv
{
    /// <summary>
    /// Fixed delta time for deterministic physics simulation (60 FPS).
    /// Ensures reproducible RL training regardless of system performance.
    /// </summary>
    private const float PHYSICS_DELTA = PhysicsTickConstants.FIXED_DELTA_TIME;

    private const int MAX_ENEMIES = 100;
    private readonly int _physicsStepsPerRLStep;
    private readonly ActionInterpreter _actionInterpreter;

    // Enemy tracking (simple array for Phase 1 - static obstacles only)
    private readonly EnemyComponent[] _enemies;

    private readonly ILogger _logger;
    private readonly ObservationBuilder _observations;
    private readonly RewardCalculator _rewards;
    private readonly TrainingScenario _scenario;
    private readonly IVehicleSimulator _vehicleSimulator;
    private readonly int _envId; // Environment ID for debugging (0, 1, 2, etc.)
    private int _activeEnemyCount = 0;
    private int _collisionCount = 0;

    private TargetPoint _currentTarget;
    private Vector3 _previousPosition;

    // Episode recording for visualization/debugging
    private List<EpisodeFrame> _recordedFrames = new();
    private bool _recordingEnabled = false;
    private int _stepCount = 0;
    private float _totalReward = 0f;

    public VehicleGymEnv(VehicleType vehicleType = VehicleType.Simple, int seed = 42, int maxSteps = 1000,
        string vehicleConfigName = null, ILogger logger = null, int scenarioLevel = 0, int physicsStepsPerRLStep = 1,
        int episodesPerScenario = 5, int envId = -1)
    {
        // Initialize physics simulator with flat terrain
        var terrain = new FlatPlaneTerrainProvider(0f);
        var physics = new CustomPhysicsSimulator(terrain, seed);

        _physicsStepsPerRLStep = Math.Max(1, physicsStepsPerRLStep); // Ensure at least 1 step
        _envId = envId;

        _logger = logger;
        if (logger == null)
            _logger = ConsoleLogger.Instance;

        // Load vehicle config if specified
        VehicleConfigData config = null;
        if (!string.IsNullOrEmpty(vehicleConfigName))
        {
            config = LoadVehicleConfig(vehicleConfigName);
        }

        // Create vehicle simulator based on selected type
        _vehicleSimulator = vehicleType switch
        {
            VehicleType.Simple => new SimpleVehicleSimulator(physics),
            VehicleType.VehicleService => new VehicleServiceSimulator(physics, _logger, config),
            _ => throw new ArgumentException($"Unknown vehicle type: {vehicleType}", nameof(vehicleType))
        };

        // Initialize components
        _observations = new ObservationBuilder();
        _actionInterpreter = new ActionInterpreter();
        _rewards = new RewardCalculator(maxSteps);
        _scenario = new TrainingScenario(seed, _logger, _envId, episodesPerScenario);
        _scenario.SetLevel((ScenarioLevel)scenarioLevel);

        // Initialize enemy array (simple static obstacles for Phase 1)
        _enemies = new EnemyComponent[MAX_ENEMIES];
        for (int i = 0; i < MAX_ENEMIES; i++)
        {
            _enemies[i].IsActive = false;
        }

        _currentTarget = new TargetPoint(Vector3.Zero);
        _previousPosition = Vector3.Zero;
    }

    private VehicleConfigData LoadVehicleConfig(string vehicleConfigName)
    {
        _logger.Log($"Loading vehicle config '{vehicleConfigName}'");

        // Create repository with custom base path
        var repository = new VehicleRepository(SystemFileAccess.Instance, _logger);

        // Get the config
        var config = repository.Get(vehicleConfigName);

        if (config == null)
        {
            _logger?.LogError($"Vehicle config '{vehicleConfigName}' not found in repository");
            throw new ArgumentException($"Vehicle config '{vehicleConfigName}' not found", nameof(vehicleConfigName));
        }

        _logger?.Log(
            $"Loaded vehicle config: MaxSpeed={config.MaxSpeed}, Acceleration={config.Acceleration}, Mass={config.Mass}");

        return config;
    }

    /// <summary>
    /// Reset environment to initial state.
    /// Returns initial observation.
    /// </summary>
    public float[] Reset()
    {
        // Generate spawn position and rotation
        Vector3 spawnPosition = _scenario.GetSpawnPosition();
        Quaternion spawnRotation = _scenario.GetSpawnRotation();

        // Generate target position
        _currentTarget = _scenario.GetTargetPosition(spawnPosition);

        // Update curriculum progress (must happen every reset for proper tracking)
        // Debug logging disabled to reduce output spam during testing
        // string envPrefix = _envId >= 0 ? $"[Env{_envId}] " : "";
        // _logger?.Log($"{envPrefix}[RESET] Calling UpdateCurriculum() before curriculum count: {_scenario.GetCurriculumEpisodeCount()}");
        _scenario.UpdateCurriculum();
        // _logger?.Log($"{envPrefix}[RESET] After UpdateCurriculum() curriculum count: {_scenario.GetCurriculumEpisodeCount()}");

        // Reset vehicle simulator
        _vehicleSimulator.Reset(spawnPosition, spawnRotation);

        // Reset enemies
        ClearAllEnemies();

        // Spawn enemies based on scenario level
        _scenario.SpawnEnemies(this, spawnPosition, _currentTarget.Position);

        // Reset reward calculator
        _rewards.Reset();

        // Reset episode tracking
        _stepCount = 0;
        _totalReward = 0f;
        _collisionCount = 0;
        if (_recordingEnabled)
        {
            _recordedFrames.Clear();
        }

        // Store initial position for reward calculation
        _previousPosition = spawnPosition;

        // Return initial observation
        return _observations.BuildObservation(
            _vehicleSimulator.Position,
            _vehicleSimulator.Rotation,
            _vehicleSimulator.Velocity,
            _currentTarget,
            _enemies
        );
    }

    /// <summary>
    /// Execute one step of simulation.
    /// Runs multiple physics substeps per RL decision for more realistic control frequency.
    /// Returns (observation, reward, done, info).
    /// </summary>
    public (float[] observation, float reward, bool done, Dictionary<string, object> info) Step(float[] action)
    {
        // Interpret action once (held constant across all physics substeps)
        var input = _actionInterpreter.Interpret(action);

        // Store position before first substep for tracking
        _previousPosition = _vehicleSimulator.Position;

        float totalReward = 0f;
        bool done = false;
        bool anyEnemyCollision = false;

        // Execute multiple physics steps with same action
        for (int substep = 0; substep < _physicsStepsPerRLStep; substep++)
        {
            // Store position before this substep for reward calculation
            Vector3 positionBeforeSubstep = _vehicleSimulator.Position;

            // Execute vehicle simulation step
            _vehicleSimulator.Step(input, PHYSICS_DELTA);

            // Build observation for reward calculation (needed for sensor data)
            float[] observation = _observations.BuildObservation(
                _vehicleSimulator.Position,
                _vehicleSimulator.Rotation,
                _vehicleSimulator.Velocity,
                _currentTarget,
                _enemies
            );

            // Check collision with enemies
            bool enemyCollision = CheckEnemyCollision(_vehicleSimulator.Position);
            if (enemyCollision)
                anyEnemyCollision = true;

            // Calculate reward for this substep
            Vector3 currentPosition = _vehicleSimulator.Position;
            Quaternion currentRotation = _vehicleSimulator.Rotation;
            float currentSpeed = _vehicleSimulator.Speed;

            // Only increment RL step count on the last substep
            bool isSubstep = (substep < _physicsStepsPerRLStep - 1);
            float substepReward = _rewards.CalculateReward(
                positionBeforeSubstep,
                currentPosition,
                currentRotation,
                currentSpeed,
                _currentTarget,
                input,
                enemyCollision,
                observation[9],
                observation[10],
                observation[11],
                observation[12],
                observation[13],
                observation[14],
                out bool substepDone,
                isSubstep
            );

            totalReward += substepReward;

            // Early exit if episode terminates
            if (substepDone)
            {
                done = true;
                break;
            }
        }

        // Build final observation after all substeps
        float[] finalObservation = _observations.BuildObservation(
            _vehicleSimulator.Position,
            _vehicleSimulator.Rotation,
            _vehicleSimulator.Velocity,
            _currentTarget,
            _enemies
        );

        // Update episode tracking (once per RL step)
        if (anyEnemyCollision)
            _collisionCount++;

        _stepCount++;
        _totalReward += totalReward;

        // Record frame if enabled
        if (_recordingEnabled)
        {
            _recordedFrames.Add(new EpisodeFrame
            {
                Timestamp = _stepCount * PHYSICS_DELTA * _physicsStepsPerRLStep,
                State = GetCurrentState(),
                Action = action,
                Reward = totalReward,
                Observation = finalObservation
            });
        }

        // Build info dictionary
        Vector3 finalPosition = _vehicleSimulator.Position;
        var info = new Dictionary<string, object>
        {
            ["step_count"] = _stepCount,
            ["target_distance"] = (finalPosition - _currentTarget.Position).Length(),
            ["vehicle_speed"] = _vehicleSimulator.Speed
        };

        return (finalObservation, totalReward, done, info);
    }


    /// <summary>
    /// Get observation space size.
    /// </summary>
    public int GetObservationSize() => ObservationBuilder.OBSERVATION_SIZE;

    /// <summary>
    /// Get action space size.
    /// </summary>
    public int GetActionSize() => ActionInterpreter.ACTION_SIZE;

    /// <summary>
    /// Get current curriculum episode count (for saving training state).
    /// </summary>
    public int GetCurriculumEpisodeCount()
    {
        int count = _scenario.GetCurriculumEpisodeCount();
        _logger?.Log($"[GET_CURRICULUM] Returning curriculum episode count: {count}");
        return count;
    }

    /// <summary>
    /// Set curriculum episode count (for resuming training with preserved curriculum state).
    /// Call this BEFORE first Reset() to restore curriculum progress from previous training.
    /// </summary>
    public void SetCurriculumEpisodeCount(int episodeCount) => _scenario.SetCurriculumEpisodeCount(episodeCount);

    /// <summary>
    /// Get current target position (for debugging/visualization).
    /// </summary>
    public TargetPoint GetCurrentTarget() => _currentTarget;

    /// <summary>
    /// Get current vehicle position (for debugging/visualization).
    /// </summary>
    public Vector3 GetVehiclePosition() => _vehicleSimulator.Position;

    /// <summary>
    /// Get current vehicle rotation (for debugging/visualization).
    /// </summary>
    public Quaternion GetVehicleRotation() => _vehicleSimulator.Rotation;

    /// <summary>
    /// Enable or disable episode recording for visualization/debugging.
    /// When enabled, clears existing recorded frames.
    /// </summary>
    public void EnableRecording(bool enable)
    {
        _recordingEnabled = enable;
        if (enable)
        {
            _recordedFrames.Clear();
        }
    }

    /// <summary>
    /// Get current environment state as dictionary (for visualization).
    /// Returns vehicle, target, and placeholder arrays for enemies/attacks/raycasts.
    /// </summary>
    public Dictionary<string, object> GetCurrentState()
    {
        var state = new Dictionary<string, object>
        {
            // Vehicle state
            ["vehicle_pos"] = new[]
            {
                _vehicleSimulator.Position.X,
                _vehicleSimulator.Position.Z
            },
            ["vehicle_velocity"] = new[]
            {
                _vehicleSimulator.Velocity.X,
                _vehicleSimulator.Velocity.Z
            },
            ["vehicle_rotation"] = _vehicleSimulator.Rotation.GetEulerY(), // Yaw angle
            ["vehicle_speed"] = _vehicleSimulator.Speed,

            // Target
            ["target_pos"] = new[]
            {
                _currentTarget.Position.X,
                _currentTarget.Position.Z
            },

            // Placeholder arrays (enemies/attacks not implemented yet)
            ["enemies"] = Array.Empty<Dictionary<string, object>>(),
            ["attacks"] = Array.Empty<Dictionary<string, object>>(),
            ["raycasts"] = Array.Empty<Dictionary<string, object>>()
        };

        var enemies = new List<Dictionary<string, object>>();
        foreach (var enemyComponent in _enemies)
        {
            if (!enemyComponent.IsActive)
                continue;

            enemies.Add(new Dictionary<string, object>
            {
                ["pos"] = new[]
                {
                    enemyComponent.Position.X,
                    enemyComponent.Position.Z
                }
            });
        }

        state["enemies"] = enemies;

        return state;
    }

    /// <summary>
    /// Get complete episode recording with all frames and metadata.
    /// </summary>
    public EpisodeRecording GetRecording()
    {
        return new EpisodeRecording
        {
            Frames = _recordedFrames.ToArray(),
            TotalReward = _totalReward,
            Success = (_vehicleSimulator.Position - _currentTarget.Position).Length() < 5f, // Within 5m of target
            CollisionCount = _collisionCount
        };
    }

    /// <summary>
    /// Check if vehicle has collided with any active enemy.
    /// </summary>
    /// <param name="vehiclePos">Vehicle position</param>
    /// <returns>True if collision detected</returns>
    private bool CheckEnemyCollision(Vector3 vehiclePos)
    {
        const float COLLISION_RADIUS = 2.0f;

        for (int i = 0; i < _activeEnemyCount && i < MAX_ENEMIES; i++)
        {
            if (!_enemies[i].IsActive) continue;

            float distance = (vehiclePos - _enemies[i].Position).Length();
            if (distance < COLLISION_RADIUS)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Clear all active enemies.
    /// </summary>
    public void ClearAllEnemies()
    {
        for (int i = 0; i < MAX_ENEMIES; i++)
        {
            _enemies[i].IsActive = false;
        }

        _activeEnemyCount = 0;
    }

    /// <summary>
    /// Spawn a new enemy at the specified position.
    /// Returns the index of the spawned enemy, or -1 if array is full.
    /// </summary>
    public int SpawnEnemy(Vector3 position)
    {
        if (_activeEnemyCount >= MAX_ENEMIES)
        {
            return -1; // Array full
        }

        // Find first inactive slot
        for (int i = 0; i < MAX_ENEMIES; i++)
        {
            if (!_enemies[i].IsActive)
            {
                _enemies[i] = new EnemyComponent
                {
                    Position = position,
                    Velocity = Vector3.Zero,
                    MaxSpeed = 0f, // Static for Phase 1
                    IsActive = true,
                    EnemyType = "static_obstacle"
                };
                _activeEnemyCount++;
                return i;
            }
        }

        return -1;
    }
}

/// <summary>
/// Represents a single frame in an episode recording.
/// </summary>
public struct EpisodeFrame
{
    public float Timestamp { get; set; }
    public Dictionary<string, object> State { get; set; }
    public float[] Action { get; set; }
    public float Reward { get; set; }
    public float[] Observation { get; set; }
}

/// <summary>
/// Represents a complete episode recording with metadata.
/// </summary>
public struct EpisodeRecording
{
    public EpisodeFrame[] Frames { get; set; }
    public float TotalReward { get; set; }
    public bool Success { get; set; }
    public int CollisionCount { get; set; }
}