using System;
using CarsProto.Infrastructure.Logging;
using CarsProto.Infrastructure.Math;
using CarsProto.RLEnvironment.Sensors;

namespace CarsProto.RLEnvironment;

/// <summary>
/// Scenario difficulty levels for curriculum learning.
/// Phase 1: Only StaticTarget is implemented.
/// </summary>
public enum ScenarioLevel
{
    StaticTarget, // Phase 1: No obstacles, just reach static target
    MovingTarget, // Future: Target moves slowly
    StaticObstacles, // Future: Enemies don't move
    SlowMovingEnemies, // Future: Enemies move at 50% speed
    FullSpeed, // Future: Real game speed
    WithAttacks // Future: Add attack telegraphs
}

/// <summary>
/// Manages training scenario configuration and spawn points.
/// Phase 1: Simple static target scenario with randomized spawn positions.
/// </summary>
public class TrainingScenario
{
    // Spawn area configuration
    private const float SPAWN_AREA_SIZE = 50f;
    private const float MIN_TARGET_DISTANCE = 20f;
    private const float MAX_TARGET_DISTANCE = 50f;
    private const float SPAWN_HEIGHT = 1f;

    // Enemy spawn configuration
    private const int STATIC_OBSTACLES_ENEMY_COUNT = 5;
    private const float MIN_ENEMY_SPAWN_DISTANCE = 10f; // Min distance from vehicle
    private const float MAX_ENEMY_SPAWN_DISTANCE = 40f; // Max distance from vehicle

    // Wall pattern configuration
    private const int WALL_ENEMY_COUNT = 5;
    private const float WALL_SPACING = 3.0f; // Meters between enemies in wall
    private const float WALL_ROTATION_VARIANCE_DEG = 15f; // +/- degrees
    private const float WALL_SIDE_DISPLACEMENT_MAX = 5f; // Max sideways shift

    private readonly Random _random;
    private readonly ScenarioCurriculum _curriculum;
    private readonly ILogger _logger;
    private readonly int _envId; // Environment ID for debugging (-1 if not set)
    private ScenarioLevel _level;

    public TrainingScenario(int seed = 42, ILogger logger = null, int envId = -1, int episodesPerScenario = 5)
    {
        _random = new Random(seed);
        _logger = logger ?? NullLogger.Instance;
        _envId = envId;
        _curriculum = new ScenarioCurriculum(seed, episodesPerScenario, _logger, _envId);
        _level = ScenarioLevel.StaticTarget;
    }

    /// <summary>
    /// Set scenario difficulty level.
    /// Phase 1: StaticTarget and StaticObstacles are implemented.
    /// </summary>
    public void SetLevel(ScenarioLevel level)
    {
        if (level != ScenarioLevel.StaticTarget && level != ScenarioLevel.StaticObstacles)
        {
            throw new NotImplementedException(
                $"Scenario level {level} not implemented in Phase 1. Only StaticTarget and StaticObstacles are supported.");
        }

        _level = level;
    }

    /// <summary>
    /// Get current scenario level.
    /// </summary>
    public ScenarioLevel GetLevel() => _level;

    /// <summary>
    /// Set curriculum episode count (for resuming training with preserved state).
    /// </summary>
    public void SetCurriculumEpisodeCount(int episodeCount) => _curriculum.SetEpisodeCount(episodeCount);

    /// <summary>
    /// Generate random spawn position for vehicle.
    /// Returns position in flat arena at spawn height.
    /// </summary>
    public Vector3 GetSpawnPosition()
    {
        float x = (float)(_random.NextDouble() * SPAWN_AREA_SIZE - SPAWN_AREA_SIZE / 2f);
        float z = (float)(_random.NextDouble() * SPAWN_AREA_SIZE - SPAWN_AREA_SIZE / 2f);
        return new Vector3(x, SPAWN_HEIGHT, z);
    }

    /// <summary>
    /// Generate random spawn rotation for vehicle.
    /// Returns quaternion representing random horizontal rotation (yaw only).
    /// </summary>
    public Quaternion GetSpawnRotation()
    {
        float randomYaw = (float)(_random.NextDouble() * Math.Tau); // Random angle 0 to 2*PI
        return new Quaternion(Vector3.Up, randomYaw);
    }

    /// <summary>
    /// Generate target position based on spawn position.
    /// Phase 1: Static target at random distance/direction from spawn.
    /// </summary>
    /// <param name="spawnPosition">Vehicle spawn position</param>
    /// <returns>Target position</returns>
    public TargetPoint GetTargetPosition(Vector3 spawnPosition)
    {
        // Random distance within configured range
        float distance =
            (float)(_random.NextDouble() * (MAX_TARGET_DISTANCE - MIN_TARGET_DISTANCE) + MIN_TARGET_DISTANCE);

        // Random horizontal angle
        float angle = (float)(_random.NextDouble() * Math.Tau);

        // Calculate target position
        float targetX = spawnPosition.X + distance * (float)Math.Cos(angle);
        float targetZ = spawnPosition.Z + distance * (float)Math.Sin(angle);

        // Keep target at same height for Phase 1
        Vector3 targetPosition = new Vector3(targetX, SPAWN_HEIGHT, targetZ);

        return new TargetPoint(targetPosition);
    }

    /// <summary>
    /// Reset random seed for deterministic scenario generation.
    /// </summary>
    public void ResetSeed(int seed)
    {
        // Create new random with specified seed
        // Note: Random doesn't have a reset method, so we'd need to track this differently
        // For Phase 1, this is a placeholder for future implementation
    }

    /// <summary>
    /// Spawn enemies based on current scenario level and curriculum progress.
    /// </summary>
    /// <param name="gymEnv">Gym environment to spawn enemies into</param>
    /// <param name="vehicleSpawnPos">Vehicle spawn position</param>
    /// <param name="targetPos">Target position (used for pattern-based spawning)</param>
    public void SpawnEnemies(VehicleGymEnv gymEnv, Vector3 vehicleSpawnPos, Vector3 targetPos)
    {
        switch (_level)
        {
            case ScenarioLevel.StaticTarget:
            case ScenarioLevel.MovingTarget:
                // No enemies in these scenarios
                break;

            case ScenarioLevel.StaticObstacles:
                // Select spawn pattern based on curriculum
                EnemySpawnPattern pattern = _curriculum.SelectPattern();

                // Spawn enemies using selected pattern
                SpawnEnemiesByPattern(gymEnv, vehicleSpawnPos, targetPos, pattern);
                break;

            default:
                throw new NotImplementedException($"Enemy spawning for {_level} not implemented");
        }
    }

    /// <summary>
    /// Spawn enemies using the specified pattern.
    /// </summary>
    private void SpawnEnemiesByPattern(VehicleGymEnv gymEnv, Vector3 vehiclePos, Vector3 targetPos, EnemySpawnPattern pattern)
    {
        switch (pattern)
        {
            case EnemySpawnPattern.Random:
                SpawnRandomPattern(gymEnv, vehiclePos, STATIC_OBSTACLES_ENEMY_COUNT);
                break;

            case EnemySpawnPattern.WallBlocking:
                SpawnWallBlockingPattern(gymEnv, vehiclePos, targetPos);
                break;

            case EnemySpawnPattern.Flanking:
                SpawnFlankingPattern(gymEnv, vehiclePos, targetPos);
                break;

            case EnemySpawnPattern.Surrounding:
                SpawnSurroundingPattern(gymEnv, vehiclePos);
                break;

            case EnemySpawnPattern.TargetDefense:
                SpawnTargetDefensePattern(gymEnv, vehiclePos, targetPos);
                break;

            default:
                // Fallback to random
                SpawnRandomPattern(gymEnv, vehiclePos, STATIC_OBSTACLES_ENEMY_COUNT);
                break;
        }
    }

    /// <summary>
    /// Spawn enemies in random positions around vehicle (original behavior).
    /// </summary>
    private void SpawnRandomPattern(VehicleGymEnv gymEnv, Vector3 vehiclePos, int count)
    {
        for (int i = 0; i < count; i++)
        {
            Vector3 spawnPos = GenerateRandomEnemyPosition(vehiclePos);
            gymEnv.SpawnEnemy(spawnPos);
        }
    }

    /// <summary>
    /// Spawn wall of enemies blocking path between vehicle and target.
    /// Wall has randomness: distance, rotation, and sideways displacement.
    /// </summary>
    private void SpawnWallBlockingPattern(VehicleGymEnv gymEnv, Vector3 vehiclePos, Vector3 targetPos)
    {
        // Calculate direction from vehicle to target
        Vector3 toTarget = targetPos - vehiclePos;
        float pathLength = toTarget.Length();

        // Random wall distance (30-70% along path to target)
        float wallDistanceRatio = 0.3f + (float)_random.NextDouble() * 0.4f; // 0.3 to 0.7
        float wallDistance = pathLength * wallDistanceRatio;

        // Calculate wall center position
        Vector3 wallCenter = vehiclePos + toTarget.Normalized() * wallDistance;

        // Calculate wall orientation (perpendicular to path)
        Vector3 pathDirection = toTarget.Normalized();
        Vector3 wallDirection = new Vector3(-pathDirection.Z, 0, pathDirection.X);

        // Apply random rotation variance (-15 to +15 degrees)
        float rotationVarianceDeg = (float)(_random.NextDouble() * 2.0 - 1.0) * WALL_ROTATION_VARIANCE_DEG;
        float rotationVarianceRad = rotationVarianceDeg * (float)Math.PI / 180f;
        wallDirection = RotateVectorAroundY(wallDirection, rotationVarianceRad);

        // Apply random sideways displacement
        float sideDisplacement = (float)(_random.NextDouble() * 2.0 - 1.0) * WALL_SIDE_DISPLACEMENT_MAX;
        wallCenter += wallDirection * sideDisplacement;

        // Spawn enemies in wall formation
        for (int i = 0; i < WALL_ENEMY_COUNT; i++)
        {
            // Calculate offset from center (spread evenly)
            float offset = (i - (WALL_ENEMY_COUNT - 1) / 2.0f) * WALL_SPACING;
            Vector3 enemyPos = wallCenter + wallDirection * offset;

            // Keep at spawn height
            enemyPos.Y = SPAWN_HEIGHT;

            gymEnv.SpawnEnemy(enemyPos);
        }
    }

    /// <summary>
    /// Spawn enemies on the flanks (left/right of path).
    /// </summary>
    private void SpawnFlankingPattern(VehicleGymEnv gymEnv, Vector3 vehiclePos, Vector3 targetPos)
    {
        Vector3 toTarget = targetPos - vehiclePos;
        Vector3 pathDirection = toTarget.Normalized();

        // Perpendicular direction (for left/right placement)
        Vector3 perpendicular = new Vector3(-pathDirection.Z, 0, pathDirection.X);

        int enemiesPerSide = STATIC_OBSTACLES_ENEMY_COUNT / 2;

        // Left side enemies
        for (int i = 0; i < enemiesPerSide; i++)
        {
            float distanceAlongPath = (float)_random.NextDouble() * toTarget.Length() * 0.8f;
            float distanceToSide = 5f + (float)_random.NextDouble() * 5f; // 5-10m from path

            Vector3 pos = vehiclePos + pathDirection * distanceAlongPath + perpendicular * distanceToSide;
            pos.Y = SPAWN_HEIGHT;
            gymEnv.SpawnEnemy(pos);
        }

        // Right side enemies
        for (int i = 0; i < enemiesPerSide; i++)
        {
            float distanceAlongPath = (float)_random.NextDouble() * toTarget.Length() * 0.8f;
            float distanceToSide = 5f + (float)_random.NextDouble() * 5f;

            Vector3 pos = vehiclePos + pathDirection * distanceAlongPath - perpendicular * distanceToSide;
            pos.Y = SPAWN_HEIGHT;
            gymEnv.SpawnEnemy(pos);
        }

        // One extra in center if odd count
        if (STATIC_OBSTACLES_ENEMY_COUNT % 2 == 1)
        {
            float distanceAlongPath = (float)_random.NextDouble() * toTarget.Length() * 0.6f;
            Vector3 pos = vehiclePos + pathDirection * distanceAlongPath;
            pos.Y = SPAWN_HEIGHT;
            gymEnv.SpawnEnemy(pos);
        }
    }

    /// <summary>
    /// Spawn enemies in a circle around the vehicle.
    /// </summary>
    private void SpawnSurroundingPattern(VehicleGymEnv gymEnv, Vector3 vehiclePos)
    {
        float radius = 12f + (float)_random.NextDouble() * 8f; // 12-20m radius

        for (int i = 0; i < STATIC_OBSTACLES_ENEMY_COUNT; i++)
        {
            float angle = (float)i / STATIC_OBSTACLES_ENEMY_COUNT * (float)Math.Tau;
            // Add small random offset to angle
            angle += (float)(_random.NextDouble() * 2.0 - 1.0) * 0.3f;

            Vector3 pos = vehiclePos + new Vector3(
                (float)Math.Cos(angle) * radius,
                0,
                (float)Math.Sin(angle) * radius
            );
            pos.Y = SPAWN_HEIGHT;
            gymEnv.SpawnEnemy(pos);
        }
    }

    /// <summary>
    /// Spawn enemies in a half circle around target, facing vehicle.
    /// Creates defensive formation requiring precise approach and avoidance.
    /// </summary>
    private void SpawnTargetDefensePattern(VehicleGymEnv gymEnv, Vector3 vehiclePos, Vector3 targetPos)
    {
        // Calculate direction from target to vehicle
        Vector3 toVehicle = vehiclePos - targetPos;
        float baseAngle = (float)Math.Atan2(toVehicle.Z, toVehicle.X);

        // Random radius around target (8-15m)
        float radius = 8f + (float)_random.NextDouble() * 7f;

        // Spawn enemies in semicircle facing vehicle
        // Arc spans 180 degrees centered on vehicle direction
        for (int i = 0; i < STATIC_OBSTACLES_ENEMY_COUNT; i++)
        {
            // Distribute enemies evenly across 180-degree arc
            float arcPosition = (float)i / (STATIC_OBSTACLES_ENEMY_COUNT - 1); // 0.0 to 1.0
            float angleOffset = (arcPosition - 0.5f) * (float)Math.PI; // -90° to +90°

            // Add small random variance (±10 degrees)
            angleOffset += (float)(_random.NextDouble() * 2.0 - 1.0) * 0.174f; // ±0.174 rad = ±10°

            float angle = baseAngle + angleOffset;

            // Apply small radius variance (±1m)
            float radiusVariance = radius + (float)(_random.NextDouble() * 2.0 - 1.0) * 1f;

            Vector3 pos = targetPos + new Vector3(
                (float)Math.Cos(angle) * radiusVariance,
                0,
                (float)Math.Sin(angle) * radiusVariance
            );
            pos.Y = SPAWN_HEIGHT;
            gymEnv.SpawnEnemy(pos);
        }
    }

    /// <summary>
    /// Generate random enemy spawn position around vehicle.
    /// </summary>
    private Vector3 GenerateRandomEnemyPosition(Vector3 vehiclePos)
    {
        // Random distance from vehicle
        float distance = (float)(_random.NextDouble() *
            (MAX_ENEMY_SPAWN_DISTANCE - MIN_ENEMY_SPAWN_DISTANCE) +
            MIN_ENEMY_SPAWN_DISTANCE);

        // Random horizontal angle
        float angle = (float)(_random.NextDouble() * Math.Tau);

        // Calculate position
        float x = vehiclePos.X + distance * (float)Math.Cos(angle);
        float z = vehiclePos.Z + distance * (float)Math.Sin(angle);

        // Keep enemy at same height as vehicle for Phase 1
        return new Vector3(x, SPAWN_HEIGHT, z);
    }

    /// <summary>
    /// Rotate a vector around the Y axis by the specified angle in radians.
    /// </summary>
    private Vector3 RotateVectorAroundY(Vector3 vector, float angleRad)
    {
        float cos = (float)Math.Cos(angleRad);
        float sin = (float)Math.Sin(angleRad);

        return new Vector3(
            vector.X * cos - vector.Z * sin,
            vector.Y,
            vector.X * sin + vector.Z * cos
        );
    }

    /// <summary>
    /// Update curriculum progress. Should be called once per episode reset.
    /// </summary>
    public void UpdateCurriculum()
    {
        _curriculum.UpdateProgress();
        // Debug logging disabled to reduce output spam during testing
        // int episodeCount = _curriculum.GetEpisodeCount();
        // float progress = _curriculum.GetProgress();
        // string envPrefix = _envId >= 0 ? $"[Env{_envId}] " : "";
        // _logger?.Log($"{envPrefix}[CURRICULUM] Episode {episodeCount}, Progress: {progress:F4}");
    }

    /// <summary>
    /// Get curriculum progress for monitoring [0.0 - 1.0].
    /// </summary>
    public float GetCurriculumProgress() => _curriculum.GetProgress();

    /// <summary>
    /// Get curriculum episode count.
    /// </summary>
    public int GetCurriculumEpisodeCount() => _curriculum.GetEpisodeCount();

    /// <summary>
    /// Get current predefined pattern chance [0.0 - 1.0].
    /// </summary>
    public float GetPredefinedChance() => _curriculum.GetPredefinedChance();
}