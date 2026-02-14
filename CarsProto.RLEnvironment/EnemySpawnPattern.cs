namespace CarsProto.RLEnvironment;

/// <summary>
/// Enemy spawn patterns for training scenarios.
/// Used in curriculum learning to teach specific situations.
/// </summary>
public enum EnemySpawnPattern
{
    /// <summary>
    /// Fully random enemy positions around vehicle.
    /// </summary>
    Random,

    /// <summary>
    /// Wall of enemies blocking path between vehicle and target.
    /// Forces agent to learn path planning and obstacle avoidance.
    /// </summary>
    WallBlocking,

    /// <summary>
    /// Enemies positioned on flanks (left/right of path).
    /// Teaches side obstacle avoidance.
    /// </summary>
    Flanking,

    /// <summary>
    /// Enemies surrounding vehicle in a circle.
    /// Teaches escape and navigation under pressure.
    /// </summary>
    Surrounding,

    /// <summary>
    /// Enemies in half circle around target, facing vehicle.
    /// Creates defensive formation requiring precise approach and avoidance.
    /// </summary>
    TargetDefense
}
