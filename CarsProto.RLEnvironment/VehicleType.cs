namespace CarsProto.RLEnvironment;

/// <summary>
/// Vehicle simulation type for RL training.
/// </summary>
public enum VehicleType
{
    /// <summary>
    /// Simple kinematic vehicle with basic physics.
    /// Fast training, simplified physics model.
    /// </summary>
    Simple,

    /// <summary>
    /// Full VehicleService with drift, boost, suspension.
    /// Accurate physics, slower training, matches production gameplay.
    /// </summary>
    VehicleService
}
