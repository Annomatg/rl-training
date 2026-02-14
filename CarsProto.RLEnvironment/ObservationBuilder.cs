using CarsProto.Enemies.Components;
using CarsProto.Infrastructure.Math;
using CarsProto.RLEnvironment.Sensors;

namespace CarsProto.RLEnvironment;

/// <summary>
/// Builds observation vectors for RL training.
/// Phase 1: Vehicle state (6) + target (3) + adaptive enemy segments (6) = 15 dimensions.
/// </summary>
public class ObservationBuilder
{
    /// <summary>
    /// Observation space size for Phase 1.
    /// 6 (vehicle state) + 3 (target) + 6 (adaptive enemy segments) = 15 dimensions.
    /// </summary>
    public const int OBSERVATION_SIZE = 15;

    private readonly EnemySegmentSensor _enemySegmentSensor;
    private readonly TargetSensor _targetSensor;
    private readonly VehicleStateSensor _vehicleStateSensor;

    public ObservationBuilder()
    {
        _vehicleStateSensor = new VehicleStateSensor();
        _targetSensor = new TargetSensor();
        _enemySegmentSensor = new EnemySegmentSensor();
    }

    /// <summary>
    /// Build complete observation vector from vehicle, target, and enemy state.
    /// Phase 1: [vehicle state (6), target (3), adaptive enemy segments (6)] = 15 dimensions total.
    /// </summary>
    /// <param name="position">Vehicle position</param>
    /// <param name="rotation">Vehicle rotation</param>
    /// <param name="velocity">Vehicle velocity</param>
    /// <param name="target">Target position</param>
    /// <param name="enemies">Array of enemy components</param>
    /// <returns>Observation array of size 15</returns>
    public float[] BuildObservation(Vector3 position, Quaternion rotation, Vector3 velocity, TargetPoint target,
        EnemyComponent[] enemies)
    {
        float[] observation = new float[OBSERVATION_SIZE];

        // Get vehicle state
        VehicleState vehicleState = _vehicleStateSensor.GetState(position, rotation, velocity);

        // Write vehicle state to observation (indices 0-5)
        _vehicleStateSensor.WriteToObservation(vehicleState, observation, 0);

        // Write target info to observation (indices 6-8)
        _targetSensor.WriteToObservation(vehicleState, target, observation, 6);

        // Write adaptive enemy segment info to observation (indices 9-14)
        _enemySegmentSensor.WriteToObservation(vehicleState, enemies, observation, 9);

        return observation;
    }

    /// <summary>
    /// Get observation size (for validation and testing).
    /// </summary>
    public int GetObservationSize() => OBSERVATION_SIZE;
}