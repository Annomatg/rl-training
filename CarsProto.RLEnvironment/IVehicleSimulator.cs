using CarsProto.Vehicle.Interfaces;
using CarsProto.Infrastructure.Math;

namespace CarsProto.RLEnvironment;

/// <summary>
/// Abstraction for vehicle simulation in RL training.
/// Enables switching between simple kinematic physics and full VehicleService.
/// </summary>
public interface IVehicleSimulator
{
    /// <summary>
    /// Reset vehicle to initial state.
    /// </summary>
    /// <param name="position">Spawn position</param>
    /// <param name="rotation">Spawn rotation</param>
    void Reset(Vector3 position, Quaternion rotation);

    /// <summary>
    /// Execute one simulation step with given input.
    /// </summary>
    /// <param name="input">Vehicle input (throttle, steer, brake, etc.)</param>
    /// <param name="delta">Physics delta time</param>
    void Step(VehicleInput input, float delta);

    /// <summary>
    /// Get current vehicle position.
    /// </summary>
    Vector3 Position { get; }

    /// <summary>
    /// Get current vehicle rotation.
    /// </summary>
    Quaternion Rotation { get; }

    /// <summary>
    /// Get current vehicle velocity.
    /// </summary>
    Vector3 Velocity { get; }

    /// <summary>
    /// Get current vehicle speed (magnitude of velocity).
    /// </summary>
    float Speed { get; }
}
