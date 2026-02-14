using System;
using CarsProto.Infrastructure.Math;

namespace CarsProto.RLEnvironment.Sensors;

/// <summary>
/// Vehicle state for RL observation.
/// </summary>
public readonly struct VehicleState
{
    public Vector3 Position { get; init; }
    public Quaternion Rotation { get; init; }
    public Vector3 Velocity { get; init; }
    public float Speed { get; init; }
    public float RotationY { get; init; }
    public Vector3 Forward { get; init; }
}

/// <summary>
/// Extracts vehicle state information for RL observations.
/// Phase 1: Simplified - provides position, velocity, rotation, and forward direction.
/// </summary>
public class VehicleStateSensor
{
    private const float MAX_SPEED = 25f;

    /// <summary>
    /// Extract vehicle state from physics simulator.
    /// </summary>
    /// <param name="position">Vehicle world position</param>
    /// <param name="rotation">Vehicle rotation (quaternion)</param>
    /// <param name="velocity">Vehicle velocity vector</param>
    /// <returns>Normalized vehicle state</returns>
    public VehicleState GetState(Vector3 position, Quaternion rotation, Vector3 velocity)
    {
        // Calculate forward direction from rotation
        var basis = new Matrix3(rotation);
        var forward = basis.Z; // Uses Z as forward

        // Calculate rotation Y (yaw) from quaternion
        // Use GetEuler().Y instead of custom GetYawFromQuaternion() which has bugs
        float rotationY = rotation.GetEulerY();

        // Calculate speed magnitude
        float speed = velocity.Length();

        return new VehicleState
        {
            Position = position,
            Rotation = rotation,
            Velocity = velocity,
            Speed = speed,
            RotationY = rotationY,
            Forward = forward
        };
    }

    /// <summary>
    /// Build observation vector from vehicle state (6 dimensions for Phase 1).
    /// Returns: [velX, velY, velZ, rotY, speed, angularVel]
    /// Note: angularVel is placeholder (0) in Phase 1 - will be calculated from rotation deltas in later phases.
    /// </summary>
    public void WriteToObservation(VehicleState state, float[] observation, int startIndex)
    {
        // Velocity components (normalized by max speed)
        observation[startIndex + 0] = state.Velocity.X / MAX_SPEED;
        observation[startIndex + 1] = state.Velocity.Y / MAX_SPEED;
        observation[startIndex + 2] = state.Velocity.Z / MAX_SPEED;

        // Rotation Y (already in radians, normalized to [-1, 1] by dividing by PI)
        observation[startIndex + 3] = state.RotationY / (float)Math.PI;

        // Speed (normalized by max speed)
        observation[startIndex + 4] = state.Speed / MAX_SPEED;

        // Angular velocity (placeholder for Phase 1 - requires tracking rotation over time)
        observation[startIndex + 5] = 0f;
    }
}