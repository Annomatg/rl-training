using CarsProto.Infrastructure.Math;

namespace CarsProto.RLEnvironment.Sensors;

/// <summary>
/// Target point for vehicle navigation.
/// </summary>
public readonly struct TargetPoint
{
    public Vector3 Position { get; init; }

    public TargetPoint(Vector3 position)
    {
        Position = position;
    }
}

/// <summary>
/// Calculates target-relative information for RL observations.
/// Phase 1: Distance, angle, and height difference to static target.
/// </summary>
public class TargetSensor
{
    private const float MAX_DISTANCE = 100f; // Map size for normalization

    /// <summary>
    /// Build observation vector from target information (3 dimensions for Phase 1).
    /// Returns: [distanceNorm, angleRad, heightDiff]
    /// </summary>
    /// <param name="vehicleState">Current vehicle state</param>
    /// <param name="target">Target position</param>
    /// <param name="observation">Observation array to write to</param>
    /// <param name="startIndex">Starting index in observation array</param>
    public void WriteToObservation(VehicleState vehicleState, TargetPoint target, float[] observation, int startIndex)
    {
        // Calculate vector to target
        Vector3 toTarget = target.Position - vehicleState.Position;
        float distance = toTarget.Length();

        // Distance normalized by max map size
        observation[startIndex + 0] = distance / MAX_DISTANCE;

        // Angle to target relative to vehicle forward direction
        // Calculate angle in vehicle's local frame
        float angleRad = CalculateAngleToTarget(vehicleState, toTarget);
        observation[startIndex + 1] = angleRad / (float)System.Math.PI; // Normalize to [-1, 1]

        // Height difference (normalized by max distance)
        float heightDiff = target.Position.Y - vehicleState.Position.Y;
        observation[startIndex + 2] = heightDiff / MAX_DISTANCE;
    }

    /// <summary>
    /// Calculate angle to target relative to vehicle's forward direction.
    /// Returns angle in radians [-PI, PI], where:
    /// - 0 = directly ahead
    /// - PI or -PI = directly behind
    /// - PI/2 = 90 degrees to the left
    /// - -PI/2 = 90 degrees to the right
    /// </summary>
    private float CalculateAngleToTarget(VehicleState vehicleState, Vector3 toTarget)
    {
        // Project to horizontal plane (ignore Y for angle calculation)
        Vector3 toTargetFlat = new Vector3(toTarget.X, 0, toTarget.Z).Normalized();
        Vector3 forwardFlat = new Vector3(vehicleState.Forward.X, 0, vehicleState.Forward.Z).Normalized();

        // Handle zero-length vectors
        if (toTargetFlat.LengthSquared() < 0.0001f || forwardFlat.LengthSquared() < 0.0001f)
            return 0f;

        // Calculate signed angle using atan2(cross product, dot product)
        float dotProduct = forwardFlat.Dot(toTargetFlat);
        Vector3 crossProduct = forwardFlat.Cross(toTargetFlat);
        float angle = (float)System.Math.Atan2(crossProduct.Y, dotProduct);

        return angle;
    }
}
