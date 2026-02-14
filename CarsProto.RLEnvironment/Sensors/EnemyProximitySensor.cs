using System;
using CarsProto.Enemies.Components;
using CarsProto.Infrastructure.Math;

namespace CarsProto.RLEnvironment.Sensors;

/// <summary>
/// Sensor for nearest enemy proximity information.
/// Provides 5D observation: distance, angle, height difference, and velocity components.
/// </summary>
public class EnemyProximitySensor
{
    private const float MAX_ENEMY_DISTANCE = 50f; // Normalize distances by this value
    private const float MAX_SPEED = 25f; // Normalize velocities by this value

    /// <summary>
    /// Write nearest enemy data to observation array.
    /// If no active enemies, writes zeros.
    /// Observation: [distNorm, angleRad, heightDiff, velX, velZ] (5 dimensions)
    /// </summary>
    /// <param name="vehicleState">Current vehicle state</param>
    /// <param name="enemies">Array of enemy components</param>
    /// <param name="observation">Target observation array</param>
    /// <param name="startIndex">Starting index in observation array</param>
    public void WriteToObservation(
        VehicleState vehicleState,
        EnemyComponent[] enemies,
        float[] observation,
        int startIndex)
    {
        // Find nearest active enemy
        EnemyComponent? nearest = null;
        float minDist = float.MaxValue;

        foreach (var enemy in enemies)
        {
            if (!enemy.IsActive) continue;

            float dist = (enemy.Position - vehicleState.Position).Length();
            if (dist < minDist)
            {
                minDist = dist;
                nearest = enemy;
            }
        }

        if (nearest.HasValue)
        {
            var enemy = nearest.Value;
            Vector3 toEnemy = enemy.Position - vehicleState.Position;
            float distance = toEnemy.Length();

            // Distance normalized [0, 1]
            observation[startIndex + 0] = Math.Min(distance / MAX_ENEMY_DISTANCE, 1f);

            // Angle to enemy relative to vehicle forward direction [-1, 1]
            // Calculate angle in horizontal plane (ignore Y component)
            Vector3 forward = vehicleState.Forward;
            Vector3 toEnemyFlat = new Vector3(toEnemy.X, 0, toEnemy.Z);

            if (toEnemyFlat.Length() > 0.001f) // Avoid division by zero
            {
                toEnemyFlat = toEnemyFlat.Normalized();
                Vector3 forwardFlat = new Vector3(forward.X, 0, forward.Z).Normalized();

                // Calculate angle using atan2 for proper quadrant
                float angle = (float)Math.Atan2(
                    forwardFlat.Cross(toEnemyFlat).Y,
                    forwardFlat.Dot(toEnemyFlat)
                );
                observation[startIndex + 1] = angle / (float)Math.PI; // Normalize to [-1, 1]
            }
            else
            {
                observation[startIndex + 1] = 0f; // Enemy directly above/below
            }

            // Height difference normalized
            observation[startIndex + 2] = (enemy.Position.Y - vehicleState.Position.Y) / 10f;

            // Enemy velocity components (normalized)
            observation[startIndex + 3] = enemy.Velocity.X / MAX_SPEED;
            observation[startIndex + 4] = enemy.Velocity.Z / MAX_SPEED;
        }
        else
        {
            // No active enemies - write zeros
            for (int i = 0; i < 5; i++)
            {
                observation[startIndex + i] = 0f;
            }
        }
    }
}
