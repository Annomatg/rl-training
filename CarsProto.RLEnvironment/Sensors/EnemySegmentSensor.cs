using System;
using CarsProto.Enemies.Components;
using CarsProto.Infrastructure.Math;

namespace CarsProto.RLEnvironment.Sensors;

/// <summary>
/// Adaptive directional segment sensor for enemy detection.
/// Provides 6 segments with dynamic boundaries based on movement direction:
/// - Forward motion: 3 wide front sensors (150°), 2 side sensors (90°), 1 back sensor (120°)
/// - Reverse motion: 1 wide front sensors (120°), 2 side sensors (90°), 3 wide back sensor (150°)
/// - Smooth lerping of segment boundaries based on longitudinal velocity
/// </summary>
public class EnemySegmentSensor
{
    public const float MAX_ENEMY_DISTANCE = 50f; // Normalize distances by this value
    private const float MAX_SPEED = 10f; // Normalize velocities by this value

    /// <summary>
    /// Write adaptive segment data to observation array.
    /// Each segment outputs the distance to the nearest enemy in that segment (6 dimensions total).
    /// Segment boundaries lerp smoothly based on velocity direction.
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
        // Calculate segment boundaries based on velocity
        SegmentBoundary[] segments = CalculateSegmentBoundaries(vehicleState.Forward, vehicleState.Velocity);

        // Initialize distances to max (no enemy detected)
        float[] segmentDistances = new float[6];
        for (int i = 0; i < 6; i++)
        {
            segmentDistances[i] = 1f; // Normalized max distance
        }

        // Process each active enemy
        foreach (var enemy in enemies)
        {
            if (!enemy.IsActive) continue;

            Vector3 toEnemy = enemy.Position - vehicleState.Position;
            float distance = toEnemy.Length();

            // Calculate angle to enemy in horizontal plane (relative to vehicle forward)
            float angle = CalculateHorizontalAngle(vehicleState.Forward, toEnemy);

            // Determine which segment this enemy belongs to
            int segmentIndex = GetSegmentIndex(angle, segments);

            // Update segment distance if this enemy is closer
            float normalizedDist = Math.Min(distance / MAX_ENEMY_DISTANCE, 1f);
            if (normalizedDist < segmentDistances[segmentIndex])
            {
                segmentDistances[segmentIndex] = normalizedDist;
            }
        }

        // Write segment distances to observation
        for (int i = 0; i < 6; i++)
        {
            observation[startIndex + i] = segmentDistances[i];
        }
    }

    /// <summary>
    /// Calculate adaptive segment boundaries based on vehicle velocity.
    /// Lerps between forward and reverse configurations.
    ///
    /// Segment meanings change with velocity:
    /// Forward (v=1): [FL, FC, FR, SL, SR, Back-Combined]
    /// Neutral (v=0): [S0, S1, S2, S3, S4, S5] (all 60°)
    /// Reverse (v=-1): [Front-Combined, BL, BC, SL, SR, BR]
    /// </summary>
    /// <param name="forward">Vehicle forward direction vector</param>
    /// <param name="velocity">Vehicle velocity vector</param>
    /// <returns>Array of 6 segment boundaries</returns>
    public static SegmentBoundary[] CalculateSegmentBoundaries(Vector3 forward, Vector3 velocity)
    {
        // Calculate longitudinal velocity (positive = forward, negative = reverse)
        float longitudinalVel = velocity.Dot(forward);
        float vNorm = Math.Clamp(longitudinalVel / MAX_SPEED, -1f, 1f);

        // Lerp factor: 0.0 = full reverse, 0.5 = neutral, 1.0 = full forward
        float lerpFactor = (vNorm + 1f) / 2f;

        SegmentBoundary[] segments = new SegmentBoundary[6];

        // CONFIGURATION:
        // Forward (lerpFactor=1.0): FC(20°) FL(50°) SL(50°) FR(50°) SR(50°) Back(140°)
        // Neutral (lerpFactor=0.5): All 60° each
        // Reverse (lerpFactor=0.0): Front(140°) SL(50°) BL(50°) SR(50°) BR(50°) BC(20°)

        // INDEX 0: Front-center (forward) → Front-combined (reverse)
        segments[0] = new SegmentBoundary(
            Lerp(-70f, -10f, lerpFactor),
            Lerp(70f, 10f, lerpFactor)
        );

        // INDEX 1: Front-left (forward) → side-Left (reverse)
        segments[1] = new SegmentBoundary(
            Lerp(-120f, -60f, lerpFactor),
            Lerp(-70f, -10f, lerpFactor)
        );

        // INDEX 2: Side-Left (forward) -> back-left (reverse)
        segments[2] = new SegmentBoundary(
            Lerp(-170f, -110f, lerpFactor),
            Lerp(-120f, -60f, lerpFactor)
        );

        // INDEX 3: Front-Right (forward) → side-right (reverse)
        segments[3] = new SegmentBoundary(
            Lerp(70f, 10f, lerpFactor),
            Lerp(120f, 60f, lerpFactor)
        );

        // INDEX 4: Side-Right (forward) -> back-right (reverse)
        segments[4] = new SegmentBoundary(
            Lerp(120f, 60f, lerpFactor),
            Lerp(170f, 110f, lerpFactor)
        );

        // INDEX 5: Back-Combined (forward) → Back-center (reverse)
        segments[5] = new SegmentBoundary(
            Lerp(170f, 110f, lerpFactor),
            Lerp(-170f, -110f, lerpFactor)
        );

        return segments;
    }

    /// <summary>
    /// Linear interpolation helper.
    /// </summary>
    private static float Lerp(float a, float b, float t)
    {
        return a + (b - a) * t;
    }

    /// <summary>
    /// Calculate horizontal angle from vehicle forward to target direction.
    /// Returns angle in degrees, range [-180, 180], where 0° = forward, +90° = right, -90° = left, ±180° = backward.
    /// </summary>
    private float CalculateHorizontalAngle(Vector3 forward, Vector3 toTarget)
    {
        // Project to horizontal plane
        Vector3 forwardFlat = new Vector3(forward.X, 0, forward.Z);
        Vector3 toTargetFlat = new Vector3(toTarget.X, 0, toTarget.Z);

        if (forwardFlat.Length() < 0.001f || toTargetFlat.Length() < 0.001f)
        {
            return 0f; // Degenerate case
        }

        forwardFlat = forwardFlat.Normalized();
        toTargetFlat = toTargetFlat.Normalized();

        // Calculate angle using atan2 for proper quadrant
        float angle = (float)Math.Atan2(
            forwardFlat.Cross(toTargetFlat).Y,
            forwardFlat.Dot(toTargetFlat)
        );

        // Convert to degrees
        return angle * (180f / (float)Math.PI);
    }

    /// <summary>
    /// Determine which segment an angle belongs to based on segment boundaries.
    /// Checks each segment in order and returns the first matching segment.
    /// </summary>
    private int GetSegmentIndex(float angle, SegmentBoundary[] segments)
    {
        // Check each segment boundary
        for (int i = 0; i < segments.Length; i++)
        {
            if (segments[i].Contains(angle))
            {
                return i;
            }
        }

        // Fallback: if no segment matches (shouldn't happen), return back segment
        return segments.Length - 1;
    }

    /// <summary>
    /// Segment boundary definition (min and max angles in degrees).
    /// </summary>
    public struct SegmentBoundary
    {
        public float MinAngle;
        public float MaxAngle;

        public SegmentBoundary(float minAngle, float maxAngle)
        {
            MinAngle = minAngle;
            MaxAngle = maxAngle;
        }

        public bool Contains(float angle)
        {
            // Handle wrapping for back segment (e.g., 120° to -120° wraps through ±180°)
            if (MinAngle > MaxAngle)
            {
                // Wrapping case: angle is in range if it's >= MinAngle OR <= MaxAngle
                return angle >= MinAngle || angle <= MaxAngle;
            }
            else
            {
                // Normal case: angle is in range if it's between MinAngle and MaxAngle
                return angle >= MinAngle && angle <= MaxAngle;
            }
        }
    }
}