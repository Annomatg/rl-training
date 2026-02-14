using System;
using System.Collections.Generic;
using CarsProto.Infrastructure.Math;
using CarsProto.Shared.Interfaces;
using CarsProto.Vehicle;
using CarsProto.Vehicle.Interfaces;

namespace CarsProto.RLEnvironment;

/// <summary>
/// Custom physics simulator for headless testing and RL training.
///
/// Design Principles:
/// - No Godot physics engine dependencies (PhysicsServer, collision shapes, etc.)
/// - Deterministic simulation (same seed = same results)
/// - Fast execution for batch training (200-1000x faster than Godot)
/// - Simplified collision resolution (ground clamping only)
///
/// Use Cases:
/// - RL training without rendering overhead
/// - Automated unit testing
/// - Deterministic physics replay
/// - Multi-vehicle batch simulation
///
/// Limitations:
/// - No complex mesh collisions (terrain provider only)
/// - No vehicle-to-vehicle collisions (can be added later)
/// - Simplified movement (kinematic only, no MoveAndSlide)
/// </summary>
public class CustomPhysicsSimulator : IPhysicsSimulator
{
    private readonly Random _random;
    private readonly ITerrainProvider _terrain;

    private Vector3 _position;
    private Quaternion _rotation;
    private Vector3 _velocity;

    /// <summary>
    /// Constructor: Create a custom physics simulator with terrain and optional random seed.
    /// </summary>
    /// <param name="terrain">Terrain provider for ground height/normal queries</param>
    /// <param name="seed">Random seed for deterministic simulation (default: 42)</param>
    public CustomPhysicsSimulator(ITerrainProvider terrain, int seed = 42)
    {
        _terrain = terrain ?? throw new ArgumentNullException(nameof(terrain));
        _random = new Random(seed);

        _position = Vector3.Zero;
        _rotation = Quaternion.Identity;
        _velocity = Vector3.Zero;
    }

    // ========================================
    // Transform State
    // ========================================

    public void Initialize()
    {
    }

    public Vector3 Position
    {
        get => _position;
        set => _position = value;
    }

    public Quaternion Rotation
    {
        get => _rotation;
        set => _rotation = value;
    }

    public Vector3 Velocity
    {
        get => _velocity;
        set => _velocity = value;
    }

    // ========================================
    // Collision Geometry
    // ========================================

    /// <summary>
    /// Fixed bounding box size for custom physics simulator.
    /// Returns approximate vehicle dimensions (width, height, length).
    /// </summary>
    public Vector3 BoundingBoxSize => new Vector3(2f, 1f, 4f);

    // ========================================
    // Ground Detection
    // ========================================

    public GroundCheckResult CheckGroundContact(Vector3[] raycastOffsets, float raycastDistance)
    {
        bool isGrounded = false;
        Vector3 normalSum = Vector3.Zero;
        var hitPoints = new List<Vector3>();
        var hitNormals = new List<Vector3>();

        // Transform rotation to Basis for local-to-world transformation
        var basis = new Matrix3(_rotation);

        foreach (var offset in raycastOffsets)
        {
            // Transform offset from local to world space
            Vector3 worldOffset = TransformVector(basis, offset);
            Vector3 rayOrigin = _position + worldOffset;

            // Raycast downward from origin
            float groundHeight = _terrain.GetHeightAt(rayOrigin.X, rayOrigin.Z);
            float rayEndY = rayOrigin.Y - raycastDistance;

            // Check if ray hits ground (ray end is below ground)
            if (rayEndY <= groundHeight)
            {
                isGrounded = true;
                Vector3 hitPoint = new Vector3(rayOrigin.X, groundHeight, rayOrigin.Z);
                Vector3 normal = _terrain.GetNormalAt(rayOrigin.X, rayOrigin.Z);

                hitPoints.Add(hitPoint);
                hitNormals.Add(normal);
                normalSum += normal;
            }
        }

        if (isGrounded)
        {
            return GroundCheckResult.CreateGrounded(
                normalSum.Normalized(),
                hitPoints.ToArray(),
                hitNormals.ToArray()
            );
        }

        return GroundCheckResult.CreateAirborne();
    }

    // ========================================
    // Collision Resolution and Movement
    // ========================================

    public MoveResult MoveAndResolveCollisions(Vector3 velocity, float delta)
    {
        // Simple kinematic movement with ground clamping
        Vector3 newPosition = _position + velocity * delta;

        // Clamp to ground height
        float groundHeight = _terrain.GetHeightAt(newPosition.X, newPosition.Z);

        int collisionCount = 0;
        Vector3 finalVelocity = velocity;

        // If we're below ground, clamp to ground and zero vertical velocity
        if (newPosition.Y < groundHeight)
        {
            newPosition = new Vector3(newPosition.X, groundHeight, newPosition.Z);
            finalVelocity = new Vector3(finalVelocity.X, 0f, finalVelocity.Z);
            collisionCount = 1; // Ground collision
        }

        _position = newPosition;
        _velocity = finalVelocity;

        return new MoveResult
        {
            FinalPosition = newPosition,
            FinalVelocity = finalVelocity,
            CollisionCount = collisionCount
        };
    }

    // ========================================
    // Collision Queries
    // ========================================

    public CollisionInfo[] GetCollisions()
    {
        // Simple implementation: no collisions in custom simulator
        // Can be extended later to support vehicle-to-vehicle collisions
        return Array.Empty<CollisionInfo>();
    }

    // ========================================
    // Advanced Physics Queries
    // ========================================

    public RaycastHit[] RaycastMultiple(Vector3[] origins, Vector3[] directions, float distance)
    {
        int count = Math.Min(origins.Length, directions.Length);
        var hits = new RaycastHit[count];

        for (int i = 0; i < count; i++)
        {
            var origin = origins[i];
            var direction = directions[i].Normalized();
            var endPoint = origin + direction * distance;

            // Simple raycast against terrain
            // Assumes downward raycast (direction.Y < 0)
            if (direction.Y < 0)
            {
                float groundHeight = _terrain.GetHeightAt(origin.X, origin.Z);

                // Check if ray hits ground
                if (endPoint.Y <= groundHeight && origin.Y >= groundHeight)
                {
                    float hitDistance = origin.Y - groundHeight;
                    Vector3 hitPosition = new Vector3(origin.X, groundHeight, origin.Z);
                    Vector3 hitNormal = _terrain.GetNormalAt(origin.X, origin.Z);

                    hits[i] = RaycastHit.CreateHit(hitPosition, hitNormal, hitDistance);
                }
                else
                {
                    hits[i] = RaycastHit.CreateMiss();
                }
            }
            else
            {
                // Non-downward raycasts not supported (would need 3D terrain mesh)
                hits[i] = RaycastHit.CreateMiss();
            }
        }

        return hits;
    }

    // ========================================
    // Helper Methods
    // ========================================

    /// <summary>
    /// Transform a vector by the basis (matrix-vector multiplication).
    /// Equivalent to Godot's Basis * Vector3 operator.
    /// </summary>
    private Vector3 TransformVector(Matrix3 matrix3, Vector3 vector)
    {
        return new Vector3(
            matrix3.X.X * vector.X + matrix3.Y.X * vector.Y + matrix3.Z.X * vector.Z,
            matrix3.X.Y * vector.X + matrix3.Y.Y * vector.Y + matrix3.Z.Y * vector.Z,
            matrix3.X.Z * vector.X + matrix3.Y.Z * vector.Y + matrix3.Z.Z * vector.Z
        );
    }
}