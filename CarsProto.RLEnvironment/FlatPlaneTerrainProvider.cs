using CarsProto.Infrastructure.Math;
using CarsProto.Shared.Interfaces;

namespace CarsProto.RLEnvironment;

/// <summary>
/// Simple flat plane terrain provider for fast, deterministic simulation.
///
/// Use Cases:
/// - RL training on simple terrain
/// - Unit testing vehicle physics
/// - Headless simulation without Godot scenes
///
/// Performance:
/// - O(1) height queries (constant-time)
/// - Zero memory allocation per query
/// - Deterministic (same input = same output)
/// </summary>
public class FlatPlaneTerrainProvider : ITerrainProvider
{
    private readonly float _height;

    /// <summary>
    /// Constructor: Create a flat plane at the specified height.
    /// </summary>
    /// <param name="height">Y-coordinate of the plane (default: 0)</param>
    public FlatPlaneTerrainProvider(float height = 0f)
    {
        _height = height;
    }

    /// <summary>
    /// Get terrain height - always returns constant height.
    /// </summary>
    public float GetHeightAt(float x, float z)
    {
        return _height;
    }

    /// <summary>
    /// Get terrain normal - always returns Vector3.Up (0, 1, 0).
    /// </summary>
    public Vector3 GetNormalAt(float x, float z)
    {
        return Vector3.Up;
    }
}