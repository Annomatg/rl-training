using System;
using CarsProto.Infrastructure.Math;
using CarsProto.Vehicle.Interfaces;

namespace CarsProto.RLEnvironment;

/// <summary>
/// Simple kinematic vehicle simulator for fast RL training.
/// Uses basic physics without drift, boost, or suspension.
/// </summary>
public class SimpleVehicleSimulator : IVehicleSimulator
{
    private const float MAX_SPEED = 25f;
    private const float ACCELERATION = 15f;
    private const float FRICTION = 8f;
    private const float TURN_SPEED = 3f;
    private const float GRAVITY = 20f;

    private readonly CustomPhysicsSimulator _physics;
    private float _targetRotationY;

    public SimpleVehicleSimulator(CustomPhysicsSimulator physics)
    {
        _physics = physics ?? throw new ArgumentNullException(nameof(physics));
    }

    public void Reset(Vector3 position, Quaternion rotation)
    {
        _physics.Position = position;
        _physics.Rotation = rotation;
        _physics.Velocity = Vector3.Zero;
        _targetRotationY = rotation.GetEulerY();
    }

    public void Step(VehicleInput input, float delta)
    {
        // Update steering
        float currentSpeed = _physics.Velocity.Length();
        float speedFactor = Math.Clamp(currentSpeed / 5f, 0.2f, 1f);
        _targetRotationY += input.Steer * TURN_SPEED * speedFactor * delta;

        // Update rotation
        _physics.Rotation = new Quaternion(Vector3.Up, _targetRotationY);

        // Calculate forward direction
        var basis = new Matrix3(_physics.Rotation);
        Vector3 forward = new Vector3(-basis.Z.X, -basis.Z.Y, -basis.Z.Z); // -Z is forward

        // Apply throttle
        Vector3 velocity = _physics.Velocity;
        if (Math.Abs(input.Throttle) > 0.01f)
        {
            velocity += forward * ACCELERATION * input.Throttle * delta;
        }
        else
        {
            // Apply friction
            float frictionMagnitude = FRICTION * delta;
            if (velocity.Length() > frictionMagnitude)
            {
                velocity -= velocity.Normalized() * frictionMagnitude;
            }
            else
            {
                velocity = Vector3.Zero;
            }
        }

        // Driving forward?
        bool isDrivingForward = velocity.Dot(forward) > 0.99f;

        // Half speed for driving backwards
        float maxSpeed = isDrivingForward ? MAX_SPEED : MAX_SPEED * 0.5f;

        // Clamp to max speed
        if (velocity.Length() > maxSpeed)
        {
            velocity = velocity.Normalized() * maxSpeed;
        }

        // Apply gravity if not grounded
        if (_physics.Position.Y > 0.1f)
        {
            velocity = new Vector3(velocity.X, velocity.Y - GRAVITY * delta, velocity.Z);
        }

        // Move and resolve collisions
        _physics.MoveAndResolveCollisions(velocity, delta);
    }

    public Vector3 Position => _physics.Position;
    public Quaternion Rotation => _physics.Rotation;
    public Vector3 Velocity => _physics.Velocity;
    public float Speed => _physics.Velocity.Length();
}