using CarsProto.Enemies.Interfaces;
using CarsProto.Infrastructure.Math;

namespace CarsProto.RLEnvironment;

/// <summary>
/// Simple target provider for RL training environment.
/// Returns vehicle position and velocity as target for enemy behaviors.
/// </summary>
public class SimpleTargetProvider : ITargetProvider
{
    private readonly IVehicleSimulator _vehicleSimulator;

    public SimpleTargetProvider(IVehicleSimulator vehicleSimulator)
    {
        _vehicleSimulator = vehicleSimulator;
    }

    public Vector3 Position => _vehicleSimulator.Position;

    public Vector3 Velocity => _vehicleSimulator.Velocity;
}
