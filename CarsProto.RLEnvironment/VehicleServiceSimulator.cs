using System;
using CarsProto.Infrastructure.DI;
using CarsProto.Infrastructure.Events;
using CarsProto.Infrastructure.Lifecycle;
using CarsProto.Infrastructure.Logging;
using CarsProto.Infrastructure.Math;
using CarsProto.Vehicle.Builders;
using CarsProto.Vehicle.Config;
using CarsProto.Vehicle.Interfaces;
using CarsProto.Vehicle.Services;

namespace CarsProto.RLEnvironment;

/// <summary>
/// Vehicle simulator using full VehicleService with drift, boost, and suspension.
/// Provides accurate physics matching production gameplay.
/// Uses the pure C# VehicleServiceBuilder for configuration.
/// </summary>
public class VehicleServiceSimulator : IVehicleSimulator
{
    private readonly ServiceContainer _container;
    private readonly RLInputProvider _inputProvider;
    private readonly IPhysicsSimulator _physics;
    private readonly TickTimer _tickTimer;
    private readonly VehicleService _vehicleService;
    private ulong _currentTick = 0;

    public VehicleServiceSimulator(IPhysicsSimulator physics, ILogger logger, VehicleConfigData config)
    {
        _physics = physics ?? throw new ArgumentNullException(nameof(physics));
        _inputProvider = new RLInputProvider();

        // Create minimal service container for VehicleService
        _container = new ServiceContainer(logger);
        var eventBus = EventBus.Instance;
        eventBus.SetLogger(logger ?? ConsoleLogger.Instance);
        _container.RegisterSingleton(eventBus);

        // Use the pure C# VehicleServiceBuilder to create and configure the service
        var builder = new VehicleServiceBuilder(_inputProvider, physics, null, logger ?? ConsoleLogger.Instance);

        // Apply config if provided
        if (config != null)
        {
            builder.WithConfig(config);
        }

        _vehicleService = builder.Build() ?? throw new InvalidOperationException();

        if (_vehicleService == null)
        {
            throw new InvalidOperationException("Failed to build VehicleService");
        }

        // Initialize VehicleService
        _vehicleService.Initialize(_container);

        // Initialize tick timer for deterministic logic updates (60 FPS)
        _tickTimer = new TickTimer(1, autostart: true);
        _tickTimer.Timeout += (targetTick) =>
        {
            _currentTick++;
            _vehicleService.Tick(_currentTick);
        };
    }

    public void Reset(Vector3 position, Quaternion rotation)
    {
        _physics.Position = position;
        _physics.Rotation = rotation;
        _physics.Velocity = Vector3.Zero;

        // Reset tick timer and counter to ensure deterministic resets for ML training
        _currentTick = 0;
        _tickTimer.Reset();
        _tickTimer.Start();
    }

    public void Step(VehicleInput input, float delta)
    {
        // Set input for this step
        _inputProvider.SetInput(input);

        // Tick timer for deterministic logic updates (boost, timers, etc.)
        // Accumulates delta and fires Tick() at exact 60 FPS intervals
        _tickTimer.Tick(delta);

        // Execute VehicleService physics update
        _vehicleService.FixedUpdate(delta);
    }

    public Vector3 Position => _physics.Position;
    public Quaternion Rotation => _physics.Rotation;
    public Vector3 Velocity => _physics.Velocity;
    public float Speed => _physics.Velocity.Length();
}