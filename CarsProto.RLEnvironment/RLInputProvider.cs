using CarsProto.Vehicle.Interfaces;

namespace CarsProto.RLEnvironment;

/// <summary>
/// Input provider for RL training that uses action interpreter output.
/// Bridges RL actions to VehicleService's IInputProvider interface.
/// </summary>
public class RLInputProvider : IInputProvider
{
    private VehicleInput _currentInput;

    /// <summary>
    /// Set the current input from action interpreter.
    /// </summary>
    public void SetInput(VehicleInput input)
    {
        _currentInput = input;
    }

    /// <summary>
    /// Read current input (called by VehicleService).
    /// </summary>
    public VehicleInput ReadInput(float currentSpeed)
    {
        return _currentInput;
    }
}
