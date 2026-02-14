using System;
using CarsProto.Vehicle.Interfaces;

namespace CarsProto.RLEnvironment;

/// <summary>
/// Interprets RL action vectors into vehicle control commands.
/// Phase 1: Simplified - only throttle (0) and steer (1) actions.
/// </summary>
public class ActionInterpreter
{
    /// <summary>
    /// Action space size for Phase 1.
    /// 2 actions: [throttle, steer]
    /// </summary>
    public const int ACTION_SIZE = 2;

    /// <summary>
    /// Convert RL action vector to vehicle control input.
    /// Phase 1 action space:
    /// - action[0] = Throttle: [-1, 1] where -1=reverse, 0=coast, 1=forward
    /// - action[1] = Steer: [-1, 1] where -1=right, 0=straight, 1=left
    /// </summary>
    /// <param name="action">Action array from RL model (size 2)</param>
    /// <returns>Vehicle control input (throttle, steer)</returns>
    public VehicleInput Interpret(float[] action)
    {
        if (action.Length != ACTION_SIZE)
        {
            throw new ArgumentException(
                $"Action array must have {ACTION_SIZE} elements, got {action.Length}");
        }

        return new VehicleInput
        {
            Throttle = Math.Clamp(action[0], -1f, 1f),
            Steer = Math.Clamp(action[1], -1f, 1f)
        };
    }

    /// <summary>
    /// Get action size (for validation and testing).
    /// </summary>
    public int GetActionSize() => ACTION_SIZE;
}