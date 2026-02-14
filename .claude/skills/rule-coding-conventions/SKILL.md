---
name: coding-conventions
description: Use when writing new C# code. Provides ProtoCar-specific naming patterns and quick reference to project structure.
---

# Coding Conventions - ProtoCar Quick Reference

## When to Use

**Use this skill when:**
- Writing new C# classes/structs/interfaces
- Choosing names for new components
- Need quick project reference (assembly name, framework, etc.)
- Determining file naming/location patterns

**Don't use when:**
- Creating events → Use `event-service` skill
- Working with configs → Use `configs` skill
- Adding services → Use `event-service` skill
- Adding logging → Use `ilogger` skill
- Determining module locations → Use `module-architecture` skill
- Writing tests → Use `nunit-test-writer` agent

## Quick Project Reference

| Property | Value |
|----------|-------|
| **Project** | ProtoCar |
| **Assembly** | CarsProto |
| **Framework** | .NET 8.0 |
| **Engine** | Godot 4.5 |
| **Language** | C# 12 |
| **Solution** | CarsProto.sln |
| **Test Project** | CarsProto.Tests.csproj |

## Core Principles

1. **Self-documenting code** - Minimal comments, clear naming
2. **Modular event-driven architecture** - See `event-service` skill
3. **Type safety** - Structs for events, interfaces for contracts
4. **Godot 4.5 C# patterns** - EventNode base classes, res:// paths

## ProtoCar-Specific Naming Patterns

| Type | Pattern | Example |
|------|---------|---------|
| **Events** | `[Entity][Action]Event` | `VehicleCollisionEvent`, `PlayerHealthChangedEvent`, `EnemyDefeatedEvent` |
| **Config Classes** | `[Entity]ConfigData` | `VehicleConfigData`, `WeaponConfigData`, `EnemyConfigData` |
| **Services** | `[Entity]Service` or `[Purpose]System` | `ConfigService`, `XpSystem`, `BattleSystem` |
| **Repositories** | `[Entity]Repository` | `WeaponRepository`, `VehicleRepository` |
| **Interfaces** | `I[Descriptive]` | `IConfigService`, `IGameEvent`, `IUpdateable` |

**Event naming rules:**
- Be specific, not generic: `VehicleCollisionEvent` ✅, not `CollisionEvent` ❌
- Include entity and action: `PlayerHealthChangedEvent` ✅, not `ChangedEvent` ❌

## File & Location Rules

### File Naming
- **File name = Class name**: `VehicleConfigData.cs` contains class `VehicleConfigData`
- **One primary class per file** (nested types allowed)
- **Tests**: `[ClassName]Tests.cs` (e.g., `EventBusTests.cs`)

### Private Fields
- Use `_camelCase` with underscore prefix
```csharp
private readonly ILogger _logger;
private float _cachedSpeed;
```

### Directory Structure
```
Modules/[Module]/
├── Interfaces/     # Module interfaces (I*)
├── Events/         # Event definitions (*Events.cs)
├── Config/         # Config data classes (*ConfigData.cs)
├── Components/     # Node-based components
└── Systems/        # Pure C# systems
```

**For detailed location rules**, invoke `module-architecture` skill.

## Godot-Specific Patterns

### EventNode Base Classes

Choose base class based on Godot node type:

| Base Class | Godot Type | Use For |
|------------|------------|---------|
| `EventNode` | Node | 2D nodes |
| `EventNode3D` | Node3D | 3D nodes |
| `EventControl` | Control | UI controls |
| `EventCanvasLayer` | CanvasLayer | Canvas layers |

**Pattern:**
```csharp
using Godot;
using CarsProto.Modules.Core.Events.System;

public partial class HealthBarUI : EventControl
{
    [Export] private ProgressBar _healthBar;

    public override void _Ready()
    {
        base._Ready(); // REQUIRED - initialize EventControl
        SubscribeEvent<PlayerHealthChangedEvent>(OnHealthChanged);
    }

    private void OnHealthChanged(PlayerHealthChangedEvent evt)
    {
        _healthBar.Value = evt.CurrentHealth / evt.MaxHealth;
    }
}
```

### Scene Paths
- Use `res://` prefix for all Godot resource paths
- Format: `res://[relative/path/to/file.tscn]`

```csharp
// Scene paths
var scene = GD.Load<PackedScene>("res://scenes/Vehicles/SportsCar.tscn");

// Resource paths in config
public string GetScenePath() => $"res://scenes/Vehicles/{VehicleName}.tscn";
```

## Namespace Convention

**Rule**: Namespaces match directory structure

**Pattern**: `CarsProto.Modules.[Module].[SubFolder]`

```csharp
// Modules/Core/Events/System/EventBus.cs
namespace CarsProto.Modules.Core.Events.System;

// Modules/Vehicles/Config/VehicleConfigData.cs
namespace CarsProto.Modules.Vehicles.Config;

// CarsProto.Tests/Core/Events/EventBusTests.cs
namespace CarsProto.Tests.Core.Events;
```

**Use file-scoped namespaces** (C# 10+):
```csharp
namespace CarsProto.Modules.Vehicles.Events; // Semicolon, no braces

public readonly struct VehicleCollisionEvent : IGameEvent { }
```

## Critical Rules

1. **File name = Class name** - No exceptions
2. **Private fields use `_camelCase`** - Underscore prefix required
3. **Namespaces match directory structure** - `CarsProto.Modules.[Module].[SubFolder]`
4. **One primary class per file** - Nested types allowed
5. **Event base classes: call `base._Ready()`** - Required for EventNode initialization
6. **Scene paths use `res://`** - Godot resource system prefix
7. **Minimal comments** - Code should be self-documenting

## Common Mistakes

| Mistake | Correct |
|---------|---------|
| `CollisionEvent` (too generic) | `VehicleCollisionEvent` (specific entity) |
| `ChangedEvent` (too vague) | `PlayerHealthChangedEvent` (specific property) |
| `HealthBar.cs` for EventControl | `HealthBarUI.cs` (descriptive suffix) |
| `private ILogger logger;` | `private readonly ILogger _logger;` (underscore prefix) |
| `res://scenes/vehicle.tscn` | `res://scenes/Vehicles/SportsCar.tscn` (organized) |
| `namespace CarsProto.Vehicles { }` | `namespace CarsProto.Modules.Vehicles;` (file-scoped) |
| Forgetting `base._Ready()` in EventNode | Always call `base._Ready()` first |

## Related Skills

For detailed patterns, use these skills:

| Task | Skill |
|------|-------|
| Creating events or services | `event-service` |
| Working with CSV configs | `configs` |
| Adding logging to classes | `ilogger` |
| Finding module locations | `module-architecture` |
| Writing NUnit tests | Use `nunit-test-writer` agent |

---

**Remember**: This skill covers only ProtoCar-specific patterns. Standard C# conventions (PascalCase, camelCase, etc.) are assumed knowledge. For detailed event/service/config patterns, use the specialized skills listed above.
