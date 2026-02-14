---
name: ilogger
description: Use when creating classes, services, tests, or repositories that need logging. Ensures proper logger implementation selection (GodotLogger/ConsoleLogger/NullLogger/TestLogger) based on context.
---

# ILogger - Logging Abstraction

## When to Use

**Use ILogger when:**
- Registering logger in ServiceContainer at startup
- Creating services that need logging
- Creating repositories (CsvConfigRepository subclasses)
- Resolving logger from ServiceContainer in modules
- Writing tests that verify log output

**Don't use when:**
- Simple data structures → No logging needed
- Event structs → Events don't log
- Already have logger from base class → Use inherited logger

## Quick Reference

**Location**: `Infrastructure/Logging/ILogger.cs` (no Godot dependencies)

**Implementations**:
- `GodotLogger.Instance` - Production (GD.Print/GD.PrintErr) - `Modules/Core/Logging/` (Godot)
- `ConsoleLogger.Instance` - Test output (Console.WriteLine) - `Infrastructure/Logging/`
- `NullLogger.Instance` - Silent tests (no output) - `Infrastructure/Logging/`
- `TestLogger` - Test verification (captures logs) - `CarsProto.Tests/Core/Config/`

## Pattern 1: ServiceContainer Registration

```csharp
// GameRoot - Register logger at startup
_serviceContainer.RegisterSingleton<ILogger>(GodotLogger.Instance);

// Module - Resolve logger for module services
var logger = (container as ServiceContainer)?.Resolve<ILogger>() ?? GodotLogger.Instance;

// Service - Resolve logger in Initialize()
public void Initialize(ServiceContainer container)
{
    var logger = container.Resolve<ILogger>();
}

// Tests - Inject test logger
_container.RegisterSingleton<ILogger>(NullLogger.Instance);
```

## Pattern 2: Service with Logger Constructor

```csharp
public class CombatService
{
    private readonly ILogger _logger;

    public CombatService(ILogger logger = null)
    {
        _logger = logger ?? GodotLogger.Instance;
    }

    public void ProcessCombat()
    {
        _logger.Log("Combat initiated");
    }
}
```

## Pattern 3: Repository with Logger

```csharp
public class WeaponRepository : CsvConfigRepository<string, WeaponData>
{
    public WeaponRepository(
        string basePath,
        IFileAccess fileAccess = null,
        ILogger logger = null)
        : base(basePath, fileAccess: fileAccess, logger: logger)
    {
    }
}
```

## Pattern 4: Test Scenarios

```csharp
// Silent test (no output)
[Test]
public void TestWeaponLoading()
{
    var repo = new WeaponRepository(path, mockFile, NullLogger.Instance);
    Assert.That(repo.GetById("sword"), Is.Not.Null);
}

// Debug test (console output)
[Test]
public void DebugLoading()
{
    var service = new ConfigService(ConsoleLogger.Instance, factory);
    service.LoadAll(); // Outputs to console
}

// Verify logging
[Test]
public void ValidateLogsError()
{
    var logger = new TestLogger();
    var repo = new VehicleRepository(invalidPath, mockFile, logger);
    repo.LoadConfigs();

    Assert.That(logger.ErrorLogs, Has.Count.EqualTo(1));
    Assert.That(logger.ErrorLogs[0], Does.Contain("Failed"));
}
```

## Critical Rules

1. **ServiceContainer Registration**: Register logger at GameRoot startup
   ```csharp
   _serviceContainer.RegisterSingleton<ILogger>(GodotLogger.Instance);
   ```

2. **Module Resolution**: Resolve from container with fallback
   ```csharp
   var logger = container.Resolve<ILogger>() ?? GodotLogger.Instance;
   ```

3. **Constructor Defaults**: Use `?? GodotLogger.Instance` in production code
   ```csharp
   _logger = logger ?? GodotLogger.Instance;
   ```

4. **Logger Selection**:
   - Production: `GodotLogger.Instance`
   - Test (silent): `NullLogger.Instance`
   - Test (debug): `ConsoleLogger.Instance`
   - Test (verify): `new TestLogger()`

5. **Parameter Position**: Logger always last, always optional
   ```csharp
   public MyClass(string path, IFileAccess file = null, ILogger logger = null)
   ```

6. **TestLogger**: Create new instance per test, use `.Clear()` between assertions

## Common Mistakes

| ❌ Wrong | ✅ Correct |
|---------|-----------|
| `Console.WriteLine("msg")` | `_logger.Log("msg")` |
| `public Service(ILogger logger)` | `ILogger logger = null` |
| `_logger = logger;` | `_logger = logger ?? GodotLogger.Instance;` |
| Using GodotLogger in tests | `NullLogger.Instance` or `ConsoleLogger.Instance` |
| `new NullLogger()` | `NullLogger.Instance` (singleton) |
| Forgetting container registration | Register at GameRoot startup |

## Checklist

- ✅ Register logger in ServiceContainer at startup
- ✅ Add `ILogger logger = null` parameter (last position)
- ✅ Store: `private readonly ILogger _logger`
- ✅ Initialize: `_logger = logger ?? GodotLogger.Instance`
- ✅ Tests: inject `NullLogger.Instance` or `new TestLogger()`

## Related Files

- `Infrastructure/Logging/ILogger.cs` - Interface and base implementations (no Godot)
- `Modules/Core/Logging/GodotLogger.cs` - Godot-specific logger (uses GD.Print)
- `CarsProto.Tests/Core/Config/TestLogger.cs` - Test-specific logger with verification
- `Infrastructure/Config/CsvConfigRepository.cs` - Example: Repository with logger
- `Infrastructure/Config/ConfigService.cs` - Example: Service with logger
- `Modules/Core/CLAUDE.md` - Core module quick reference
