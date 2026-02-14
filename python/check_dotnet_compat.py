"""
Enhanced diagnostic for pythonnet and .NET runtime compatibility issues.
"""
import sys
from pathlib import Path

# Import path configuration
from path_utils import PathConfig

print("="*60)
print("ProtoCar RL Environment - Enhanced Diagnostic")
print("="*60)

# Check Python version
print(f"\n✓ Python version: {sys.version}")
python_version = sys.version_info
if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 10):
    print(f"⚠️  WARNING: Python {python_version.major}.{python_version.minor} detected.")
    print("   Recommended: Python 3.10 or 3.11 for best pythonnet compatibility")

# Check pythonnet
try:
    import clr
    print("✓ pythonnet imported successfully")

    # Try to get pythonnet version
    try:
        import pythonnet
        print(f"  pythonnet version: {pythonnet.__version__}")
    except:
        print("  pythonnet version: unknown (likely 3.0.3)")

except ImportError as e:
    print(f"✗ pythonnet import failed: {e}")
    print("\nInstall with: pip install pythonnet==3.0.3")
    sys.exit(1)

# Check .NET runtime
print(f"\n🔍 Checking .NET runtime...")
try:
    import subprocess
    result = subprocess.run(['dotnet', '--version'], capture_output=True, text=True)
    dotnet_version = result.stdout.strip()
    print(f"✓ .NET SDK version: {dotnet_version}")

    if dotnet_version.startswith('9.'):
        print("⚠️  WARNING: .NET 9 detected!")
        print("   pythonnet 3.0.3 was designed for .NET 6-8")
        print("   This may cause compatibility issues")
        print("\n   RECOMMENDED SOLUTIONS:")
        print("   1. Install .NET 8 SDK alongside .NET 9")
        print("      Download: https://dotnet.microsoft.com/download/dotnet/8.0")
        print("   2. Set DOTNET_ROLL_FORWARD=LatestMajor environment variable")
        print("   3. Or upgrade pythonnet to latest version:")
        print("      pip install --upgrade pythonnet")

except Exception as e:
    print(f"⚠️  Could not check .NET version: {e}")

# Get DLL path from PathConfig
paths = PathConfig.get_instance()
dll_path = paths.dll_dir

print(f"\n📁 Expected DLL path:")
print(f"   {dll_path}")
print(f"   Exists: {dll_path.exists()}")

# Check if DLLs exist
required_dlls = [
    "CarsProto.RLEnvironment.dll",
    "CarsProto.dll",
    "GodotSharp.dll"
]

print(f"\n📦 Checking required DLLs:")
all_exist = True
for dll_name in required_dlls:
    dll_file = dll_path / dll_name
    exists = dll_file.exists()
    symbol = "✓" if exists else "✗"

    # Get file size if exists
    size_str = ""
    if exists:
        size_kb = dll_file.stat().st_size / 1024
        size_str = f" ({size_kb:.1f} KB)"

    print(f"   {symbol} {dll_name}{size_str}")
    if not exists:
        all_exist = False

if not all_exist:
    print("\n" + "="*60)
    print("⚠️  MISSING DLLs")
    print("="*60)
    print("\nBuild the C# project:")
    print("  dotnet build CarsProto.sln")
    sys.exit(1)

# Try loading assemblies with detailed error reporting
print(f"\n🔧 Attempting to load assemblies...")

try:
    # Add to sys.path
    sys.path.append(str(dll_path))
    print(f"   ✓ Added to sys.path: {dll_path}")

    # Set .NET runtime configuration (helps with .NET 9)
    import os
    os.environ["DOTNET_ROLL_FORWARD"] = "LatestMajor"
    print(f"   ✓ Set DOTNET_ROLL_FORWARD=LatestMajor")

    # Load dependencies in order (Godot first)
    print(f"\n   Loading GodotSharp.dll...")
    clr.AddReference(str(dll_path / "GodotSharp.dll"))
    print(f"   ✓ Loaded GodotSharp.dll")

    print(f"\n   Loading CarsProto.dll...")
    clr.AddReference(str(dll_path / "CarsProto.dll"))
    print(f"   ✓ Loaded CarsProto.dll")

    print(f"\n   Loading CarsProto.RLEnvironment.dll...")
    clr.AddReference(str(dll_path / "CarsProto.RLEnvironment.dll"))
    print(f"   ✓ Loaded CarsProto.RLEnvironment.dll")

    # Try importing C# namespace
    print(f"\n   Importing VehicleGymEnv from CarsProto.RLEnvironment...")
    try:
        from CarsProto.RLEnvironment import VehicleGymEnv
        print(f"   ✓ Imported VehicleGymEnv successfully")
    except ImportError as import_err:
        print(f"   ✗ Import failed: {import_err}")
        print("\n   Trying to list available namespaces...")

        # Try to inspect what's in the assembly
        try:
            import System
            from System.Reflection import Assembly

            rl_assembly_path = str(dll_path / "CarsProto.RLEnvironment.dll")
            assembly = Assembly.LoadFrom(rl_assembly_path)

            print(f"\n   Types in CarsProto.RLEnvironment.dll:")
            for type_info in assembly.GetTypes():
                print(f"     - {type_info.Namespace}.{type_info.Name}")

        except Exception as inspect_err:
            print(f"   Could not inspect assembly: {inspect_err}")

        raise

    # Try creating environment
    print(f"\n🚀 Testing environment creation...")
    env = VehicleGymEnv(seed=42, maxSteps=100)
    print(f"   ✓ Created VehicleGymEnv instance")

    # Get sizes
    obs_size = env.GetObservationSize()
    action_size = env.GetActionSize()
    print(f"   ✓ Observation size: {obs_size}")
    print(f"   ✓ Action size: {action_size}")

    print("\n" + "="*60)
    print("✅ ALL CHECKS PASSED!")
    print("="*60)
    print("\nYou can now run:")
    print("  python vehicle_env.py")
    print("  python train.py --timesteps 200000")

except Exception as e:
    print(f"\n" + "="*60)
    print("❌ ASSEMBLY LOADING FAILED")
    print("="*60)
    print(f"\nError: {e}")
    print(f"Error type: {type(e).__name__}")

    print("\n📋 Troubleshooting steps:")

    # Check for .NET 9 specific issue
    try:
        result = subprocess.run(['dotnet', '--version'], capture_output=True, text=True)
        if result.stdout.startswith('9.'):
            print("\n⚠️  .NET 9 COMPATIBILITY ISSUE DETECTED")
            print("\nSOLUTION 1: Install .NET 8 SDK (Recommended)")
            print("  1. Download .NET 8 SDK: https://dotnet.microsoft.com/download/dotnet/8.0")
            print("  2. Install it (it can coexist with .NET 9)")
            print("  3. Rebuild project: dotnet build CarsProto.sln")
            print("  4. Run this diagnostic again")

            print("\nSOLUTION 2: Upgrade pythonnet")
            print("  pip uninstall pythonnet")
            print("  pip install --upgrade pythonnet")

            print("\nSOLUTION 3: Set environment variable before running")
            print("  Windows: set DOTNET_ROLL_FORWARD=LatestMajor")
            print("  Linux/Mac: export DOTNET_ROLL_FORWARD=LatestMajor")
    except:
        pass

    print("\n1. Ensure C# project is built:")
    print("   dotnet build CarsProto.sln")
    print("\n2. Check Python version (need 3.10 or 3.11):")
    print(f"   Current: Python {sys.version_info.major}.{sys.version_info.minor}")
    print("\n3. Reinstall pythonnet:")
    print("   pip uninstall pythonnet")
    print("   pip install pythonnet==3.0.3")

    import traceback
    print("\n🔍 Full traceback:")
    traceback.print_exc()

    sys.exit(1)
