"""
Diagnostic script to check if C# DLLs are available and properly loadable.
Run this before trying to use vehicle_env.py
"""
import sys
from pathlib import Path

# Import path configuration
from path_utils import PathConfig

print("="*60)
print("ProtoCar RL Environment - DLL Diagnostic")
print("="*60)

# Check Python version
print(f"\n✓ Python version: {sys.version}")

# Check pythonnet
try:
    import clr
    print("✓ pythonnet imported successfully")
except ImportError as e:
    print(f"✗ pythonnet import failed: {e}")
    print("\nInstall with: pip install pythonnet==3.0.3")
    sys.exit(1)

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
    print(f"   {symbol} {dll_name}: {dll_file}")
    if not exists:
        all_exist = False

if not all_exist:
    print("\n" + "="*60)
    print("⚠️  MISSING DLLs - Please build the C# project first:")
    print("="*60)
    print("\nFrom repository root, run:")
    print("  dotnet build CarsProto.sln")
    print("\nOr from Windows:")
    print("  dotnet build")
    print("\nThis will create the required DLLs in:")
    print(f"  {dll_path}")
    sys.exit(1)

# Try loading assemblies
print(f"\n🔧 Attempting to load assemblies...")

try:
    # Add to sys.path
    sys.path.append(str(dll_path))
    print(f"   ✓ Added to sys.path: {dll_path}")

    # Load dependencies in order (Godot first)
    clr.AddReference(str(dll_path / "GodotSharp.dll"))
    print(f"   ✓ Loaded GodotSharp.dll")

    clr.AddReference(str(dll_path / "CarsProto.dll"))
    print(f"   ✓ Loaded CarsProto.dll")

    clr.AddReference(str(dll_path / "CarsProto.RLEnvironment.dll"))
    print(f"   ✓ Loaded CarsProto.RLEnvironment.dll")

    # Try importing C# namespace
    from CarsProto.RLEnvironment import VehicleGymEnv
    print(f"   ✓ Imported VehicleGymEnv successfully")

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
    print("1. Ensure C# project is built:")
    print("   dotnet build CarsProto.sln")
    print("\n2. Check that you're using Python 3.10+:")
    print(f"   Current: Python {sys.version_info.major}.{sys.version_info.minor}")
    print("\n3. Reinstall pythonnet:")
    print("   pip uninstall pythonnet")
    print("   pip install pythonnet==3.0.3")
    print("\n4. On Windows, ensure .NET 8.0 SDK is installed:")
    print("   dotnet --version")

    import traceback
    print("\n🔍 Full traceback:")
    traceback.print_exc()

    sys.exit(1)
