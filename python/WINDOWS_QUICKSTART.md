# Quick Start Guide for Windows Users with .NET 9

If you're experiencing issues with pythonnet and .NET 9, use the launcher scripts.

## Option 1: Use the Batch Script (Recommended)

```cmd
cd RLTraining\python
run_python.bat check_dotnet_compat.py
run_python.bat vehicle_env.py
run_python.bat train.py --timesteps 200000
```

## Option 2: Use PowerShell Script

```powershell
cd RLTraining\python
.\run_python.ps1 check_dotnet_compat.py
.\run_python.ps1 vehicle_env.py
.\run_python.ps1 train.py --timesteps 200000
```

## Option 3: Set Environment Variables Manually

**Command Prompt:**
```cmd
set DOTNET_ROLL_FORWARD=Major
set DOTNET_MULTILEVEL_LOOKUP=0
python vehicle_env.py
```

**PowerShell:**
```powershell
$env:DOTNET_ROLL_FORWARD="Major"
$env:DOTNET_MULTILEVEL_LOOKUP="0"
python vehicle_env.py
```

## What These Scripts Do

The launcher scripts set environment variables that force pythonnet to use .NET 8 instead of .NET 9:
- `DOTNET_ROLL_FORWARD=Major` - Allow using .NET 8 for net8.0 assemblies
- `DOTNET_MULTILEVEL_LOOKUP=0` - Don't search for newer runtimes

## Still Not Working?

Try upgrading pythonnet to a version with better .NET 9 support:

```cmd
pip uninstall pythonnet
pip install pythonnet --upgrade
```

Latest pythonnet versions (3.0.4+) have better .NET 9 compatibility.
