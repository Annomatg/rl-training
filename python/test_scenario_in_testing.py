"""
Test that scenario_level is correctly passed through to the testing phase

This test verifies the fix for the bug where experiments were trained with
one scenario but tested with the default scenario, leading to inaccurate
success rates.
"""

import re


def test_run_experiment_code_analysis():
    """
    Analyze run_experiment.py source code to verify scenario_level
    is passed to the test command.

    This is a critical safeguard against regression of the bug where
    experiments were tested with wrong scenario_level.
    """
    print("="*80)
    print("CODE ANALYSIS: SCENARIO_LEVEL IN TEST COMMAND".center(80))
    print("="*80)

    # Read run_experiment.py
    with open('run_experiment.py', 'r') as f:
        code = f.read()

    all_passed = True

    # Test 1: Check that test_cmd includes scenario-level flag
    print("\n[TEST 1] Checking if test command construction includes scenario-level")

    # Look for the test_cmd construction
    test_cmd_pattern = r"test_cmd = f'.*train\.py --test.*'"
    match = re.search(test_cmd_pattern, code)

    if not match:
        print("  [FAIL] Could not find test_cmd construction")
        all_passed = False
    else:
        print("  [PASS] Found test_cmd construction")

    # Test 2: Check that scenario_level is conditionally added
    print("\n[TEST 2] Checking if scenario_level is conditionally added to test command")

    # Look for: if scenario_level is not None: test_cmd += f' --scenario-level {scenario_level}'
    scenario_add_pattern = r"if scenario_level is not None:.*test_cmd \+= f?['\"].*--scenario-level.*scenario_level"
    match = re.search(scenario_add_pattern, code, re.DOTALL | re.MULTILINE)

    if not match:
        print("  [FAIL] scenario_level is NOT being added to test command")
        print("  [CRITICAL] This means tests will use wrong scenario!")
        all_passed = False
    else:
        print("  [PASS] Found scenario_level being added to test command")
        print(f"  Code snippet: {match.group(0)[:100]}...")

    # Test 3: Check that run_experiment function accepts scenario_level parameter
    print("\n[TEST 3] Checking if run_experiment() function accepts scenario_level")

    func_sig_pattern = r"def run_experiment\([^)]*scenario_level"
    match = re.search(func_sig_pattern, code)

    if not match:
        print("  [FAIL] run_experiment() does not accept scenario_level parameter")
        all_passed = False
    else:
        print("  [PASS] run_experiment() accepts scenario_level parameter")

    return all_passed


def test_train_py_code_analysis():
    """
    Analyze train.py source code to verify test_trained_model
    accepts and uses scenario_level parameter.
    """
    print("\n" + "="*80)
    print("CODE ANALYSIS: SCENARIO_LEVEL IN test_trained_model()".center(80))
    print("="*80)

    # Read train.py
    with open('train.py', 'r') as f:
        code = f.read()

    all_passed = True

    # Test 1: Check that test_trained_model accepts scenario_level
    print("\n[TEST 1] Checking if test_trained_model() accepts scenario_level parameter")

    func_sig_pattern = r"def test_trained_model\([^)]*scenario_level"
    match = re.search(func_sig_pattern, code)

    if not match:
        print("  [FAIL] test_trained_model() does not accept scenario_level")
        all_passed = False
    else:
        print("  [PASS] test_trained_model() accepts scenario_level parameter")

    # Test 2: Check that scenario_level is passed to ProtoCarsVehicleEnv
    print("\n[TEST 2] Checking if scenario_level is passed to environment")

    env_pattern = r"ProtoCarsVehicleEnv\([^)]*scenario_level=scenario_level"
    match = re.search(env_pattern, code)

    if not match:
        print("  [FAIL] scenario_level is NOT passed to ProtoCarsVehicleEnv")
        print("  [CRITICAL] This means test will use wrong scenario!")
        all_passed = False
    else:
        print("  [PASS] scenario_level is passed to ProtoCarsVehicleEnv")

    # Test 3: Check that main() passes scenario_level to test_trained_model
    print("\n[TEST 3] Checking if main() passes scenario_level to test_trained_model")

    main_test_pattern = r"test_trained_model\([^)]*scenario_level=args\.scenario_level"
    match = re.search(main_test_pattern, code)

    if not match:
        print("  [FAIL] main() does not pass scenario_level to test_trained_model")
        all_passed = False
    else:
        print("  [PASS] main() passes scenario_level to test_trained_model")

    return all_passed


def main():
    """Run all code analysis tests"""
    print("\n" + "="*80)
    print("SCENARIO_LEVEL TEST PHASE VERIFICATION SUITE".center(80))
    print("="*80)
    print("\nThis test verifies the fix for the critical bug where")
    print("experiments were trained with one scenario but tested with another.")
    print()

    try:
        test1_passed = test_run_experiment_code_analysis()
        test2_passed = test_train_py_code_analysis()

        print("\n" + "="*80)
        if test1_passed and test2_passed:
            print("ALL TESTS PASSED".center(80))
            print("="*80)
            print("\n[OK] scenario_level is correctly passed through testing phase!")
            print("[OK] Experiments will be tested with the correct scenario!")
            return 0
        else:
            print("TESTS FAILED".center(80))
            print("="*80)
            print("\n[ERROR] scenario_level is NOT being passed correctly!")
            print("[ERROR] This will cause inaccurate success rates!")
            return 1

    except Exception as e:
        print(f"\n[ERROR] Test suite error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
