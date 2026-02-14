"""
Unit tests for learning_rate_schedule function in train.py

Tests cover:
- Linear interpolation at boundaries (start, midpoint, end)
- Clamping after decay_steps
- Continuation across sessions (already_trained_steps offset)
- Various parameter combinations
"""
import sys
from pathlib import Path

# Add parent directory to path so we can import train
sys.path.insert(0, str(Path(__file__).parent))

from train import create_learning_rate_schedule


class TestLearningRateSchedule:
    """Test suite for create_learning_rate_schedule function"""

    def test_initial_value_at_start(self):
        """Test that schedule returns initial value at start of training (progress_remaining=1.0)"""
        schedule = create_learning_rate_schedule(
            initial=3e-4,
            final=1e-5,
            decay_steps=1000000,
            total_timesteps=200000,
            already_trained_steps=0
        )
        # At start: progress_remaining=1.0, so current_step_in_session=0, total_current_step=0
        lr = schedule(progress_remaining=1.0)
        assert abs(lr - 3e-4) < 1e-10, f"Expected 3e-4, got {lr}"
        print("[OK] Initial value at start correct")

    def test_final_value_after_decay_steps(self):
        """Test that schedule returns final value after decay_steps"""
        schedule = create_learning_rate_schedule(
            initial=3e-4,
            final=1e-5,
            decay_steps=1000000,
            total_timesteps=2000000,
            already_trained_steps=0
        )
        # At step >= decay_steps: schedule should return final value
        # To reach step 1000000 in a 2M step session: (1.0 - progress_remaining) * 2000000 = 1000000
        # So progress_remaining = 0.5
        lr = schedule(progress_remaining=0.5)
        assert abs(lr - 1e-5) < 1e-10, f"Expected 1e-5, got {lr}"
        print("[OK] Final value after decay_steps correct")

    def test_final_value_well_beyond_decay_steps(self):
        """Test that schedule stays at final value well beyond decay_steps"""
        schedule = create_learning_rate_schedule(
            initial=3e-4,
            final=1e-5,
            decay_steps=1000000,
            total_timesteps=3000000,
            already_trained_steps=0
        )
        # At end of session: progress_remaining=0.0, so total_current_step = 3000000 >> decay_steps
        lr = schedule(progress_remaining=0.0)
        assert abs(lr - 1e-5) < 1e-10, f"Expected 1e-5, got {lr}"
        print("[OK] Final value maintained beyond decay_steps")

    def test_midpoint_interpolation(self):
        """Test linear interpolation at midpoint"""
        schedule = create_learning_rate_schedule(
            initial=3e-4,
            final=1e-5,
            decay_steps=1000000,
            total_timesteps=2000000,
            already_trained_steps=0
        )
        # At midpoint of decay: step = 500000 = 0.5 * decay_steps
        # progress_remaining = 1.0 - (500000 / 2000000) = 0.75
        lr = schedule(progress_remaining=0.75)
        expected = 3e-4 + (1e-5 - 3e-4) * 0.5  # ~1.5e-4
        assert abs(lr - expected) < 1e-10, f"Expected {expected}, got {lr}"
        print(f"[OK] Midpoint interpolation correct: {lr:.6f}")

    def test_quarter_point_interpolation(self):
        """Test linear interpolation at quarter point"""
        schedule = create_learning_rate_schedule(
            initial=3e-4,
            final=1e-5,
            decay_steps=1000000,
            total_timesteps=4000000,
            already_trained_steps=0
        )
        # At 1/4 of decay: step = 250000 = 0.25 * decay_steps
        # progress_remaining = 1.0 - (250000 / 4000000) = 0.9375
        lr = schedule(progress_remaining=0.9375)
        expected = 3e-4 + (1e-5 - 3e-4) * 0.25  # ~2.475e-4
        assert abs(lr - expected) < 1e-10, f"Expected {expected}, got {lr}"
        print(f"[OK] Quarter point interpolation correct: {lr:.6f}")

    def test_continuation_across_sessions(self):
        """Test that schedule continues correctly when resuming (already_trained_steps)"""
        # First session: 200k steps
        schedule1 = create_learning_rate_schedule(
            initial=3e-4,
            final=1e-5,
            decay_steps=1000000,
            total_timesteps=200000,
            already_trained_steps=0
        )
        lr_at_end_session1 = schedule1(progress_remaining=0.0)  # End of first session

        # Second session: resume from 200k steps
        schedule2 = create_learning_rate_schedule(
            initial=3e-4,
            final=1e-5,
            decay_steps=1000000,
            total_timesteps=300000,
            already_trained_steps=200000
        )
        lr_at_start_session2 = schedule2(progress_remaining=1.0)  # Start of second session

        # These should match - the schedule continues smoothly
        assert abs(lr_at_end_session1 - lr_at_start_session2) < 1e-10, \
            f"Session continuation broken: {lr_at_end_session1} != {lr_at_start_session2}"
        print(f"[OK] Session continuation correct: {lr_at_start_session2:.6f}")

    def test_three_session_continuation(self):
        """Test continuation across three sessions"""
        sessions = [
            (200000, 0),        # Session 1: 200k steps, no prior
            (300000, 200000),   # Session 2: 300k steps, 200k prior
            (500000, 500000),   # Session 3: 500k steps, 500k prior
        ]

        prev_lr = None
        for steps, already_trained in sessions:
            schedule = create_learning_rate_schedule(
                initial=3e-4,
                final=1e-5,
                decay_steps=1000000,
                total_timesteps=steps,
                already_trained_steps=already_trained
            )

            if prev_lr is not None:
                # Start of this session should match end of previous
                lr_start = schedule(progress_remaining=1.0)
                assert abs(lr_start - prev_lr) < 1e-10, \
                    f"Session break at {already_trained}: {lr_start} != {prev_lr}"

            # Get LR at end of this session
            prev_lr = schedule(progress_remaining=0.0)

        print(f"[OK] Three-session continuation correct: final LR = {prev_lr:.6f}")

    def test_different_initial_final_values(self):
        """Test with different initial/final values"""
        schedule = create_learning_rate_schedule(
            initial=1e-3,       # Different initial
            final=1e-6,         # Different final
            decay_steps=500000,
            total_timesteps=500000,
            already_trained_steps=0
        )

        # At start
        lr_start = schedule(progress_remaining=1.0)
        assert abs(lr_start - 1e-3) < 1e-10

        # At end (decay_steps reached)
        lr_end = schedule(progress_remaining=0.0)
        assert abs(lr_end - 1e-6) < 1e-10

        print("[OK] Different initial/final values work correctly")

    def test_short_training_run(self):
        """Test behavior with very short training run (doesn't reach decay_steps)"""
        initial = 3e-4
        final = 1e-5
        schedule = create_learning_rate_schedule(
            initial=initial,
            final=final,
            decay_steps=1000000,
            total_timesteps=10000,  # Very short
            already_trained_steps=0
        )

        # At end of short run
        lr_end = schedule(progress_remaining=0.0)
        # Should be somewhere between initial and final, closer to initial
        assert final < lr_end < initial, f"Short run LR out of range: {lr_end}"
        print(f"[OK] Short training run handled: final LR = {lr_end:.6f}")

    def test_decay_happens_before_session_ends(self):
        """Test when decay completes before session ends"""
        schedule = create_learning_rate_schedule(
            initial=3e-4,
            final=1e-5,
            decay_steps=500000,  # Reaches final before session ends
            total_timesteps=1000000,
            already_trained_steps=0
        )

        # At step 500k (should have reached final)
        # progress_remaining = 1.0 - (500000 / 1000000) = 0.5
        lr_at_decay = schedule(progress_remaining=0.5)
        assert abs(lr_at_decay - 1e-5) < 1e-10

        # After decay completes, should stay at final
        lr_later = schedule(progress_remaining=0.25)  # step 750k
        assert abs(lr_later - 1e-5) < 1e-10

        print("[OK] Decay completes before session end, stays constant")

    def test_callable_returns_correct_type(self):
        """Test that schedule function returns float type"""
        schedule = create_learning_rate_schedule(
            initial=3e-4,
            final=1e-5,
            decay_steps=1000000,
            total_timesteps=200000,
            already_trained_steps=0
        )

        lr = schedule(progress_remaining=0.5)
        assert isinstance(lr, (float, int)), f"Expected float/int, got {type(lr)}"
        print(f"[OK] Schedule returns correct type: {type(lr)}")

    def test_schedule_monotonicity(self):
        """Test that learning rate decreases monotonically during decay phase"""
        schedule = create_learning_rate_schedule(
            initial=3e-4,
            final=1e-5,
            decay_steps=1000000,
            total_timesteps=1000000,
            already_trained_steps=0
        )

        # Sample at 10 points during training
        prev_lr = None
        for i in range(11):
            progress = 1.0 - (i / 10.0)
            lr = schedule(progress_remaining=progress)

            if prev_lr is not None:
                assert lr <= prev_lr, f"LR increased: {prev_lr} -> {lr} at step {i*100000}"
            prev_lr = lr

        print("[OK] Learning rate decreases monotonically")


def run_all_tests():
    """Run all tests"""
    test = TestLearningRateSchedule()

    tests = [
        test.test_initial_value_at_start,
        test.test_final_value_after_decay_steps,
        test.test_final_value_well_beyond_decay_steps,
        test.test_midpoint_interpolation,
        test.test_quarter_point_interpolation,
        test.test_continuation_across_sessions,
        test.test_three_session_continuation,
        test.test_different_initial_final_values,
        test.test_short_training_run,
        test.test_decay_happens_before_session_ends,
        test.test_callable_returns_correct_type,
        test.test_schedule_monotonicity,
    ]

    passed = 0
    failed = 0

    print("\n" + "="*60)
    print("Learning Rate Schedule Tests")
    print("="*60 + "\n")

    for test_func in tests:
        try:
            test_func()
            passed += 1
        except AssertionError as e:
            print(f"[FAIL] {test_func.__name__} FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"[FAIL] {test_func.__name__} ERROR: {e}")
            failed += 1

    print("\n" + "="*60)
    print(f"Results: {passed} passed, {failed} failed")
    print("="*60 + "\n")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
