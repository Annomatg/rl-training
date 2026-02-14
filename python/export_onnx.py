"""
Export trained PPO model to ONNX format for deployment.
Phase 3: Model deployment in C# via ONNX Runtime.
"""
import sys
import io

# Fix Unicode encoding issues on Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import argparse
import torch
import numpy as np
from stable_baselines3 import PPO
from pathlib import Path


def export_to_onnx(model_path, output_path, obs_size=15):
    """
    Export trained PPO model to ONNX format.

    Args:
        model_path: Path to trained PPO model (.zip)
        output_path: Output path for ONNX model (.onnx)
        obs_size: Observation space size (default: 15 for Phase 1 with adaptive enemy segments)
    """
    print(f"Loading model from: {model_path}")
    model = PPO.load(model_path)

    # Extract policy network
    policy = model.policy

    # Create dummy input (batch_size=1, obs_size)
    dummy_input = torch.randn(1, obs_size)

    print(f"Observation size: {obs_size}")
    print(f"Dummy input shape: {dummy_input.shape}")

    # Set model to evaluation mode
    policy.eval()

    # Create a wrapper that combines feature extractor + action head
    class PolicyWrapper(torch.nn.Module):
        def __init__(self, policy):
            super().__init__()
            self.mlp_extractor = policy.mlp_extractor
            self.action_net = policy.action_net

        def forward(self, obs):
            features = self.mlp_extractor(obs)
            # For PPO, mlp_extractor returns a tuple (policy_features, value_features)
            # We only need policy_features for action prediction
            if isinstance(features, tuple):
                policy_features = features[0]
            else:
                policy_features = features
            actions = self.action_net(policy_features)
            return actions

    wrapped_policy = PolicyWrapper(policy)

    # Export to ONNX
    print(f"Exporting to ONNX: {output_path}")
    torch.onnx.export(
        wrapped_policy,  # Export feature extractor + action head
        dummy_input,
        output_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=['observation'],
        output_names=['action'],
        dynamic_axes={
            'observation': {0: 'batch_size'},
            'action': {0: 'batch_size'}
        }
    )

    print(f"SUCCESS: Model exported successfully to: {output_path}")

    # FIX: IR-Version auf 9 downgraden (für Unity/Godot kompatibel)
    import onnx
    onnxmodel = onnx.load(output_path)
    onnxmodel.ir_version = 9
    onnx.save(onnxmodel, output_path)  # Überschreibt mit kompatibler Version

    print(f"SUCCESS: Model downgraded to ir version 9 successfully to: {output_path}")

    # Verify export
    print("\nVerifying ONNX model...")
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("SUCCESS: ONNX model is valid")

    # Test inference
    print("\nTesting ONNX inference...")
    import onnxruntime as ort

    ort_session = ort.InferenceSession(output_path)

    # Create test input
    test_input = np.random.randn(1, obs_size).astype(np.float32)

    # Run inference
    ort_inputs = {ort_session.get_inputs()[0].name: test_input}
    ort_outputs = ort_session.run(None, ort_inputs)

    print(f"SUCCESS: ONNX inference successful")
    print(f"  Input shape: {test_input.shape}")
    print(f"  Output shape: {ort_outputs[0].shape}")

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Export PPO model to ONNX")
    parser.add_argument("model_path", type=str,
                        help="Path to trained PPO model (.zip)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path for ONNX model (default: same as input with .onnx extension)")
    parser.add_argument("--obs-size", type=int, default=15,
                        help="Observation space size (default: 15 for Phase 1 with adaptive enemy segments)")

    args = parser.parse_args()

    # Determine output path
    if args.output is None:
        model_path = Path(args.model_path)
        output_path = model_path.with_suffix('.onnx')
    else:
        output_path = args.output

    # Export
    export_to_onnx(args.model_path, str(output_path), args.obs_size)

    print(f"\n{'='*60}")
    print("Export Complete!")
    print(f"{'='*60}")
    print(f"ONNX model: {output_path}")
    print(f"\nNext steps:")
    print(f"1. Copy ONNX model to game assets")
    print(f"2. Create RLModelInputProvider.cs (Phase 3)")
    print(f"3. Load model with Microsoft.ML.OnnxRuntime")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
