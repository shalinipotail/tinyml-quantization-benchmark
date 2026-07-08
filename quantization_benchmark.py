"""
TinyML Quantization Benchmark
------------------------------
Trains a small regression model on synthetic PPG-derived features (mirroring a
cuffless blood-pressure estimation task), then compares a Float32 baseline
against an Int8-quantized version: model size, numerical error introduced by
quantization, and simulated inference latency on a resource-constrained device.

This uses a NumPy-based linear model rather than a full TensorFlow/TFLite
pipeline so the project stays dependency-light and fast to run anywhere,
while still demonstrating the real trade-off TinyML engineers reason about
when preparing a model for edge deployment (Edge Impulse, TFLite Micro, etc.).
"""

from __future__ import annotations

import time
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split


def generate_feature_dataset(n_samples: int = 2000, n_features: int = 8, seed: int = 7):
    """Simulate PPG-derived features (pulse width, rise time, amplitude ratios,
    etc.) and a target value resembling systolic blood pressure (mmHg).
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, size=(n_samples, n_features))

    true_weights = rng.uniform(-4, 4, size=n_features)
    baseline_bp = 115.0
    y = baseline_bp + X @ true_weights + rng.normal(0, 3.0, size=n_samples)

    return X.astype(np.float32), y.astype(np.float32)


def train_float32_model(X_train, y_train) -> Ridge:
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    return model


def quantize_int8(weights: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Simulate symmetric int8 post-training quantization of model weights.

    Returns the quantized int8 weights, the scale factor, and the zero point
    (0 for symmetric quantization), matching the standard TFLite scheme:
        quantized = round(weights / scale)
        dequantized ≈ quantized * scale
    """
    max_abs = np.max(np.abs(weights))
    scale = max_abs / 127.0 if max_abs > 0 else 1.0
    q_weights = np.clip(np.round(weights / scale), -127, 127).astype(np.int8)
    return q_weights, scale, 0.0


def dequantize(q_weights: np.ndarray, scale: float) -> np.ndarray:
    return q_weights.astype(np.float32) * scale


def predict_quantized(X, q_weights, scale, intercept) -> np.ndarray:
    dequant_weights = dequantize(q_weights, scale)
    return X @ dequant_weights + intercept


def measure_latency(predict_fn, X, n_repeats: int = 200) -> float:
    """Rough wall-clock latency per inference (microseconds), averaged over
    n_repeats single-sample predictions. Useful as a relative comparison
    between float32 and int8 paths, not an absolute embedded-hardware number.
    """
    sample = X[:1]
    start = time.perf_counter()
    for _ in range(n_repeats):
        predict_fn(sample)
    elapsed = time.perf_counter() - start
    return (elapsed / n_repeats) * 1e6


def run_benchmark() -> dict:
    X, y = generate_feature_dataset()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

    model = train_float32_model(X_train, y_train)
    weights_f32 = model.coef_.astype(np.float32)
    intercept = float(model.intercept_)

    q_weights, scale, zero_point = quantize_int8(weights_f32)

    preds_f32 = model.predict(X_test)
    preds_int8 = predict_quantized(X_test, q_weights, scale, intercept)

    mae_f32 = float(np.mean(np.abs(preds_f32 - y_test)))
    mae_int8 = float(np.mean(np.abs(preds_int8 - y_test)))

    size_f32_bytes = weights_f32.nbytes + 4  # +4 for float32 intercept
    size_int8_bytes = q_weights.nbytes + 4  # weights as int8 + float32 intercept kept

    latency_f32 = measure_latency(lambda x: model.predict(x), X_test)
    latency_int8 = measure_latency(
        lambda x: predict_quantized(x, q_weights, scale, intercept), X_test
    )

    return {
        "mae_f32": mae_f32,
        "mae_int8": mae_int8,
        "mae_increase_pct": (mae_int8 - mae_f32) / mae_f32 * 100,
        "size_f32_bytes": size_f32_bytes,
        "size_int8_bytes": size_int8_bytes,
        "size_reduction_pct": (1 - size_int8_bytes / size_f32_bytes) * 100,
        "latency_f32_us": latency_f32,
        "latency_int8_us": latency_int8,
        "quant_scale": scale,
    }


if __name__ == "__main__":
    results = run_benchmark()
    print("=== Float32 vs Int8 Quantization Benchmark ===")
    print(f"MAE (Float32):        {results['mae_f32']:.3f} mmHg")
    print(f"MAE (Int8):           {results['mae_int8']:.3f} mmHg")
    print(f"MAE increase:         {results['mae_increase_pct']:.1f}%")
    print(f"Model size (Float32): {results['size_f32_bytes']} bytes")
    print(f"Model size (Int8):    {results['size_int8_bytes']} bytes")
    print(f"Size reduction:       {results['size_reduction_pct']:.1f}%")
    print(f"Latency (Float32):    {results['latency_f32_us']:.2f} µs/inference")
    print(f"Latency (Int8):       {results['latency_int8_us']:.2f} µs/inference")
