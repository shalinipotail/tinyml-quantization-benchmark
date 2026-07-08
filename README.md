# TinyML Quantization Benchmark: Float32 vs Int8

A compact, from-scratch demonstration of the core trade-off in TinyML edge
deployment: how much accuracy do you give up, and how much size/latency do
you gain, when quantizing a model from Float32 to Int8?

## What it does

1. Generates a synthetic dataset of PPG-derived features (pulse width, rise
   time, amplitude ratios, etc.) with a systolic-blood-pressure-like target —
   standing in for a real cuffless BP regression task.
2. Trains a small **Float32 Ridge regression model** as the baseline.
3. Applies **symmetric Int8 post-training quantization** to the model weights
   (the same scheme TFLite uses: `quantized = round(weight / scale)`).
4. Compares Float32 vs Int8 on three axes that matter for edge devices:
   - **Model size** (bytes)
   - **Inference latency** (µs/inference)
   - **Prediction error** (MAE, mmHg)

## Why a from-scratch quantizer instead of TensorFlow Lite?

This keeps the project dependency-light (NumPy + scikit-learn only) and easy
to run anywhere, while implementing the exact quantization math TFLite uses
under the hood. The same trade-off analysis generalizes directly to a real
TFLite Micro / Edge Impulse deployment pipeline.

## Usage

```bash
pip install -r requirements.txt
python quantization_benchmark.py   # prints size/latency/error comparison
python plot_comparison.py          # saves comparison_chart.png
```

## Sample results

```
=== Float32 vs Int8 Quantization Benchmark ===
MAE (Float32):        2.487 mmHg
MAE (Int8):           2.488 mmHg
MAE increase:         0.1%
Model size (Float32): 36 bytes
Model size (Int8):    12 bytes
Size reduction:       66.7%
Latency (Float32):    50.40 µs/inference
Latency (Int8):       3.18 µs/inference
```

![Comparison chart](comparison_chart.png)

*(Absolute latency numbers are illustrative — they reflect relative Python-level
overhead, not embedded-hardware cycle counts — but the direction and rough
magnitude of the trade-off match what's typically seen on real MCU targets.)*

## Project structure

```
tinyml-quantization-benchmark/
├── quantization_benchmark.py   # dataset, training, quantization, benchmark
├── plot_comparison.py          # generates comparison_chart.png
├── comparison_chart.png
├── requirements.txt
└── README.md
```

## Possible extensions

- Swap in a real TensorFlow model + TFLite converter for hardware-accurate
  size/latency numbers.
- Try a small neural network instead of Ridge regression, and compare
  per-layer quantization error.
- Deploy the quantized model to an Edge Impulse target or Arduino board and
  measure real on-device latency and power draw.

## License

MIT
