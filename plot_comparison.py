"""Generate a comparison chart of Float32 vs Int8: size, latency, and error."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quantization_benchmark import run_benchmark

r = run_benchmark()

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))

labels = ["Float32", "Int8"]
colors = ["#8a8a8a", "#2f6fed"]

axes[0].bar(labels, [r["size_f32_bytes"], r["size_int8_bytes"]], color=colors)
axes[0].set_title(f"Model size\n({r['size_reduction_pct']:.0f}% smaller)")
axes[0].set_ylabel("Bytes")

axes[1].bar(labels, [r["latency_f32_us"], r["latency_int8_us"]], color=colors)
axes[1].set_title("Inference latency")
axes[1].set_ylabel("µs / inference")

axes[2].bar(labels, [r["mae_f32"], r["mae_int8"]], color=colors)
axes[2].set_title(f"Prediction error\n(+{r['mae_increase_pct']:.1f}% MAE)")
axes[2].set_ylabel("MAE (mmHg)")

fig.suptitle("Float32 vs Int8 Quantization: Edge Deployment Trade-offs", fontweight="bold")
fig.tight_layout()
fig.savefig("comparison_chart.png", dpi=150)
print("Saved comparison_chart.png")
