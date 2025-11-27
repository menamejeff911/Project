import json
import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("plots", exist_ok=True)

# Helper util

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)

def clean_benchmark_name(name):
    # Converts BM_GEMM/512/512/512/-1/-1 into readable text like:GEMM 512×512×512 :D
    if "BM_GEMM" in name:
        parts = name.split("/")
        return f"GEMM {parts[1]}×{parts[2]}×{parts[3]}"

    if "BM_DENSENN" in name:
        parts = name.split("/")
        return f"Batch {parts[1]}"

    return name


# Plot 1: GEMM Scaling (Median Times)

def plot_gemm(data):
    # Filter GEMM entries
    gemm = [b for b in data["benchmarks"] if "BM_GEMM" in b["name"] and "median" in b["name"]]

    if len(gemm) == 0:
        print("No GEMM median entries found.")
        return

    df = pd.DataFrame([{
        "name": clean_benchmark_name(b["name"]),
        "time_us": b["real_time"]
    } for b in gemm])

    # Convert milliseconds
    df["time_ms"] = df["time_us"] / 1000.0

    plt.figure(figsize=(10, 4))
    plt.plot(df["name"], df["time_ms"], marker="o", linewidth=2)

    plt.title("GEMM Scaling Performance (Median Time)", fontsize=14)
    plt.ylabel("Time (ms)", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig("plots/gemm.png", dpi=200)
    plt.close()
    print("Saved plots/gemm.png")

# Plot 2: Dense NN Accuracy

def plot_dense_nn(data):
    dense = [b for b in data["benchmarks"] if "BM_DENSENN" in b["name"] and "mean" in b["name"]]

    if len(dense) == 0:
        print("No DenseNN accuracy entries found.")
        return

    df = pd.DataFrame([{
        "name": clean_benchmark_name(b["name"]),
        "accuracy": b.get("Accuracy", 0)
    } for b in dense])

    plt.figure(figsize=(10, 4))
    plt.bar(df["name"], df["accuracy"], color="#4C72B0")

    plt.title("Dense NN Accuracy (First 10 Samples)", fontsize=14)
    plt.ylabel("Accuracy", fontsize=12)
    plt.ylim(0, 1.05)
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig("plots/dense_nn.png", dpi=200)
    plt.close()
    print("Saved plots/dense_nn.png")

# Main Runner

if __name__ == "__main__":
    print("Generating plots...")

    # GEMM
    if os.path.exists("logs/project.json"):
        gemm_json = load_json("logs/project.json")
        plot_gemm(gemm_json)

    # Dense NN
    if os.path.exists("logs/nn_cpu.json"):
        nn_json = load_json("logs/nn_cpu.json")
        plot_dense_nn(nn_json)
