import csv
import os
import subprocess
import matplotlib
matplotlib.use("Agg")  # Works reliably even without a display server
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("results", exist_ok=True)

MODES = [
    ("rr", "Round-Robin\n(No Lanes)"),
    ("random", "Two-Lane\n(Random)"),
    ("smart", "SmartQueue\n(Predictive)"),
]

WORKLOAD_CSV = "data/eval_workload.csv"
MODEL_TXT = "data/model_params.txt"


def run_benchmark(mode_key):
    out_csv = f"data/results_{mode_key}.csv"
    cmd = ["./smartqueue", mode_key, WORKLOAD_CSV, MODEL_TXT, out_csv]
    subprocess.run(cmd, check=True)
    return out_csv


def load_metrics(csv_path):
    wait_all, turn_all = [], []
    wait_quick, wait_heavy = [], []
    effs = []
    max_finish = 0.0

    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            w = float(row["wait_time"])
            t = float(row["turnaround_time"])
            work_s = float(row["work_ms"]) / 1000.0
            fin = float(row["finish_rel"])
            label = int(row["true_label"])

            wait_all.append(w)
            turn_all.append(t)
            if label == 0:
                wait_quick.append(w)
            else:
                wait_heavy.append(w)
            effs.append(work_s / t)
            if fin > max_finish:
                max_finish = fin

    n = len(wait_all)
    eff_arr = np.array(effs)
    fairness = float((eff_arr.sum() ** 2) / (n * np.sum(eff_arr ** 2)))

    return {
        "throughput": n / max_finish,
        "avg_wait": float(np.mean(wait_all)),
        "quick_wait": float(np.mean(wait_quick)),
        "heavy_wait": float(np.mean(wait_heavy)),
        "avg_turnaround": float(np.mean(turn_all)),
        "fairness": fairness,
        "quick_waits_raw": wait_quick,
    }


def main():
    summary = {}
    for key, _ in MODES:
        out_csv = run_benchmark(key)
        summary[key] = load_metrics(out_csv)

    # Save summary table to CSV
    with open("results/summary_metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Mode", "Throughput (tasks/s)", "Avg Wait (s)",
            "Quick Avg Wait (s)", "Heavy Avg Wait (s)",
            "Avg Turnaround (s)", "Jain Fairness"
        ])
        for key, label in MODES:
            m = summary[key]
            writer.writerow([
                label.replace("\n", " "),
                f"{m['throughput']:.2f}",
                f"{m['avg_wait']:.4f}",
                f"{m['quick_wait']:.4f}",
                f"{m['heavy_wait']:.4f}",
                f"{m['avg_turnaround']:.4f}",
                f"{m['fairness']:.4f}",
            ])

    labels = [label for _, label in MODES]
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    # --- Chart 1: 4-Panel Overall Metrics Comparison ---
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle("SmartQueue vs. Baselines — Overall Performance", fontsize=14, fontweight="bold")

    metrics_spec = [
        ("throughput", "Throughput (tasks/sec) — Higher is Better", axes[0, 0]),
        ("avg_wait", "Avg Waiting Time (sec) — Lower is Better", axes[0, 1]),
        ("avg_turnaround", "Avg Turnaround Time (sec) — Lower is Better", axes[1, 0]),
        ("fairness", "Fairness (Jain's Index) — Closer to 1.0 is Better", axes[1, 1]),
    ]

    for metric_key, title, ax in metrics_spec:
        vals = [summary[k][metric_key] for k, _ in MODES]
        bars = ax.bar(labels, vals, color=colors, width=0.55)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.set_ylim(0, max(vals) * 1.2)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(vals) * 0.02,
                f"{val:.3f}" if metric_key != "throughput" else f"{val:.1f}",
                ha="center", va="bottom", fontweight="bold", fontsize=9
            )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig("results/performance_comparison.png", dpi=200)
    plt.close()

    # --- Chart 2: Quick vs. Heavy Task Waiting Time (Fairness Proof) ---
    x = np.arange(len(MODES))
    width = 0.34
    quick_vals = [summary[k]["quick_wait"] for k, _ in MODES]
    heavy_vals = [summary[k]["heavy_wait"] for k, _ in MODES]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    b1 = ax.bar(x - width / 2, quick_vals, width, label="Quick Tasks (20–45ms)", color="#55A868")
    b2 = ax.bar(x + width / 2, heavy_vals, width, label="Heavy Tasks (260–420ms)", color="#C44E52")

    ax.set_title("Average Waiting Time by Task Type (Head-of-Line Blocking Test)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Average Waiting Time (seconds)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    max_y = max(max(quick_vals), max(heavy_vals))
    ax.set_ylim(0, max_y * 1.2)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + max_y * 0.02,
                    f"{h:.3f}s", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig("results/quick_vs_heavy_wait.png", dpi=200)
    plt.close()

    print("\nAll experiments finished! Generated:")
    print("  - results/summary_metrics.csv")
    print("  - results/performance_comparison.png")
    print("  - results/quick_vs_heavy_wait.png")


if __name__ == "__main__":
    main()
