import argparse
import csv
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
from numba import config

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from sequential.sir_seq import run_simulation
from parallel.sir_par import run_parallel


def run_benchmark(
    height=1000,
    width=1000,
    days=365,
    repeats=3,
    cores_list=(1, 2, 4, 8),
    out_csv="results/scaling.csv",
    out_png="results/speedup.png",
):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    max_threads = min(os.cpu_count() or 1, int(getattr(config, "NUMBA_NUM_THREADS", os.cpu_count() or 1)))
    valid_cores = [c for c in cores_list if 1 <= c <= max_threads]
    if not valid_cores:
        valid_cores = [1]

    print(f"Máximo de hilos soportados en este equipo: {max_threads}")
    print(f"Núcleos a evaluar: {valid_cores}")

    print("Calentando compilador JIT (warm-up)...")
    run_simulation(height=50, width=50, days=5, seed=1)
    run_parallel(height=50, width=50, days=5, seed=1, threads=min(2, max_threads))

    seq_times = []
    for r in range(repeats):
        res_seq = run_simulation(height=height, width=width, days=days, seed=42 + r)
        seq_times.append(res_seq["elapsed_sec"])
    t_seq_mean = float(np.mean(seq_times))
    print(f"Tiempo Secuencial promedio ({repeats} corridas): {t_seq_mean:.4f} s")

    rows = []
    t1_parallel = None

    for cores in valid_cores:
        times = []
        for r in range(repeats):
            res_par = run_parallel(
                height=height,
                width=width,
                days=days,
                seed=42 + r,
                threads=cores,
            )
            times.append(res_par["elapsed_sec"])

        mean_t = float(np.mean(times))
        std_t = float(np.std(times))
        if cores == 1:
            t1_parallel = mean_t

        base_t = t1_parallel if t1_parallel is not None else t_seq_mean
        speedup = base_t / mean_t
        efficiency = speedup / cores

        rows.append({
            "cores": cores,
            "time_mean_sec": round(mean_t, 4),
            "time_std_sec": round(std_t, 4),
            "seq_ref_sec": round(t_seq_mean, 4),
            "speedup": round(speedup, 4),
            "efficiency": round(efficiency, 4),
        })
        print(
            f"Cores={cores} | Tiempo={mean_t:.4f}s (±{std_t:.4f}s) | "
            f"Speed-up={speedup:.2f}x | Eficiencia={efficiency*100:.1f}%"
        )

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["cores", "time_mean_sec", "time_std_sec", "seq_ref_sec", "speedup", "efficiency"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"[OK] CSV guardado en {out_csv}")

    cores_arr = [r["cores"] for r in rows]
    times_arr = [r["time_mean_sec"] for r in rows]
    stds_arr = [r["time_std_sec"] for r in rows]
    speedup_arr = [r["speedup"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Subgráfica 1: Tiempo total vs Cores
    ax1.errorbar(cores_arr, times_arr, yerr=stds_arr, marker="o", linewidth=2, capsize=4, label="Paralelo (bloques + ghost-cells)")
    ax1.axhline(t_seq_mean, color="gray", linestyle="--", label=f"Secuencial ({t_seq_mean:.2f}s)")
    ax1.set_title("Strong Scaling: Tiempo de Ejecución (1000×1000, 365 días)")
    ax1.set_xlabel("Número de Cores (hilos)")
    ax1.set_ylabel("Tiempo total (segundos)")
    ax1.set_xticks(cores_arr)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Subgráfica 2: Speed-up vs Ideal
    ax2.plot(cores_arr, speedup_arr, marker="s", linewidth=2, color="#1f77b4", label="Speed-up medido")
    ax2.plot(cores_arr, cores_arr, linestyle="--", color="black", label="Speed-up ideal (lineal)")
    ax2.set_title("Strong Scaling: Speed-up")
    ax2.set_xlabel("Número de Cores (hilos)")
    ax2.set_ylabel("Speed-up S(P) = T(1) / T(P)")
    ax2.set_xticks(cores_arr)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    print(f"[OK] Gráfica guardada en {out_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--height", type=int, default=1000)
    parser.add_argument("--width", type=int, default=1000)
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cores", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--out-csv", type=str, default="results/scaling.csv")
    parser.add_argument("--out-png", type=str, default="results/speedup.png")
    args = parser.parse_args()

    run_benchmark(
        height=args.height,
        width=args.width,
        days=args.days,
        repeats=args.repeats,
        cores_list=args.cores,
        out_csv=args.out_csv,
        out_png=args.out_png,
    )