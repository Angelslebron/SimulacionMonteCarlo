import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from sequential.sir_seq import run_simulation
from parallel.sir_par import run_parallel


def create_side_by_side_animation(
    height=300,
    width=300,
    days=365,
    step_days=5,
    threads=4,
    seed=42,
    out_file="results/comparison.gif",
):
    os.makedirs(os.path.dirname(out_file), exist_ok=True)

    print(f"Ejecutando simulación secuencial ({height}x{width}, {days} días)...")
    res_seq = run_simulation(
        height=height, width=width, days=days, seed=seed, record_frames=True
    )

    print(f"Ejecutando simulación paralela ({threads} hilos)...")
    res_par = run_parallel(
        height=height, width=width, days=days, seed=seed, threads=threads, record_frames=True
    )

    # Seleccionar índices de días para la animación (ej. cada 5 días)
    frame_indices = list(range(0, days + 1, step_days))
    if frame_indices[-1] != days:
        frame_indices.append(days)

    # Paleta de colores: 0=S (azul claro), 1=I (rojo), 2=R (verde), 3=D (negro)
    cmap = ListedColormap(["#dbe9f6", "#e63946", "#2a9d8f", "#1d1e22"])

    fig, (ax_seq, ax_par) = plt.subplots(1, 2, figsize=(11, 5.2))
    fig.suptitle("Evolución Espacial SIR: Secuencial vs. Paralelo", fontsize=13, fontweight="bold")

    im_seq = ax_seq.imshow(res_seq["frames"][0], cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    im_par = ax_par.imshow(res_par["frames"][0], cmap=cmap, vmin=0, vmax=3, interpolation="nearest")

    ax_seq.set_title(f"Secuencial ({res_seq['elapsed_sec']:.2f}s)")
    ax_par.set_title(f"Paralelo - {threads} cores ({res_par['elapsed_sec']:.2f}s)")
    ax_seq.axis("off")
    ax_par.axis("off")

    legend_elements = [
        Patch(facecolor="#dbe9f6", edgecolor="gray", label="Susceptible (S)"),
        Patch(facecolor="#e63946", label="Infectado (I)"),
        Patch(facecolor="#2a9d8f", label="Recuperado (R)"),
        Patch(facecolor="#1d1e22", label="Fallecido (D)"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=4, frameon=False)
    status_text = fig.text(0.5, 0.91, "", ha="center", fontsize=10)

    def update(frame_pos):
        day_idx = frame_indices[frame_pos]
        im_seq.set_data(res_seq["frames"][day_idx])
        im_par.set_data(res_par["frames"][day_idx])

        hist_idx = min(max(day_idx - 1, 0), days - 1)
        cum_inf = res_seq["history"]["cumulative_infected"][hist_idx]
        act_inf = res_seq["history"]["I"][hist_idx]
        deaths = res_seq["history"]["D"][hist_idx]

        status_text.set_text(
            f"Día {day_idx}/{days}  |  Infectados activos: {act_inf:,}  |  "
            f"Acumulados: {cum_inf:,}  |  Fallecidos: {deaths:,}"
        )
        return im_seq, im_par, status_text

    anim = FuncAnimation(fig, update, frames=len(frame_indices), interval=120, blit=False)
    plt.tight_layout(rect=[0, 0.06, 1, 0.89])

    if out_file.endswith(".mp4"):
        anim.save(out_file, writer="ffmpeg", fps=10, dpi=140)
    else:
        anim.save(out_file, writer=PillowWriter(fps=10), dpi=130)

    plt.close(fig)
    print(f"[OK] Animación guardada en {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--height", type=int, default=300)
    parser.add_argument("--width", type=int, default=300)
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--step-days", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="results/comparison.gif")
    args = parser.parse_args()

    create_side_by_side_animation(
        height=args.height,
        width=args.width,
        days=args.days,
        step_days=args.step_days,
        threads=args.threads,
        seed=args.seed,
        out_file=args.out,
    )