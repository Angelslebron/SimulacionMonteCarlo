import argparse
import json
import time
import numpy as np
from numba import njit

S, I, R, D = 0, 1, 2, 3


def init_grid(height: int, width: int, initial_infected: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = np.zeros((height, width), dtype=np.int8)
    coords = rng.choice(height * width, size=min(initial_infected, height * width), replace=False)
    grid.flat[coords] = I
    return grid


@njit
def step_seq_numba(grid, beta, p_rec, p_death, rng_u):
    h, w = grid.shape
    nxt = np.empty_like(grid)
    new_inf = 0
    new_rec = 0
    new_death = 0
    c_s = 0
    c_i = 0
    c_r = 0
    c_d = 0

    for i in range(h):
        for j in range(w):
            st = grid[i, j]
            u = rng_u[i, j]

            if st == S:
                inf_neighbors = 0
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if di == 0 and dj == 0:
                            continue
                        ni, nj = i + di, j + dj
                        if 0 <= ni < h and 0 <= nj < w and grid[ni, nj] == I:
                            inf_neighbors += 1

                if inf_neighbors > 0:
                    p_inf = 1.0 - (1.0 - beta) ** inf_neighbors
                    if u < p_inf:
                        nxt[i, j] = I
                        new_inf += 1
                        c_i += 1
                    else:
                        nxt[i, j] = S
                        c_s += 1
                else:
                    nxt[i, j] = S
                    c_s += 1

            elif st == I:
                if u < p_death:
                    nxt[i, j] = D
                    new_death += 1
                    c_d += 1
                elif u < p_death + p_rec:
                    nxt[i, j] = R
                    new_rec += 1
                    c_r += 1
                else:
                    nxt[i, j] = I
                    c_i += 1

            elif st == R:
                nxt[i, j] = R
                c_r += 1
            else:
                nxt[i, j] = D
                c_d += 1

    return nxt, new_inf, new_rec, new_death, c_s, c_i, c_r, c_d


def run_simulation(
    height=1000,
    width=1000,
    days=365,
    beta=0.12,
    p_rec=0.07,
    p_death=0.01,
    initial_infected=50,
    seed=42,
    record_frames=False,
):
    t0 = time.perf_counter()
    grid = init_grid(height, width, initial_infected, seed)
    rng = np.random.default_rng(seed + 1)

    total_pop = height * width
    cum_infected = int(np.sum(grid == I))
    mean_infectious_days = 1.0 / max(p_rec + p_death, 1e-9)

    history = {
        "day": [],
        "S": [],
        "I": [],
        "R": [],
        "D": [],
        "new_infections": [],
        "cumulative_infected": [],
        "r0_empirical": [],
    }
    frames = [grid.copy()] if record_frames else None

    for day in range(days):
        rng_u = rng.random((height, width), dtype=np.float64)
        grid, new_inf, _, _, cs, ci, cr, cd = step_seq_numba(grid, beta, p_rec, p_death, rng_u)

        assert cs + ci + cr + cd == total_pop, "Conservación de población violada"
        cum_infected += new_inf

        # Estimación empírica de R0 / Re(t): nuevos casos por infectado activo escalados por duración media
        prev_i = history["I"][-1] if day > 0 else initial_infected
        denom = max(prev_i, 1)
        r0_est = (new_inf / denom) * mean_infectious_days

        history["day"].append(day)
        history["S"].append(int(cs))
        history["I"].append(int(ci))
        history["R"].append(int(cr))
        history["D"].append(int(cd))
        history["new_infections"].append(int(new_inf))
        history["cumulative_infected"].append(int(cum_infected))
        history["r0_empirical"].append(round(float(r0_est), 4))

        if record_frames:
            frames.append(grid.copy())

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_sec": elapsed,
        "history": history,
        "frames": frames,
        "final_grid": grid,
    }


def validate_small_case():
    res = run_simulation(
        height=10,
        width=10,
        days=15,
        beta=0.25,
        p_rec=0.10,
        p_death=0.02,
        initial_infected=5,
        seed=123,
    )
    h = res["history"]
    assert len(h["day"]) == 15
    assert h["cumulative_infected"][-1] >= 5
    print(
        f"[OK] Validación caso pequeño (10x10, 15 días) en {res['elapsed_sec']*1000:.2f} ms | "
        f"Infectados acumulados finales: {h['cumulative_infected'][-1]}, "
        f"Muertes: {h['D'][-1]}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--height", type=int, default=1000)
    parser.add_argument("--width", type=int, default=1000)
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--beta", type=float, default=0.12)
    parser.add_argument("--p-rec", type=float, default=0.07)
    parser.add_argument("--p-death", type=float, default=0.01)
    parser.add_argument("--initial-infected", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--save-json", type=str, default="")
    args = parser.parse_args()

    if args.validate:
        validate_small_case()

    out = run_simulation(
        height=args.height,
        width=args.width,
        days=args.days,
        beta=args.beta,
        p_rec=args.p_rec,
        p_death=args.p_death,
        initial_infected=args.initial_infected,
        seed=args.seed,
    )
    print(
        f"Secuencial ({args.height}x{args.width}, {args.days}d): "
        f"{out['elapsed_sec']:.4f} s | Infectados acumulados: {out['history']['cumulative_infected'][-1]}"
    )
    if args.save_json:
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(out["history"], f, indent=2)