import argparse
import json
import math
import os
import time
import numpy as np
from numba import njit, prange, set_num_threads, config

S, I, R, D = 0, 1, 2, 3
OUT_OF_BOUNDS = -1


def init_grid(height: int, width: int, initial_infected: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = np.zeros((height, width), dtype=np.int8)
    coords = rng.choice(height * width, size=min(initial_infected, height * width), replace=False)
    grid.flat[coords] = I
    return grid


def build_block_ranges(dim: int, num_blocks: int):
    num_blocks = max(1, min(num_blocks, dim))
    base = dim // num_blocks
    rem = dim % num_blocks
    ranges = []
    curr = 0
    for idx in range(num_blocks):
        length = base + (1 if idx < rem else 0)
        ranges.append((curr, curr + length))
        curr += length
    return ranges


def extract_ghost_patches(grid: np.ndarray, row_ranges, col_ranges):

    h, w = grid.shape
    nr = len(row_ranges)
    nc = len(col_ranges)
    max_bh = max(e - s for s, e in row_ranges)
    max_bw = max(e - s for s, e in col_ranges)

    patches = np.full((nr, nc, max_bh + 2, max_bw + 2), OUT_OF_BOUNDS, dtype=np.int8)

    for bi, (r0, r1) in enumerate(row_ranges):
        bh = r1 - r0
        for bj, (c0, c1) in enumerate(col_ranges):
            bw = c1 - c0

            patches[bi, bj, 1 : bh + 1, 1 : bw + 1] = grid[r0:r1, c0:c1]

            if r0 > 0:
                patches[bi, bj, 0, 1 : bw + 1] = grid[r0 - 1, c0:c1]
            if r1 < h:
                patches[bi, bj, bh + 1, 1 : bw + 1] = grid[r1, c0:c1]

            if c0 > 0:
                patches[bi, bj, 1 : bh + 1, 0] = grid[r0:r1, c0 - 1]
            if c1 < w:
                patches[bi, bj, 1 : bh + 1, bw + 1] = grid[r0:r1, c1]

            if r0 > 0 and c0 > 0:
                patches[bi, bj, 0, 0] = grid[r0 - 1, c0 - 1]
            if r0 > 0 and c1 < w:
                patches[bi, bj, 0, bw + 1] = grid[r0 - 1, c1]
            if r1 < h and c0 > 0:
                patches[bi, bj, bh + 1, 0] = grid[r1, c0 - 1]
            if r1 < h and c1 < w:
                patches[bi, bj, bh + 1, bw + 1] = grid[r1, c1]

    return patches


@njit(parallel=True)
def step_blocks_numba(patches, row_starts, row_ends, col_starts, col_ends, beta, p_rec, p_death, rng_u):

    nr = len(row_starts)
    nc = len(col_starts)
    num_blocks = nr * nc

    out_patches = np.full_like(patches, OUT_OF_BOUNDS)
    block_stats = np.zeros((num_blocks, 6), dtype=np.int64)

    for b_idx in prange(num_blocks):
        bi = b_idx // nc
        bj = b_idx % nc

        r0 = row_starts[bi]
        r1 = row_ends[bi]
        c0 = col_starts[bj]
        c1 = col_ends[bj]
        bh = r1 - r0
        bw = c1 - c0

        local_new_inf = 0
        local_cs = 0
        local_ci = 0
        local_cr = 0
        local_cd = 0
        local_sec = 0

        for li in range(1, bh + 1):
            gi = r0 + (li - 1)
            for lj in range(1, bw + 1):
                gj = c0 + (lj - 1)
                st = patches[bi, bj, li, lj]
                u = rng_u[gi, gj]

                if st == S:
                    inf_neighbors = 0
                    for di in (-1, 0, 1):
                        for dj in (-1, 0, 1):
                            if di == 0 and dj == 0:
                                continue
                            if patches[bi, bj, li + di, lj + dj] == I:
                                inf_neighbors += 1

                    if inf_neighbors > 0:
                        p_inf = 1.0 - (1.0 - beta) ** inf_neighbors
                        if u < p_inf:
                            out_patches[bi, bj, li, lj] = I
                            local_new_inf += 1
                            local_ci += 1
                            local_sec += inf_neighbors
                        else:
                            out_patches[bi, bj, li, lj] = S
                            local_cs += 1
                    else:
                        out_patches[bi, bj, li, lj] = S
                        local_cs += 1

                elif st == I:
                    if u < p_death:
                        out_patches[bi, bj, li, lj] = D
                        local_cd += 1
                    elif u < p_death + p_rec:
                        out_patches[bi, bj, li, lj] = R
                        local_cr += 1
                    else:
                        out_patches[bi, bj, li, lj] = I
                        local_ci += 1

                elif st == R:
                    out_patches[bi, bj, li, lj] = R
                    local_cr += 1
                else:
                    out_patches[bi, bj, li, lj] = D
                    local_cd += 1

        block_stats[b_idx, 0] = local_new_inf
        block_stats[b_idx, 1] = local_cs
        block_stats[b_idx, 2] = local_ci
        block_stats[b_idx, 3] = local_cr
        block_stats[b_idx, 4] = local_cd
        block_stats[b_idx, 5] = local_sec

    # Reducción paralela de estadísticas globales entre bloques
    totals = np.zeros(6, dtype=np.int64)
    for col in prange(6):
        s_col = 0
        for b_idx in range(num_blocks):
            s_col += block_stats[b_idx, col]
        totals[col] = s_col

    return out_patches, totals


def assemble_grid(out_patches, row_ranges, col_ranges, height: int, width: int) -> np.ndarray:
    grid = np.empty((height, width), dtype=np.int8)
    for bi, (r0, r1) in enumerate(row_ranges):
        bh = r1 - r0
        for bj, (c0, c1) in enumerate(col_ranges):
            bw = c1 - c0
            grid[r0:r1, c0:c1] = out_patches[bi, bj, 1 : bh + 1, 1 : bw + 1]
    return grid


def choose_block_grid(num_threads: int, height: int, width: int):
    """Elige una grilla de bloques (nr, nc) proporcional al número de hilos."""
    if num_threads <= 1:
        return 1, 1
    nc = int(math.isqrt(num_threads))
    while nc > 1 and num_threads % nc != 0:
        nc -= 1
    nr = num_threads // nc
    return min(nr, height), min(nc, width)


def run_parallel(
    height=1000,
    width=1000,
    days=365,
    beta=0.12,
    p_rec=0.07,
    p_death=0.01,
    initial_infected=50,
    seed=42,
    threads=4,
    record_frames=False,
):
    max_threads = min(os.cpu_count() or 1, int(getattr(config, "NUMBA_NUM_THREADS", os.cpu_count() or 1)))
    safe_threads = max(1, min(threads, max_threads))
    set_num_threads(safe_threads)

    t0 = time.perf_counter()

    grid = init_grid(height, width, initial_infected, seed)
    rng = np.random.default_rng(seed + 1)

    nr, nc = choose_block_grid(safe_threads * 2 if safe_threads > 1 else 1, height, width)
    row_ranges = build_block_ranges(height, nr)
    col_ranges = build_block_ranges(width, nc)
    row_starts = np.array([r[0] for r in row_ranges], dtype=np.int64)
    row_ends = np.array([r[1] for r in row_ranges], dtype=np.int64)
    col_starts = np.array([c[0] for c in col_ranges], dtype=np.int64)
    col_ends = np.array([c[1] for c in col_ranges], dtype=np.int64)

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
        patches = extract_ghost_patches(grid, row_ranges, col_ranges)
        out_patches, totals = step_blocks_numba(
            patches, row_starts, row_ends, col_starts, col_ends, beta, p_rec, p_death, rng_u
        )
        grid = assemble_grid(out_patches, row_ranges, col_ranges, height, width)

        new_inf = int(totals[0])
        cs, ci, cr, cd = int(totals[1]), int(totals[2]), int(totals[3]), int(totals[4])
        assert cs + ci + cr + cd == total_pop, "Conservación de población violada"

        cum_infected += new_inf
        prev_i = history["I"][-1] if day > 0 else initial_infected
        denom = max(prev_i, 1)
        r0_est = (new_inf / denom) * mean_infectious_days

        history["day"].append(day)
        history["S"].append(cs)
        history["I"].append(ci)
        history["R"].append(cr)
        history["D"].append(cd)
        history["new_infections"].append(new_inf)
        history["cumulative_infected"].append(cum_infected)
        history["r0_empirical"].append(round(float(r0_est), 4))

        if record_frames:
            frames.append(grid.copy())

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_sec": elapsed,
        "history": history,
        "frames": frames,
        "final_grid": grid,
        "blocks": (nr, nc),
        "threads_used": safe_threads,
    }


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
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--save-json", type=str, default="")
    args = parser.parse_args()

    out = run_parallel(
        height=args.height,
        width=args.width,
        days=args.days,
        beta=args.beta,
        p_rec=args.p_rec,
        p_death=args.p_death,
        initial_infected=args.initial_infected,
        seed=args.seed,
        threads=args.threads,
    )
    print(
        f"Paralelo ({out['threads_used']} hilos, bloques {out['blocks']}, {args.height}x{args.width}, {args.days}d): "
        f"{out['elapsed_sec']:.4f} s | Infectados acumulados: {out['history']['cumulative_infected'][-1]}"
    )
    if args.save_json:
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(out["history"], f, indent=2)