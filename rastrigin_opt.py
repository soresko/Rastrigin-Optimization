# finding the global minimum of the rastrigin function with
# hill climbing, simulated annealing, genetic algorithm and particle swarm (pso)
# mohammad gholami (14054133)
#
# after every iteration the position of the agent(s) is saved, and at the end
# each algorithm gets an animation (gif, one frame per iteration), a figure with
# snapshots of some iterations, and one convergence plot for all of them.
#
# run:  python rastrigin_opt.py          (saves all figures and gifs)
#       python rastrigin_opt.py --show   (also shows the animations on screen)

import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

LOW, HIGH = -5.12, 5.12      # usual search range for rastrigin
DIM = 2                      # 2d so we can draw it
SEED = 2
N_ITER = 100                 # iterations for every algorithm


def rastrigin(x):
    # works for one point (shape (2,)) or many points (shape (n, 2))
    x = np.asarray(x, dtype=float)
    return 10 * x.shape[-1] + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x), axis=-1)


def clip(x):
    # keep points inside the search range
    return np.clip(x, LOW, HIGH)


# ---------- 1) hill climbing ----------
def hill_climbing(n_iter=N_ITER, n_neighbours=20, step=0.3, seed=SEED):
    # one agent. every iteration it looks at some random neighbours and
    # moves to the best one only if it is better than where it is now
    rng = np.random.default_rng(seed)
    x = rng.uniform(LOW, HIGH, DIM)
    fx = rastrigin(x)
    evals = 1
    hist = {"pos": [x[None, :].copy()], "best_x": [x.copy()], "best_f": [fx]}
    for it in range(n_iter):
        cand = clip(x + rng.normal(0, step, (n_neighbours, DIM)))
        fc = rastrigin(cand)
        evals += n_neighbours
        i = np.argmin(fc)
        if fc[i] < fx:                       # only go down, never up
            x, fx = cand[i], fc[i]
        hist["pos"].append(x[None, :].copy())
        hist["best_x"].append(x.copy())
        hist["best_f"].append(fx)
    return x, fx, evals, hist


# ---------- 2) simulated annealing ----------
def simulated_annealing(n_iter=N_ITER, moves_per_temp=50, T0=10.0, alpha=0.92,
                        step=1.0, seed=SEED):
    # one agent. one iteration = one temperature level with some moves in it,
    # then the temperature is multiplied by alpha (geometric cooling)
    rng = np.random.default_rng(seed)
    x = rng.uniform(LOW, HIGH, DIM)
    fx = rastrigin(x)
    best_x, best_f = x.copy(), fx
    evals = 1
    T = T0
    hist = {"pos": [x[None, :].copy()], "best_x": [best_x.copy()],
            "best_f": [best_f], "T": [T]}
    for it in range(n_iter):
        # the step gets smaller over time (big jumps first, fine search at the end)
        s = step * (1 - it / n_iter) + 0.01
        for _ in range(moves_per_temp):
            y = clip(x + rng.normal(0, s, DIM))
            fy = rastrigin(y)
            evals += 1
            dE = fy - fx
            if dE <= 0 or rng.random() < np.exp(-dE / T):   # metropolis rule
                x, fx = y, fy
                if fx < best_f:
                    best_x, best_f = x.copy(), fx
        T *= alpha
        hist["pos"].append(x[None, :].copy())
        hist["best_x"].append(best_x.copy())
        hist["best_f"].append(best_f)
        hist["T"].append(T)
    return best_x, best_f, evals, hist


# ---------- 3) genetic algorithm ----------
def genetic_algorithm(n_iter=N_ITER, pop_size=50, p_cross=0.9, p_mut=0.2,
                      mut_sigma=0.5, n_elite=2, tour_k=3, seed=SEED):
    # real valued ga: tournament selection, blend (arithmetic) crossover,
    # gaussian mutation and elitism. one iteration = one generation
    rng = np.random.default_rng(seed)
    pop = rng.uniform(LOW, HIGH, (pop_size, DIM))
    fit = rastrigin(pop)
    evals = pop_size
    b = np.argmin(fit)
    hist = {"pos": [pop.copy()], "best_x": [pop[b].copy()], "best_f": [fit[b]]}

    def tournament():
        idx = rng.integers(0, pop_size, tour_k)
        return pop[idx[np.argmin(fit[idx])]]

    for gen in range(n_iter):
        # elitism: the best ones go to the next generation unchanged
        elite = pop[np.argsort(fit)[:n_elite]].copy()
        children = []
        while len(children) < pop_size - n_elite:
            p1, p2 = tournament(), tournament()
            if rng.random() < p_cross:
                a = rng.uniform(-0.25, 1.25, DIM)       # blend crossover (blx-0.25)
                c1 = a * p1 + (1 - a) * p2
                c2 = a * p2 + (1 - a) * p1
            else:
                c1, c2 = p1.copy(), p2.copy()
            for c in (c1, c2):
                # mutation gets smaller over generations
                sigma = mut_sigma * (1 - gen / n_iter) + 0.01
                mask = rng.random(DIM) < p_mut
                c[mask] += rng.normal(0, sigma, mask.sum())
                children.append(clip(c))
        pop = np.vstack([elite, np.array(children[:pop_size - n_elite])])
        fit = rastrigin(pop)
        evals += pop_size - n_elite
        b = np.argmin(fit)
        if fit[b] < hist["best_f"][-1]:
            hist["best_x"].append(pop[b].copy())
            hist["best_f"].append(fit[b])
        else:
            hist["best_x"].append(hist["best_x"][-1])
            hist["best_f"].append(hist["best_f"][-1])
        hist["pos"].append(pop.copy())
    return hist["best_x"][-1], hist["best_f"][-1], evals, hist


# ---------- 4) particle swarm optimization ----------
def pso(n_iter=N_ITER, n_particles=30, w_start=0.9, w_end=0.4, c1=1.5, c2=1.5, seed=SEED):
    # every particle remembers its own best (pbest) and knows the swarm best (gbest).
    # v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x),   x = x + v
    rng = np.random.default_rng(seed)
    x = rng.uniform(LOW, HIGH, (n_particles, DIM))
    vmax = 0.2 * (HIGH - LOW)
    v = rng.uniform(-vmax, vmax, (n_particles, DIM))
    f = rastrigin(x)
    evals = n_particles
    pbest, pbest_f = x.copy(), f.copy()
    g = np.argmin(pbest_f)
    gbest, gbest_f = pbest[g].copy(), pbest_f[g]
    hist = {"pos": [x.copy()], "best_x": [gbest.copy()], "best_f": [gbest_f]}
    for it in range(n_iter):
        w = w_start - (w_start - w_end) * it / n_iter      # inertia goes down linearly
        r1 = rng.random((n_particles, DIM))
        r2 = rng.random((n_particles, DIM))
        v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x)
        v = np.clip(v, -vmax, vmax)
        x = clip(x + v)
        f = rastrigin(x)
        evals += n_particles
        better = f < pbest_f
        pbest[better], pbest_f[better] = x[better], f[better]
        g = np.argmin(pbest_f)
        if pbest_f[g] < gbest_f:
            gbest, gbest_f = pbest[g].copy(), pbest_f[g]
        hist["pos"].append(x.copy())
        hist["best_x"].append(gbest.copy())
        hist["best_f"].append(gbest_f)
    return gbest, gbest_f, evals, hist


ALGOS = {
    "hill climbing": hill_climbing,
    "simulated annealing": simulated_annealing,
    "genetic algorithm": genetic_algorithm,
    "pso": pso,
}


# ---------- drawing ----------
def background(ax):
    g = np.linspace(LOW, HIGH, 300)
    X, Y = np.meshgrid(g, g)
    Z = rastrigin(np.stack([X, Y], axis=-1))
    ax.contourf(X, Y, Z, levels=30, cmap="viridis", alpha=0.85)
    ax.plot(0, 0, marker="*", color="white", ms=14, mec="k", zorder=5)   # global min
    ax.set_xlim(LOW, HIGH)
    ax.set_ylim(LOW, HIGH)
    ax.set_aspect("equal")


def draw_frame(ax, hist, it, name, single):
    ax.clear()
    background(ax)
    pos = hist["pos"][it]
    if single:
        # one agent: also draw the path it walked so far
        path = np.vstack(hist["pos"][:it + 1])
        ax.plot(path[:, 0], path[:, 1], "-", color="white", lw=1, alpha=0.8)
        ax.scatter(pos[:, 0], pos[:, 1], s=80, c="red", edgecolor="k", zorder=6)
    else:
        ax.scatter(pos[:, 0], pos[:, 1], s=25, c="red", edgecolor="k", zorder=6)
    bx = hist["best_x"][it]
    ax.scatter(bx[0], bx[1], s=120, marker="x", c="orange", linewidths=3, zorder=7)
    ax.set_title(f"{name} - iteration {it}\nbest f = {hist['best_f'][it]:.4f}", fontsize=10)


def make_gif(name, hist, fname, show=False):
    single = hist["pos"][0].shape[0] == 1
    fig, ax = plt.subplots(figsize=(5, 5.3))
    anim = FuncAnimation(fig, lambda it: draw_frame(ax, hist, it, name, single),
                         frames=len(hist["pos"]), interval=120)
    anim.save(fname, writer=PillowWriter(fps=8), dpi=100)
    if show:
        plt.show()
    plt.close(fig)


def make_snapshots(name, hist, fname, its=(0, 5, 15, 30, 60, 100)):
    single = hist["pos"][0].shape[0] == 1
    fig, axes = plt.subplots(2, 3, figsize=(12, 9))
    for ax, it in zip(axes.ravel(), its):
        draw_frame(ax, hist, it, name, single)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout(h_pad=2.5)
    plt.savefig(fname, dpi=110)
    plt.close(fig)


def make_function_plot(fname):
    # 3d surface and contour of the function itself
    g = np.linspace(LOW, HIGH, 200)
    X, Y = np.meshgrid(g, g)
    Z = rastrigin(np.stack([X, Y], axis=-1))
    fig = plt.figure(figsize=(11, 4.6))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.plot_surface(X, Y, Z, cmap="viridis", linewidth=0, antialiased=True)
    ax1.set_title("rastrigin surface")
    ax1.set_xlabel("x1")
    ax1.set_ylabel("x2")
    ax2 = fig.add_subplot(1, 2, 2)
    background(ax2)
    ax2.set_title("contour (white star = global minimum at (0, 0))")
    ax2.set_xlabel("x1")
    ax2.set_ylabel("x2")
    plt.tight_layout()
    plt.savefig(fname, dpi=130)
    plt.close(fig)


def make_convergence(results, fname):
    plt.figure(figsize=(7.5, 4.5))
    for name, (_, _, _, h) in results.items():
        plt.plot(np.array(h["best_f"]) + 1e-12, label=name)   # +tiny so log works with 0
    plt.yscale("log")
    plt.xlabel("iteration")
    plt.ylabel("best f(x) so far (log scale)")
    plt.title("convergence on the 2d rastrigin function")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()


def many_runs(n_runs=100, tol=1e-2):
    # run each algorithm with different seeds to see how reliable it is
    print(f"\n{n_runs} runs per algorithm (success = best f < {tol})")
    print(f"{'algorithm':<22}{'success':>9}{'mean best f':>14}{'median':>10}{'evals':>8}")
    stats = {}
    for name, fn in ALGOS.items():
        bests, evals = [], 0
        for s in range(n_runs):
            _, bf, evals, _ = fn(seed=100 + s)
            bests.append(bf)
        bests = np.array(bests)
        succ = int((bests < tol).sum())
        stats[name] = (succ, bests.mean(), np.median(bests), evals)
        print(f"{name:<22}{succ:>6}/{n_runs}{bests.mean():>14.4f}"
              f"{np.median(bests):>10.4f}{evals:>8}")
    return stats


if __name__ == "__main__":
    show = "--show" in sys.argv
    print("rastrigin check: f(0, 0) =", rastrigin([0, 0]))
    make_function_plot("rastrigin_function.png")
    results = {}
    print(f"\none run each (seed = {SEED})")
    print(f"{'algorithm':<22}{'best x':>24}{'best f':>12}{'evals':>8}")
    for name, fn in ALGOS.items():
        bx, bf, ev, h = fn()
        results[name] = (bx, bf, ev, h)
        print(f"{name:<22}{np.array2string(bx, precision=4):>24}{bf:>12.6f}{ev:>8}")
        tag = name.replace(" ", "_")
        make_gif(name, h, f"anim_{tag}.gif", show)
        make_snapshots(name, h, f"snap_{tag}.png")
    make_convergence(results, "convergence.png")
    many_runs()
