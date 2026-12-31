
question
choose one of the rastrigin or ackley functions and solve the optimisation problem of finding its global minimum with each of these algorithms: hill climbing, simulated annealing, genetic algorithm, and particle swarm optimisation or ant colony optimisation. at the end of each iteration, visualise the position of the agent(s) and show how they move over the iterations.
i chose the rastrigin function in 2 dimensions, and from the last pair i chose particle swarm optimisation (pso). aco was made for discrete problems like shortest paths, and its continuous versions are less common, while pso works directly with real-valued positions. all four algorithms are written from scratch in python with numpy (no optimisation library), and matplotlib is used for the plots and animations. the whole code is in one file, rastrigin_opt.py, which is in the appendix.
1. the rastrigin function
f(x) = 10·n + Σ ( x_i² − 10·cos(2π·x_i) ),     x_i ∈ [−5.12, 5.12]
here n is the number of dimensions, and i used n = 2 so the agents can be drawn on a plane. the x_i² part is a simple bowl with its minimum at the origin. the cosine part adds a regular grid of hills and valleys on top of it, so there is a local minimum near every point with integer coordinates. the global minimum is f(0, 0) = 0, and the closest local minima, like (±1, 0) and (0, ±1), have f ≈ 1. that makes it a hard test problem: on [−5.12, 5.12]² there are more than 100 local minima, and a method that only goes downhill will almost always stop in the first valley it falls into. i picked it over ackley because ackley has an almost flat outer region and one deep hole in the middle, while rastrigin has strong local minima everywhere, so the difference between local and global search is easier to see.
 
figure 1. the 2d rastrigin function, as a surface (left) and as a contour map (right).
2. setup and visualisation
all algorithms use the same search range [−5.12, 5.12]², start from random points, and run for 100 iterations. points that leave the range are clipped back to it. what one iteration means depends on the algorithm (one move, one temperature level, one generation or one swarm update), and i give the number of function evaluations so the comparison is fair.
for the visualisation, the positions of all agents are saved at the end of every iteration. then for each algorithm the program makes:
an animated gif with one frame per iteration (101 frames, including the starting positions). this shows the whole movement process. the gifs are separate files (anim_hill_climbing.gif, anim_simulated_annealing.gif, anim_genetic_algorithm.gif, anim_pso.gif), because a word or pdf file can't play animations. running the program with --show also plays them on screen.
a figure with snapshots of iterations 0, 5, 15, 30, 60 and 100, which is what i put in this report.
in all of these plots the background is the contour map of the function (dark = low, yellow = high), the white star is the global minimum, red dots are the current agents, and the orange × is the best point found so far. for the two single-agent methods (hill climbing and simulated annealing) the white line shows the path the agent has walked. the single runs below all use seed 2. at the end (section 7) every algorithm is also run 100 times with different seeds, because one run of a random algorithm doesn't say much.
3. hill climbing
hill climbing (here “hill descending”, since we minimise) is the simplest local search. there is one agent. in every iteration it creates 20 random neighbours around its current position, x + n(0, 0.3²), takes the best of them, and moves there only if it is better than the current position. otherwise it stays where it is. so it never accepts a worse point.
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
 
figure 2. hill climbing, snapshots of iterations 0 to 100.
in this run it started at about (−2.4, −2.1) with f = 30.3. it went down into the nearest valley in the first few iterations and then stayed there for a long time (f = 7.97 from iteration 4 to 43). a few times a lucky neighbour from the tail of the normal distribution landed in a lower valley and it moved one step closer to the centre, but it finished at (−0.99, −0.99) with f = 1.99. that is a local minimum right next to the global one, but not the global one. this is the expected behaviour: hill climbing is pure exploitation, so it is fast but greedy, and on a function like rastrigin it gets stuck.
4. simulated annealing
simulated annealing also has one agent, but it can accept worse moves with the probability exp(−ΔE / T) (the metropolis rule). this lets it climb out of a valley when the temperature is high. here one iteration is one temperature level: at each level the agent makes 50 random moves, and then the temperature is multiplied by α = 0.92 (geometric cooling from t0 = 10 down to about 0.002 after 100 levels). the step size also goes down linearly, from 1.0 at the start to 0.01 at the end, so it jumps between valleys at first and does a fine search at the end. the best point ever seen is saved and returned.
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
one thing i ran into: in my first version the step size was tied to the temperature (step · t/t0). this made the step tiny far too early, and the agent froze in some local minimum, so only 2 of 30 runs found the global minimum. giving the step its own linear schedule and cooling a bit faster fixed it (93 of 100 runs, see section 7).
 
figure 3. simulated annealing, snapshots of iterations 0 to 100 (white line = path).
the path shows very clearly how simulated annealing explores. in the first 15–30 iterations, while it is hot, the agent jumps all over the space with long lines and often moves to worse points. after that the jumps get shorter, the agent stays around the centre, and from about iteration 50 it only moves inside the global basin. the run ended at (0.0006, 0.0017) with f = 0.00065, so it found the global minimum. compared with hill climbing it uses more evaluations (5,000 against 2,000), but it can escape local minima, which hill climbing can't.
5. genetic algorithm
the genetic algorithm works with a population of 50 points, and one iteration is one generation. each individual is just its (x1, x2) position as real numbers. to make the next generation:
selection: tournament selection with size 3 (pick 3 random individuals and keep the best one). this is done twice to get two parents.
crossover (probability 0.9): blend crossover (blx-0.25). each child gene is a·p1 + (1 − a)·p2 with a random a in [−0.25, 1.25], so the child can be between the parents or a little outside them.
mutation: each gene is mutated with probability 0.2 by adding gaussian noise. the noise standard deviation goes from 0.5 down to 0.01 over the generations.
elitism: the 2 best individuals are copied to the next generation unchanged, so the best solution is never lost.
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
 
figure 4. genetic algorithm, snapshots of generations 0 to 100.
at generation 0 the 50 points are spread over the whole space. selection keeps the better ones and crossover creates children between them, so after 5 generations most of the population is already gathered near the centre (mostly around the valley at (0, 1)). by generation 15, 90% of them are in the global basin and the best f is already 0.0000 (rounded). after that the population collapses onto the minimum, and mutation only does small corrections. the final result was (−1.7e−09, 1.3e−09) with f = 0 up to floating point precision, using 4,850 evaluations.
6. particle swarm optimisation (pso)
pso has 30 particles. each particle has a position x and a velocity v, and remembers the best position it has seen itself (pbest). the swarm also knows the best position any particle has seen (gbest). every iteration:
v ← w·v + c1·r1·(pbest − x) + c2·r2·(gbest − x)
x ← x + v
r1 and r2 are random numbers in [0, 1], c1 = c2 = 1.5, and the inertia weight w goes down linearly from 0.9 to 0.4. a large w at the start keeps particles moving (exploration), and a small w at the end makes them slow down around the best points (exploitation). the velocity is limited to 20% of the range so particles don't fly out.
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
 
figure 5. pso, snapshots of iterations 0 to 100.
at the start the particles are everywhere. they are all pulled toward gbest and toward their own pbest, so after 5–15 iterations the swarm is a cloud around the centre, and particles fly back and forth over the global minimum. the cloud slowly shrinks (iteration 30, 60) as w gets smaller, and at iteration 100 all particles are almost on the same point. the final result was (1.5e−08, 8.0e−09) with f ≈ 6e−14, using 3,030 evaluations, the fewest of the three methods that found the minimum.
7. comparison
 
figure 6. best value found so far vs iteration for the four algorithms (seed 2, log scale).
figure 6 shows the best f found so far for the same single runs. hill climbing goes down in a few steps and then stays flat at a local minimum. simulated annealing drops slowly and reaches small values in the second half, when it is cold. the ga and pso go down to practically 0 (the curves stop at 1e−12 only because the plot adds 1e−12 so that 0 can be drawn on a log scale). the ga is faster here because elitism plus crossover between good parents converges very quickly on this function.
to see how reliable each method is, i ran each one 100 times with different seeds. a run counts as a success if the best f is below 0.01, i.e. it reached the global basin and got close to its bottom:
algorithm	success	mean best f	median	evaluations
hill climbing	2 / 100	6.690	5.042	2,001
simulated annealing	93 / 100	0.026	0.001	5,001
genetic algorithm	98 / 100	0.020	0.000	4,850
pso	100 / 100	0.000	0.000	3,030

hill climbing almost never finds the global minimum (2%). where it ends depends only on where it starts, so it is a purely local method. simulated annealing is much better (93%) with only one agent, because accepting worse moves at high temperature lets it leave local minima. it needs a good cooling schedule though, as my first version showed. the ga (98%) and pso (100%) are the most reliable. they are population based, so many points search different areas at the same time and share information (through crossover in the ga, and through gbest in pso). pso also used the fewest evaluations. the few failures of the ga are runs where the population converged too early on a neighbouring minimum and mutation was already too small to leave it.
one thing to keep in mind: the rastrigin function is symmetric and its global minimum is right in the middle of the search range, which is easy for population methods (the average of random points is near the centre). on a shifted version of the function the differences would probably be a bit smaller, but i would still expect the same order.
8. conclusion
all four algorithms were implemented and run on the 2d rastrigin function, and the position of the agents was saved and drawn at the end of every iteration (gif animations plus snapshots). hill climbing is fast but only exploits, so it gets stuck in a local minimum. simulated annealing escapes local minima with a single agent thanks to its temperature, and found the global minimum (0, 0) in 93% of the runs. the genetic algorithm and pso search with many agents at once, and both found the global minimum almost every time, with pso being the most reliable and the cheapest. the animations show the difference in behaviour: one agent walking downhill, one agent wandering and then settling, a population collapsing generation by generation, and a swarm shrinking around the best point.
 
appendix: rest of the code (rastrigin_opt.py)
the four algorithm functions are already shown in sections 3 to 6. this is the rest of the file: the function definition, the drawing code and the main part.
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
output
rastrigin check: f(0, 0) = 0.0
 
one run each (seed = 2)
algorithm                               best x      best f   evals
hill climbing                [-0.994  -0.9939]    1.990344    2001
simulated annealing            [0.0006 0.0017]    0.000648    5001
genetic algorithm     [-1.6855e-09  1.3408e-09]    0.000000    4850
pso                    [1.5380e-08 8.0359e-09]    0.000000    3030
 
100 runs per algorithm (success = best f < 0.01)
algorithm               success   mean best f    median   evals
hill climbing              2/100        6.6895    5.0424    2001
simulated annealing       93/100        0.0257    0.0010    5001
genetic algorithm         98/100        0.0199    0.0000    4850
pso                      100/100        0.0000    0.0000    3030
