"""E5: Zeno protection and selection rules at large N (free fermions with number dephasing).

Nearest-neighbour hopping chain (= XX spin chain), half-filled Neel occupation, local dephasing
0.05 plus collective dephasing gamma_c (jump sqrt(gamma_c) N). Imperfections are local random
terms with the same pattern around the chain centre for every N:
  * pairing  Delta_{i,i+1}  (charge +-2, like XX-YY anisotropy)  -> Zeno-suppressed (Thm B3)
  * on-site  mu_i n_i       (charge 0, like z-field errors)      -> blind to gamma_c
Observables at the centre: occupation n_c (charge 0) and pairing <c_c c_{c+1}> (charge -2).
Rates: since n_i = (1 + sigma^z_i)/2, the jumps sqrt(g) n_i and sqrt(gamma_c) N give the dissipator of sigma^z dephasing
with Gamma = diag(g/4) + (gamma_c/4) 11^T. The manuscript quotes rates in that convention (its Sec. II B), so the
figure labels show gamma_c/4 (0, J/4, J), and the local rate is 0.0125 J there (2026-11-17, research note Q48). The
parameters and JSON keys of this script keep the jump rates.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import CAT, MUTED, ORDINAL, RESULTS, TEXT_W, save_figure, save_json, style
from qerr.fermions import evolve_covariance, occupation, pairing, product_covariance

NS = [20, 50, 100, 200]
GAMMA_CS = [0.0, 1.0, 4.0]
GAMMA_LOC, EPS = 0.05, 0.05
T = np.linspace(0.0, 10.0, 41)
PATTERN = np.random.default_rng(42).normal(size=(2, 1000))   # centred random pattern, row 0 pairing, row 1 on-site


def couplings(N, kind, eps):
    c = N // 2
    h = np.zeros((N, N), complex)
    for i in range(N - 1):
        h[i, i + 1] = h[i + 1, i] = -1.0
    Delta = np.zeros((N, N), complex)
    if kind == "pairing":
        for i in range(N - 1):
            Delta[i, i + 1] = eps * PATTERN[0, 500 + i - c]
            Delta[i + 1, i] = -Delta[i, i + 1]
    elif kind == "on-site":
        h = h + np.diag(eps * PATTERN[1, 500 + np.arange(N) - c])
    return h, Delta


def simulate(args):
    N, gc, kind, eps = args
    h, Delta = couplings(N, kind, eps)
    occ = np.arange(N) % 2
    Gs = evolve_covariance(h, Delta, GAMMA_LOC * np.ones(N), gc, product_covariance(occ), T, rtol=1e-9, atol=1e-11)
    c = N // 2
    return np.array([occupation(G)[c] for G in Gs]), np.array([pairing(G, c, c + 1) for G in Gs])


def run():
    jobs = [(N, gc, kind, EPS) for N in NS for gc in GAMMA_CS for kind in ("none", "pairing", "on-site")]
    jobs += [(50, gc, "pairing", 2 * EPS) for gc in GAMMA_CS]
    with ProcessPoolExecutor(max_workers=min(20, os.cpu_count() or 1)) as pool:
        return dict(zip(jobs, pool.map(simulate, jobs)))


def analyse(raw):
    res, acc = {}, {}
    for N in NS:
        for gc in GAMMA_CS:
            n0, _ = raw[(N, gc, "none", EPS)]
            for kind in ("pairing", "on-site"):
                n1, p1 = raw[(N, gc, kind, EPS)]
                res[(N, gc, kind)] = {"d_occ": np.abs(n1 - n0), "pair": np.abs(p1)}
    d10 = {gc: [float(res[(N, gc, "pairing")]["d_occ"][-1]) for N in NS] for gc in GAMMA_CS}
    big = [i for i, N in enumerate(NS) if N >= 50]
    acc["N-independence: |d n_c|(t=10), pairing, N>=50, max rel spread"] = float(
        max(np.ptp([d10[gc][i] for i in big]) / np.mean([d10[gc][i] for i in big]) for gc in GAMMA_CS))
    acc["N-independence within 5%"] = acc["N-independence: |d n_c|(t=10), pairing, N>=50, max rel spread"] < 0.05
    acc["|d n_c|(t=10), pairing, N=100, gamma_c = 0, 1, 4"] = [d10[gc][NS.index(100)] for gc in GAMMA_CS]
    acc["Zeno: decreases monotonically with gamma_c"] = bool(np.all(np.diff(acc["|d n_c|(t=10), pairing, N=100, gamma_c = 0, 1, 4"]) < 0))
    onsite = [res[(100, gc, "on-site")]["d_occ"] for gc in GAMMA_CS]
    acc["on-site (charge-0) error independent of gamma_c (max diff)"] = float(max(np.abs(o - onsite[0]).max() for o in onsite))
    for t_check in (2.0, 10.0):
        it = np.searchsorted(T, t_check)
        ratio = []
        for gc in GAMMA_CS:
            n0, _ = raw[(50, gc, "none", EPS)]
            big = np.abs(raw[(50, gc, "pairing", 2 * EPS)][0] - n0)[it]
            small = np.abs(raw[(50, gc, "pairing", EPS)][0] - n0)[it]
            ratio.append(float(big / small))
        acc[f"eps-doubling ratio of |d n_c|(t={t_check:g}), pairing, N=50, gamma_c=0,1,4 (leading order: 4)"] = ratio
    return res, acc


PLOT_CACHE = RESULTS / "e5_free_fermion_plot.npz"


def save_plot_data(res):
    """Arrays of the figure, so that --replot redraws it without the simulations."""
    np.savez_compressed(PLOT_CACHE, **{f"{N}|{gc:g}|{kind}|{key}": res[(N, gc, kind)][key] for N in NS
                                       for gc in GAMMA_CS for kind in ("pairing", "on-site") for key in ("d_occ", "pair")})


def load_plot_data():
    z = np.load(PLOT_CACHE)
    return {(N, gc, kind): {key: z[f"{N}|{gc:g}|{kind}|{key}"] for key in ("d_occ", "pair")} for N in NS
            for gc in GAMMA_CS for kind in ("pairing", "on-site")}


def paper_rate(g):
    """A jump rate of this script in the convention of the manuscript (sigma^z dephasing): a quarter of it."""
    return g / 4


def gamma_text(g):
    """gamma_c of this script as a multiple of J in the manuscript's convention: 0, J/4, J for 0, 1, 4."""
    g = paper_rate(g)
    return "0" if g == 0 else "J" if g == 1 else f"{g:g}J" if g > 1 else f"J/{1 / g:g}"


def gamma_label(g):
    return f"${gamma_text(g)}$" if g else "0"


def plot(res):
    from matplotlib.lines import Line2D
    plt = style()
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 2.3))
    pos = lambda y: np.where(y > 0, y, np.nan)
    ramp = [ORDINAL[0], ORDINAL[2], ORDINAL[3]]
    ax = axes[0]
    for gc, col in zip(GAMMA_CS, ramp):
        ax.semilogy(T, pos(res[(100, gc, "pairing")]["d_occ"]), color=col, lw=1.0)
    ax.semilogy(T, pos(res[(100, 0.0, "on-site")]["d_occ"]), color=CAT[1], ls="--", lw=1.1)
    ax.set_title("(a) error of $n_c$, $N = 100$")
    ax.set_xlabel("$t$ ($1/J$)")
    ax.legend(handles=[Line2D([], [], color=ramp[-1], lw=1.0, label="pairing, $|q| = 2$"),
                       Line2D([], [], color=CAT[1], ls="--", lw=1.1, label="on-site, $q = 0$")], loc="lower right")
    ax = axes[1]
    for gc, col in zip(GAMMA_CS, ramp):
        ax.loglog(NS, [res[(N, gc, "pairing")]["d_occ"][-1] for N in NS], "o-", color=col, label=gamma_label(gc))
    ax.set_title("(b) pairing: $|\\Delta n_c|$ at $t = 10/J$")
    ax.set_xlabel("system size $N$")
    ax.set_xticks(NS)
    ax.set_xticklabels([str(N) for N in NS])
    ax.minorticks_off()
    ax.set_ylim(3e-4, 4e-2)
    ax.text(0.04, 0.66, "flat in $N$: the error is local\nand suppressed by $\\gamma_c$", transform=ax.transAxes,
            va="center", color=MUTED, fontsize=8)
    ax = axes[2]
    for gc, col in zip(GAMMA_CS, ramp):
        ax.semilogy(T, pos(res[(100, gc, "pairing")]["pair"]), color=col, lw=1.0, label=gamma_label(gc))
    ax.set_title("(c) charged observable, $N = 100$")
    ax.set_ylabel("$|\\langle c_c c_{c+1}\\rangle|$")
    ax.set_xlabel("$t$ ($1/J$)")
    ax.set_ylim(top=0.2)
    ax.legend(title="$\\gamma_c$", loc="upper right", ncol=3, columnspacing=0.8)
    fig.tight_layout()
    fig.suptitle(f"E5  free fermions with number dephasing, local rate {paper_rate(GAMMA_LOC):g}J (manuscript "
                 f"convention), imperfection size {EPS}")
    return save_figure(fig, "e5_free_fermion")


if __name__ == "__main__":
    import sys
    if "--replot" in sys.argv:   # figure only, from the arrays saved by the last full run
        print(plot(load_plot_data()))
        sys.exit(0)
    res, acc = analyse(run())
    save_json(RESULTS / "e5_free_fermion.json", {"acceptance": acc})
    save_plot_data(res)
    print(plot(res))
    for k, v in acc.items():
        print(f"{k}: {v}")
