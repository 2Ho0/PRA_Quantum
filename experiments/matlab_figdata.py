"""Arrays of the manuscript's result figures (Figs. 3-6) for the MATLAB scripts in experiments/matlab/.

Every array is computed exactly as the plot() function of the Python script named below computes it, from the stored
results (no recomputation): values <= 0 on log axes and the points that a script leaves out are NaN.

  Fig. 3  e1_charge_anatomy.py     results/e1_charge_anatomy_plot.npz
  Fig. 4  e8_symmetry_classes.py   results/e8_symmetry_classes.npz
  Fig. 5  e11_model_selection.py   results/e11_model_selection.npz and .json (panels a and b, as printed)
  Fig. 6  e32_paper_figure.py      results/e32_charge_dephasing.json

Run from experiments/:  python matlab_figdata.py   ->  results/matlab/fig{3,4,5,6}_*.mat
Then in MATLAB:          cd experiments/matlab; paper_figures
"""

import json

import numpy as np
from scipy.io import savemat

from common import RESULTS

OUT = RESULTS / "matlab"


def cell(strings):
    """1 x n MATLAB cell array of char."""
    arr = np.empty((1, len(strings)), dtype=object)
    for k, s in enumerate(strings):
        arr[0, k] = s
    return arr


def fig3():
    import e1_charge_anatomy as m
    data = m.load_plot_data()
    obs, per = list(m.OBSERVABLES), list(m.PERTURBATIONS)
    nr, nc, ng, nt = len(obs), len(per), len(m.GAMMA_CS), len(m.T)
    delta = np.full((nr, nc, ng, nt), np.nan)
    bound = np.full((nr, nc, nt), np.nan)
    reach = np.zeros((nr, nc), dtype=bool)
    names = np.empty((nr, nc), dtype=object)
    names[:] = ""
    for r, o in enumerate(obs):
        for c, p in enumerate(per):
            if not m.reachable(m.OBSERVABLES[o][1], p):
                continue
            reach[r, c] = True
            for g, gc in enumerate(m.GAMMA_CS):
                d = data[(gc, p, m.EPS[1], o)]["delta"].copy()
                d[d <= 0] = np.nan
                delta[r, c, g] = d
            bounds = data[(m.GAMMA_CS[-1], p, m.EPS[1], o)]["bounds"]
            name = m.bound_of(bounds)
            b = bounds[name].copy()
            b[b <= 0] = np.nan
            bound[r, c] = b
            names[r, c] = m.BOUND_NAMES[name]
    savemat(OUT / "fig3_charge_classification.mat",
            {"T": m.T, "gammas": np.array(m.GAMMA_CS), "delta": delta, "bound": bound, "reach": reach,
             "bound_name": names, "obs_charge": np.array([m.OBSERVABLES[o][1] for o in obs]),
             "imp_charge": np.array([m.PERTURBATIONS[p][0] for p in per])})


def fig4():
    import e8_symmetry_classes as m
    out = m.load_cache(RESULTS / "e8_symmetry_classes.npz")
    k1, k2 = m.KAPPAS
    gc = 1.0
    i10 = int(np.argmin(np.abs(m.T - m.T_CHECK)))
    pos = [g for g in m.GAMMA_CS if g > 0]
    sym, ch = out[(gc, "bound")][("leakage", k2)]
    savemat(OUT / "fig4_symmetry_classes.mat", {
        "Ta": m.T[1:],
        "leak_a": np.array([np.abs(out[(gc, cls, k2)]["leakage"][1:]) for cls in m.CLASSES]),
        "bound_a": (sym + ch)[1:],
        "pos": np.array(pos),
        "leak_b": np.array([[abs(out[(g, cls, k2)]["leakage"][i10]) for g in pos] for cls in m.CLASSES]),
        "rem_b": np.array([abs(out[(g, "III", k2)]["m_s"][i10] - out[(g, "II", k2)]["m_s"][i10]) for g in pos]),
        "gammas": np.array(m.GAMMA_CS),
        "ratio": np.array([[out[(g, cls, k2)]["leakage"][i10] / out[(g, cls, k1)]["leakage"][i10]
                            for g in m.GAMMA_CS] for cls in m.CLASSES]),
        "ratio_rem": np.array([(out[(g, "III", k2)]["m_s"][i10] - out[(g, "II", k2)]["m_s"][i10])
                               / (out[(g, "IIIh", k2)]["m_s"][i10] - out[(g, "II", k2)]["m_s"][i10])
                               for g in m.GAMMA_CS]),
        "tcheck": float(m.T_CHECK), "gc_a": gc, "kappa_a": float(k2)})


VARIANTS_A = ["W15", "S15", "C15", "X15", "Y15", "Xb15", "Xb30"]  # order and styles of e11 plot(), panel (a)
VARIANTS_B = ["W15", "S15", "X15"]                                # panel (b)


def fig5():
    import e11_model_selection as m
    table = json.loads((RESULTS / "e11_model_selection.json").read_text(encoding="utf-8"))[
        "validation rms (t > 5 ms) by class"]
    names = list(table)
    z = np.load(RESULTS / "e11_model_selection.npz")
    times, data = z["times"], z["data"]
    pred = {v: z[f"pred_{v}"] for v in VARIANTS_B}
    k = {p: i for i, p in enumerate(m.observables())}
    nn = [(i, i + 1) for i in range(m.N - 1)]

    def flipflop(v, s):  # as in e11_model_selection.plot()
        return np.mean([0.5 * (v[s][:, k[((i, "X"), (j, "X"))]] + v[s][:, k[((i, "Y"), (j, "Y"))]]) for i, j in nn],
                       axis=0)

    savemat(OUT / "fig5_model_selection.mat", {
        "rms": np.array([[table[n][v] for v in VARIANTS_A] for n in names]),
        "sem": np.array([table[n]["SEM"] for n in names]),
        "classes": cell(names),  # plain class names of the analysis; paper_figures.m sets the axis labels
        "variants": cell(VARIANTS_A), "variants_b": cell(VARIANTS_B),
        "times": times,
        "ff_data": np.array([flipflop(data, s) for s in (0, 1)]),
        "ff_pred": np.array([[flipflop(pred[v], s) for s in (0, 1)] for v in VARIANTS_B]),
        "window": 1.5})


def fig6():
    res = json.loads((RESULTS / "e32_charge_dephasing.json").read_text(encoding="utf-8"))["per_angle"]
    tags = ("0p2", "0p33", "0p5")
    qs = (0, 2, 3)
    kappa, y = [], []
    for tag in tags:
        D1 = np.array(res[tag]["D"]["1"][1:])
        kappa.append(-np.log(D1))
        rows = []
        for q in qs:
            Dq, sd = np.array(res[tag]["D"][str(q)][1:]), np.array(res[tag]["D_sd"][str(q)][1:])
            ok = Dq > 2 * sd  # as in e32_paper_figure.py: points below twice their bootstrap sd are left out
            rows.append(np.where(ok, -np.log(np.where(ok, Dq, 1.0)), np.nan))
        y.append(rows)
    savemat(OUT / "fig6_charge_dependence.mat", {
        "kappa": np.array(kappa), "y": np.array(y), "q": np.array(qs),
        "r": np.array([[res[tag]["r"][str(q)] for q in qs] for tag in tags]),
        "err": np.array([[1.96 * res[tag]["r_se"][str(q)] for q in qs] for tag in tags]),
        "collective": np.array([0, 4, 9]), "independent": np.array([2, 3]),
        "tilt_pi": np.array([0.2, 0.33, 0.5])})  # tilt angles in units of pi, in the order of tags


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig3, fig4, fig5, fig6):
        f()
        print(f.__name__, "written")
