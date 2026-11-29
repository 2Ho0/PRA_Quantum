"""E2: Heisenberg forgetting bound (Theorem A, Corollaries A.1-A.2, Remark A.3).

Two dissipative settings for the N = 6 XY chain with a generic (all-charge) imperfection:
  (a) U(1)-conserving: local dephasing only. Observables keep a conserved part,
      so the bound grows linearly with slope ||[dH, O_inf]|| (Remark A.3).
  (b) primitive: local dephasing + emission. The observable forgets and the bound saturates.
Both are compared with the BEQS Duhamel bound 2 t ||dH|| ||O||, which grows linearly forever.
"""

import numpy as np

from common import CAT, COL_W, INK, MUTED, RESULTS, save_figure, base_model, neel, ops, random_perturbation, save_json, style
from qerr.bounds import beqs_bias_bound, forgetting_bound, opnorm, osc
from qerr.lindblad import OpenModel, evolve, expect

N, EPS = 6, 0.05
T = np.linspace(0.0, 40.0, 161)
SETTINGS = {"(a) U(1)-conserving: local dephasing 0.3": dict(gamma_loc=0.3, gamma_em=0.0),
            "(b) primitive: local dephasing 0.3 + emission 0.3": dict(gamma_loc=0.3, gamma_em=0.3)}


def run():
    o2, o3 = ops(N, 2), ops(N, 3)
    O = o2["z"] @ o3["z"]
    dH = random_perturbation(N, (0, 1, 2), EPS, seed=7)
    rho0 = neel(N)
    out = {}
    for name, kw in SETTINGS.items():
        model = base_model(N, 0.0, **kw)
        pert = OpenModel(H=model.H + dH, Gamma=model.Gamma, emission=model.emission)
        delta = np.abs(expect(evolve(pert, rho0, T), O) - expect(evolve(model, rho0, T), O))
        fb = forgetting_bound(model, O, dH, T, n_fine=801)
        Os = evolve(model, O, T, heisenberg=True)
        oscs = np.array([osc(Ou) for Ou in Os])
        late_slope = (fb[-1] - fb[np.searchsorted(T, 30.0)]) / (T[-1] - 30.0)
        out[name] = dict(delta=delta, fb=fb, beqs=beqs_bias_bound(T, opnorm(dH), opnorm(O)), osc=oscs,
                         late_slope=late_slope, comm_inf=opnorm(dH @ Os[-1] - Os[-1] @ dH))
    return out


def acceptance(out):
    a, b = out.values()
    ok_order = all(np.all(r["delta"] <= r["fb"] + 1e-9) and np.all(r["fb"] <= r["beqs"] + 1e-9) for r in out.values())
    sat = (b["fb"][-1] - b["fb"][np.searchsorted(T, 30.0)]) / b["fb"][-1]
    slope_match = abs(a["late_slope"] - a["comm_inf"]) / a["comm_inf"]
    return {"observed <= ThmA <= BEQS everywhere": bool(ok_order),
            "(b) saturation: FB(40)-FB(30) < 5% of FB(40)": bool(sat < 0.05), "(b) relative late growth": float(sat),
            "(a) late slope matches ||[dH,O_inf]|| within 10%": bool(slope_match < 0.10),
            "(a) late slope": float(a["late_slope"]), "(a) ||[dH, O_inf]||": float(a["comm_inf"]),
            "BEQS/ThmA at t=40, (a)": float(a["beqs"][-1] / a["fb"][-1]),
            "BEQS/ThmA at t=40, (b)": float(b["beqs"][-1] / b["fb"][-1])}


def plot(out):
    plt = style()
    fig, axes = plt.subplots(3, 1, figsize=(COL_W, 5.0), sharex=True)
    positive = lambda y: np.where(y > 0, y, np.nan)
    titles = ["(a) U(1)-conserving: dephasing $0.3J_0$", "(b) primitive: dephasing and emission $0.3J_0$"]
    for ax, title, r in zip(axes[:2], titles, out.values()):
        # styles shared with e6_symmetry.py and e15_coverage.py: Theorem 1 black solid, Duhamel bound black dashed (audit fix 2026-11-24);
        # for O = Z2 Z3, osc(O) = ||O|| = 1, so the plotted Duhamel bound is 2 t ||dH|| osc(O)
        ax.semilogy(T, positive(r["beqs"]), color=INK, ls="--", lw=1.0,
                    label="Duhamel bound $2t\\|\\delta H\\|\\,$osc$(O)$")
        ax.semilogy(T, positive(r["fb"]), color=INK, lw=1.3, label="Theorem 1")
        ax.semilogy(T, positive(r["delta"]), color=CAT[2], lw=1.0, marker="o", ms=2.5, mfc="white", markevery=8,
                    label="observed $|\\Delta\\langle O\\rangle|$")
        ax.set_ylim(1e-6, 10)
        ax.set_title(title)
        ax.set_ylabel("error in $\\langle Z_2Z_3\\rangle$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    for label, r, ls in zip(("(a) U(1)-conserving", "(b) primitive"), out.values(), ["-", "--"]):
        axes[2].semilogy(T, np.maximum(r["osc"], 1e-12), color=INK, ls=ls, lw=1.1, label=label)
    axes[2].set_title("(c) relaxation of the observable")
    axes[2].set_ylabel("osc$(O_u)$")
    axes[2].set_xlabel("$t$, $u$ ($1/J_0$)")
    axes[2].legend(loc="lower left")
    axes[2].text(0.97, 0.80, "(a) keeps a conserved part:\nosc $\\to$ const $> 0$", ha="right", va="top",
                 transform=axes[2].transAxes, color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.suptitle(f"E2  Heisenberg forgetting bound, N={N}, ‖δH‖={EPS} (all charges), γ_c = 0", y=1.04)
    return save_figure(fig, "e2_forgetting")


if __name__ == "__main__":
    out = run()
    acc = acceptance(out)
    save_json(RESULTS / "e2_forgetting.json", {"acceptance": acc})
    print(plot(out))
    for k, v in acc.items():
        print(f"{k}: {v}")
