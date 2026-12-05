"""E34: an ansatz of the form selected by Kraft et al. for the ten-ion data, learned and validated as in E11
(descriptive, post hoc)

Data: as E6a (measured by Kraft et al., PRX 16, 031037 (2026); Zenodo 10.5281/zenodo.17750419, CC BY 4.0), analysed
here from the public raw shots.
Question: the manuscript compares the minimal model (X15) with this project's baseline W15, which is not the model of
Kraft et al. Their ten-ion model (Sec. III and Fig. 2 of their paper) has long-range couplings J^xx_ij X_i X_j and
J^yy_ij Y_i Y_j with independent parameters, z fields B_i Z_i, local and collective dephasing, and spontaneous emission.
This script learns an ansatz of that form with the E11 pipeline and gives its out-of-sample error.
Ansatz K15:
  Hamiltonian  J^xx_ij and J^yy_ij on all 45 pairs (independent), z fields on all ten ions; no XY or YX couplings and
               no x or y fields
  dephasing    Gamma = gamma_c 11^T + diag(g), g >= 0 (the S15 structure)
  emission     free sigma^- rate per ion (as W15, S15 and C15)
  learning     t <= 1.5 ms, the stored E11 quadrature defects (the C15 reference trajectory in results/e11_stage1.npz),
               bounded least squares as in E11. The regularization and the shot-noise model selection of Kraft et al.
               are not reproduced, so K15 has their form, not their estimate.
Reported (fixed before the run; there is no decision rule, and the numbers go into the manuscript whatever they are):
  - the out-of-sample rms of E11 (all 435 observables, both initial states, 5 < t <= 10 ms) of the K15 point fit, and
    by the E11 charge classes;
  - the same rms for the 12 resamples of E11i and E15 (the first 12 of the E11 bootstrap, seed 2028): mean, sd, min,
    max. A refit with a dephasing eigenvalue beyond 1e6 rad/s counts as diverged and is not simulated (E11i rule);
  - the learned parameters: nearest-neighbour J^xx and J^yy, the anisotropy |J^xx - J^yy| / |J^xx + J^yy| over all
    pairs, gamma_c, the mean local rate, the mean emission rate, the spread of the z fields, the in-window residual.
  As a check of the pipeline, the S15 point fit is refitted with the same defects and compared with the stored one.
Run: `python e34_beqs_ansatz.py` from experiments/ (13 fits of a few seconds, then two simulations of the ten-ion
model per fit, each 5-35 min on one core; resumable: each simulation is kept in results/e34_parts/).
Internally ms and rad/ms; reported in rad/s.
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import lsq_linear  # noqa: E402

from common import RESULTS, save_json  # noqa: E402
from e11_model_selection import N_BOOT, T_VALID, fit_variant, validate_job  # noqa: E402
from e11i_rms_uncertainty import DIVERGED, N_REP, WIN, rms, summary, w15_setup, w15_systems  # noqa: E402
from e6_ion_learning import N, PAIRS, RAD_S, ansatz, gamma_matrix, observables  # noqa: E402
from e6c_validation import charge_classes, combine, load  # noqa: E402

WORKERS = int(os.environ.get("E34_WORKERS", "12"))
PARTS = RESULTS / "e34_parts"


def k15_map(ans):
    """theta = T phi and the lower bounds of phi for K15 (no fixed part: the emission is free)."""
    k = {p: m for m, p in enumerate(ans.h_terms)}
    k0, nd = len(ans.h_terms), len(ans.deph_pairs)
    cols, lower = [], []

    def col(entries, lo=-np.inf):
        c = np.zeros(ans.n_params)
        for m, v in entries:
            c[m] = v
        cols.append(c)
        lower.append(lo)

    for i, j in PAIRS:
        col([(k[((i, "X"), (j, "X"))], 1.0)])
        col([(k[((i, "Y"), (j, "Y"))], 1.0)])
    for i in range(N):
        col([(k[((i, "Z"),)], 1.0)])
    col([(k0 + m, 1.0) for m in range(nd)])  # gamma_c enters every Gamma_ij
    for m, (i, j) in enumerate(ans.deph_pairs):
        if i == j:
            col([(k0 + m, 1.0)], lo=0.0)
    for m in range(len(ans.emission_sites)):
        col([(k0 + nd + m, 1.0)])
    return np.array(cols).T, np.array(lower)


def fit_k15(weights):
    """K15 on one resample of the settings (weights None: the point fit): theta and the in-window rms residual."""
    ans = w15_setup()[1]
    A, y, _ = w15_systems(weights)[1][WIN]
    T, lower = k15_map(ans)
    M = A @ T
    phi = lsq_linear(M, y, bounds=(lower, np.inf), method="bvls", tol=1e-12).x
    return T @ phi, float(np.sqrt(np.mean((M @ phi - y) ** 2)))


def parameters(theta, ans):
    k = {p: m for m, p in enumerate(ans.h_terms)}
    k0 = len(ans.h_terms)
    jxx = np.array([theta[k[((i, "X"), (j, "X"))]] for i, j in PAIRS])
    jyy = np.array([theta[k[((i, "Y"), (j, "Y"))]] for i, j in PAIRS])
    nn = [m for m, (i, j) in enumerate(PAIRS) if j == i + 1]
    gamma_c = float(theta[k0 + N])  # an off-diagonal entry: deph_pairs lists the N diagonal pairs first
    local = theta[k0:k0 + N] - gamma_c
    bz = np.array([theta[k[((i, "Z"),)]] for i in range(N)])
    em = theta[k0 + len(ans.deph_pairs):]
    return {"J^xx nearest-neighbour mean (rad/s)": float(jxx[nn].mean() * RAD_S),
            "J^yy nearest-neighbour mean (rad/s)": float(jyy[nn].mean() * RAD_S),
            "anisotropy |J^xx - J^yy| / |J^xx + J^yy| over all pairs":
                float(np.linalg.norm(jxx - jyy) / np.linalg.norm(jxx + jyy)),
            "gamma_c (rad/s)": gamma_c * RAD_S, "local rates g_i mean (rad/s)": float(local.mean() * RAD_S),
            "local rates g_i max (rad/s)": float(local.max() * RAD_S),
            "emission mean (1/s)": float(em.mean() * RAD_S), "Bz spread (rad/s)": float(bz.std() * RAD_S)}


def part_path(k, s):
    return PARTS / f"k15_{'c' if k is None else f'k{k:02d}'}_s{s}.npy"


def job(spec):
    k, theta, s = spec
    np.save(part_path(k, s), validate_job(("K15", theta, 0.0, s)))
    return k, s


def main():
    t0 = time.time()
    ans = ansatz()
    z11 = np.load(RESULTS / "e11_model_selection.npz")
    check = float(np.max(np.abs(fit_variant("S15", w15_systems(None)[1], ans)[0] - z11["theta_S15"])))
    print(f"S15 point fit reproduced to {check:.2e} rad/ms ({time.time() - t0:.0f} s)", flush=True)
    bases = load()[3]
    rng = np.random.default_rng(2028)  # the E11 bootstrap sequence
    n_set = bases.shape[0]
    weights = [np.bincount(rng.integers(0, n_set, n_set), minlength=n_set).astype(float) for _ in range(N_BOOT)]
    keys = [None] + list(range(N_REP))
    fits = {k: fit_k15(None if k is None else weights[k]) for k in keys}
    eig = {k: np.linalg.eigvalsh(gamma_matrix(th, ans))[[0, -1]] for k, (th, _) in fits.items()}
    bounded = [k for k in keys if np.abs(eig[k]).max() < DIVERGED]
    print(f"K15 fits done, {len(keys) - len(bounded)} of {len(keys)} diverged ({time.time() - t0:.0f} s)", flush=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    specs = [(k, fits[k][0], s) for k in bounded for s in (0, 1) if not part_path(k, s).exists()]
    print(f"{len(specs)} simulations to run on {min(WORKERS, max(len(specs), 1))} workers", flush=True)
    with ProcessPoolExecutor(max_workers=min(WORKERS, max(len(specs), 1))) as pool:
        for k, s in pool.map(job, specs):
            print(f"  K15 {'point fit' if k is None else f'resample {k}'}, state {s + 1} done "
                  f"({time.time() - t0:.0f} s)", flush=True)
    times, data = z11["times"], z11["data"]
    mask = times > T_VALID + 1e-9
    pred = {k: np.array([np.load(part_path(k, s)) for s in (0, 1)]) for k in bounded}
    obs = observables()
    by_class = {}
    for name, coeffs in charge_classes(obs).items():
        d = combine(data, coeffs)[:, mask]
        by_class[name] = {v: float(np.sqrt(np.mean((combine(p, coeffs)[:, mask] - d) ** 2)))
                          for v, p in (("K15", pred.get(None)), ("W15", z11["pred_W15"]), ("S15", z11["pred_S15"]),
                                       ("X15", z11["pred_X15"])) if p is not None}
    boot = [k for k in bounded if k is not None]
    rms_c = rms(pred[None], data, mask) if None in pred else None
    out = {"S15 point fit reproduced (max abs difference, rad/ms)": check,
           "rms over all 435 observables, both states, 5 < t <= 10 ms": {
               "K15": summary([rms(pred[k], data, mask) for k in boot], rms_c) | {
                   "per resample": {str(k): rms(pred[k], data, mask) for k in boot},
                   "diverged resamples": [k for k in range(N_REP) if k not in boot]},
               "for comparison (E11 central fits)": {v: rms(z11[f"pred_{v}"], data, mask)
                                                     for v in ("W15", "S15", "C15", "X15", "Y15", "Xb15")}},
           "rms by charge class, point fits": by_class,
           "K15 learned parameters (point fit)": parameters(fits[None][0], ans) | {
               "in-window rms residual": fits[None][1]},
           "K15 smallest and largest dephasing eigenvalue (rad/s), point fit and resamples":
               {("point fit" if k is None else str(k)): [float(x * RAD_S) for x in eig[k]] for k in keys}}
    save_json(RESULTS / "e34_beqs_ansatz.json", out)
    print("written results/e34_beqs_ansatz.json", flush=True)


if __name__ == "__main__":
    main()
