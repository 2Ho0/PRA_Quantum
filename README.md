# Symmetry-resolved error bounds for open quantum simulation

Code, data analysis and results for the manuscript of the same title.

## Aim

The Hamiltonian and the Lindbladian of an analog quantum simulator can be learned from data, and the learning uncertainty can be propagated into rigorous error bars on its predictions. This program, bounded-error quantum simulation, was demonstrated on a trapped-ion simulator by Kraft et al., [PRX 16, 031037 (2026)](https://doi.org/10.1103/s96t-n8tx). Its bounds hold for any perturbation of the learned generator and grow with the evolution time.

This work asks how much two features of real devices tighten these error bars, and which imperfections they leave unprotected:

- a conserved charge, the total magnetization of a U(1)-symmetric simulator, and
- collective dephasing, which acts identically on all qubits.

## Main results

- For initial states and observables of zero charge, symmetry-breaking imperfections, coherent or dissipative, enter the prediction error only at second order. Collective dephasing damps their contribution to all orders, at a rate proportional to the square of the charge.
- Symmetric imperfections, among them incoherent spin flips, enter at first order and are not protected.
- Exact simulations of a six-qubit long-range XY chain check every case of this classification.
- In public dephasing data of twelve trapped ions, coherences of zero charge do not decay, and charged coherences decay with exponents close to the square of their charge.
- In public data of ten trapped ions, a minimal model with U(1)-symmetric couplings and collective dephasing predicts held-out data with an rms error of 0.052 ± 0.002, against 0.118 for a least-squares fit of a larger ansatz with a full dephasing matrix.

## Repository

| Path | Content |
|---|---|
| `src/qerr/` | Python library: Lindblad dynamics, charge sectors, error bounds, Lindbladian learning (integral method), classical shadows, readers for the public data |
| `experiments/` | One script per numerical experiment (E1–E34); each writes its results to `results/` |
| `experiments/matlab/` | MATLAB drawing of the result figures of the manuscript |
| `results/` | Result files (JSON, NPZ) and figures |
| `data/` | Download scripts for the public raw data, which check the md5 checksums |
| `tests/` | pytest suite |
| `docs/` | Research notes, mostly in Korean, including results that are not in the manuscript |

## Scripts behind the manuscript

| Manuscript | Scripts in `experiments/` |
|---|---|
| Sec. IV, Fig. 3 (charge classification) | `e1_charge_anatomy.py` |
| Sec. IV, Fig. 4 (coherent and dissipative imperfections) | `e8_symmetry_classes.py` |
| Sec. IV, Heisenberg-picture bound against the Duhamel bound | `e2_forgetting.py` |
| Sec. V A (re-learned generator, dephasing, U(1)-breaking terms) | `e6_ion_learning.py`, `e6b_j1_uncertainty.py`, `e6_symmetry.py`, `e9_symmetry_data.py`, `e28_claim_checks.py` |
| Sec. V B, Fig. 5 (model selection, ansatz of the form of Kraft et al., calibration, error bands) | `e11_model_selection.py`, `e34_beqs_ansatz.py`, `e15_coverage.py`, `e11i_rms_uncertainty.py` |
| Sec. V C (conserved charge-0 quantities, magnetization statistics of the 51-ion quench) | `e17_neutral_diagnosis.py`, `e6_symmetry.py`, `e19_flip_rate_crosscheck.py`, `e20_flip_models.py` |
| Sec. V D, Fig. 6 (charge dependence of collective dephasing) | `e32_charge_dephasing.py` |
| Repetition over random draws and synthetic realizations | `e33_seed_robustness.py` |

Later scripts read the results of earlier ones, so run them from top to bottom; `e33_seed_robustness.py` also needs `e3_ensemble.py`. `reproduce_all.py` reruns E1–E29 from the raw data, in dependency order, in a fresh clone.

## Reproduce

Python 3.11 or later:

```
pip install numpy scipy matplotlib h5py pytest
python data/fetch_beqs.py           # ten-ion data of Kraft et al.
python data/fetch_mpemba2024.py     # twelve-ion dephasing data of Joshi et al.
python -m pytest -q
cd experiments
python e1_charge_anatomy.py         # and the other scripts of the table; several of them take hours
python matlab_figdata.py            # arrays of Figs. 3-6 -> results/matlab/
matlab -batch "cd matlab; paper_figures"
```

The figures of the manuscript are drawn in MATLAB from the stored results, with no recomputation.

## Data

The raw data are not redistributed here. The download scripts fetch them from Zenodo:

- Kraft et al., ten-ion learning data, [10.5281/zenodo.17750419](https://doi.org/10.5281/zenodo.17750419), CC BY 4.0;
- Joshi et al., [PRL 133, 010402 (2024)](https://doi.org/10.1103/PhysRevLett.133.010402), dephasing data, [10.5281/zenodo.10390690](https://doi.org/10.5281/zenodo.10390690), CC BY 4.0.

The measurement bases of the ten-ion data are not stored in the record. They are inferred from the t = 0 statistics of the two known initial states (`docs/data/beqs-data-notes.md`).
