"""Configuration et fonctions d'expérience communes (utilisées par le notebook final)."""
import numpy as np
from scipy import stats
from circuit_template import *

SIM   = dict(dt=0.1, t_end=600.0, t_w=300.0, scheme="heun")
SEEDS = list(range(20))
EPS   = (0.1, 0.05, 0.02)
DESIGNS, REFS = ["IDM-debit", "SC-ACC", "AD-FVD"], ["IDM", "OVM"]
ALL = DESIGNS + REFS
ALL_X = ALL + ["SG-F"]          # SG-F : piste alternative pour la stratégie 1 (non retenue)
COLORS = {"IDM-debit": "#d95f02", "SC-ACC": "#1b9e77", "AD-FVD": "#7570b3", "IDM": "#444444",
          "OVM": "#e7298a", "SG-F": "#a6761d"}
LS = {"IDM-debit": "-", "SC-ACC": "-", "AD-FVD": "-", "IDM": "--", "OVM": ":", "SG-F": "-."}
CIRC_S1, CIRC_STAD = make_circle(230.0), make_stadium()
N_S1, N_S3 = 22, 40
BRAKE = dict(vehicle=0, t_start=200.0, duration=3.0)

def run_S1(p, seeds=SEEDS, **kw):
    xs, vs = zip(*[initial_state(CIRC_S1, N_S1, "uniform", s, perturb=1.0) for s in seeds])
    return simulate(CIRC_S1, np.array(xs), np.array(vs), p, **{**SIM, **kw})

def run_S2(p, N, seeds=SEEDS, **kw):
    xs, vs = zip(*[initial_state(CIRC_STAD, N, "random", s) for s in seeds])
    return simulate(CIRC_STAD, np.array(xs), np.array(vs), p, **{**SIM, **kw})

def run_S3(p, N=N_S3, **kw):
    x, v, se, ve = uniform_equilibrium_state(CIRC_STAD, N, p)
    out = simulate(CIRC_STAD, x, v, p, **{**SIM, "t_w": 200.0, "brake_event": BRAKE, **kw})
    out["ve"] = ve
    return out

def mean_ci(x, conf=0.95):
    x = np.asarray(x, float); n = len(x)
    if n < 2: return float(x.mean()), 0.0
    return float(x.mean()), float(stats.t.ppf(0.5 + conf / 2, n - 1) * x.std(ddof=1) / np.sqrt(n))

def pm(x, d=2):
    m, h = mean_ci(x); return f"{m:.{d}f} ± {h:.{d}f}"
