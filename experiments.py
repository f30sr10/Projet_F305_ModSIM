"""Toutes les expériences du rapport final. Les résultats sont mis en cache dans results/."""
import os, pickle
from common import *

os.makedirs("results", exist_ok=True)
RECOMPUTE = False
def cached(key, fn):
    path = f"results/{key}.pkl"
    if os.path.exists(path) and not RECOMPUTE:
        return pickle.load(open(path, "rb"))
    out = fn(); pickle.dump(out, open(path, "wb")); return out

KEYS = ("Q", "C", "vimp_mean", "vimp_max", "Dmax", "D99", "frac_sat", "Ebar", "gap_min")
N_LIST = [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80, 90, 100, 110, 120, 130, 139]

def S1_all():
    out = {}
    for n in ALL_X:
        p = get_params(n); o = run_S1(p)
        out[n] = {k: o[k] for k in KEYS + ("E", "t")}; out[n]["ve"] = equilibrium_speed(o["se"], p)
        xs, vs = initial_state(CIRC_S1, N_S1, "uniform", 0, perturb=1.0)
        tr = simulate(CIRC_S1, xs, vs, p, **SIM, record_traj=True, traj_every=5)
        out[n].update({k: tr[k] for k in ("traj_t", "traj_x", "traj_v")})
    return out

def S2_all():
    out = {}
    for n in ALL_X:
        p = get_params(n); out[n] = {}
        for N in N_LIST:
            o = run_S2(p, N); out[n][N] = {k: o[k] for k in KEYS}
    return out

def S3_all():
    out = {}
    for n in ALL_X:
        o = run_S3(get_params(n), record_traj=True, traj_every=2)
        out[n] = {k: o[k] for k in ("C", "vimp_mean", "vimp_max", "Dmax", "Dmax_f", "D99", "frac_sat",
                                    "gap_min", "E", "t", "ve", "traj_t", "traj_v")}
    return out

def S3_dense():
    """Validation renforcée (itération 5 de la stratégie 1) : freinage d'urgence à N = 70 et 90."""
    out = {}
    for n in ALL_X:
        out[n] = {}
        for N in (70, 90):
            o = run_S3(get_params(n), N=N)
            out[n][N] = {k: float(o[k][0]) for k in ("C", "gap_min", "Dmax_f")}
    return out

# --- Stratégie 1 : reproduction du journal d'itérations ---------------------------
N_TEST = (30, 50, 70, 90)
def evaluer(p, N_S2=N_TEST, seeds_S2=SEEDS[:5]):
    res = {}
    r1 = run_S1(p); res["S1_debit"] = r1["Q"].mean(); res["S1_Ebar"] = r1["Ebar"].mean(); res["S1_C"] = int(r1["C"].sum())
    for N in N_S2:
        r2 = run_S2(p, N, seeds=seeds_S2)
        res[f"S2_N{N}_debit"] = r2["Q"].mean(); res[f"S2_N{N}_D99"] = r2["D99"].mean()
        res[f"S2_N{N}_Dmax"] = r2["Dmax"].max(); res[f"S2_N{N}_C"] = int(r2["C"].sum())
    r3 = run_S3(p)
    res["S3_freinage_max"] = float(r3["Dmax_f"][0]); res["S3_gap_min"] = float(r3["gap_min"][0]); res["S3_C"] = int(r3["C"][0])
    res["debit_moyen"] = np.mean([res["S1_debit"]] + [res[f"S2_N{N}_debit"] for N in N_S2])
    return res

def strat1_journal():
    rows = []
    rows.append({"etape": "IDM référence (T = 1,5)", **evaluer(get_params("IDM"))})
    for T in (1.2, 1.0, 0.8):                                         # itération 1 : réduire T seul
        rows.append({"etape": f"IDM, T = {T}", "T": T, **evaluer(get_params("IDM", T=T))})
    for Tm in (0.8, 0.7, 0.6, 0.5, 0.4, 0.3):                         # itérations 2 à 4 : grille T_min x k
        for k in (0.0, 0.3, 0.5, 0.7, 1.0):
            rows.append({"etape": "grille", "T_min": Tm, "k": k, **evaluer(get_params("IDM-debit", T_min=Tm, k=k))})
    return rows

# --- Extension 1 : temps de réaction (Cédric) -----------------------------------------------------------------------
TAUS = [0.0, 0.2, 0.3, 0.5, 0.8, 1.0]
def delay_all():
    out = {}
    for n in ALL:
        out[n] = {}
        for tau in TAUS:
            o = run_S2(get_params(n), 50, range(10), tau_react=tau); out[n][tau] = {k: o[k] for k in ("Q", "C", "D99", "Ebar")}
    return out

# --- Extension 2 : trafic mixte (idée de Yassin, refaite sur le moteur commun) --------------------------------------
# « Humains » : IDM avec T = 1,0 s (exploration de la stratégie 1 : bouchons fantômes en S1, sans collision).
# Une fraction des véhicules, répartis régulièrement sur l'anneau S1, suit une de nos trois stratégies.
FRACS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0]
HUMAN = dict(base="IDM", p_base=dict(T=1.0))
def mixed_all():
    out = {}
    for other in DESIGNS:
        out[other] = {}
        for f in FRACS:
            n_av = int(round(f * N_S1)); mask = np.zeros(N_S1, bool)
            if n_av: mask[np.linspace(0, N_S1, n_av, endpoint=False).astype(int)] = True
            o = run_S1(get_params("MIX", other=other, mask=mask, **HUMAN))
            out[other][f] = {k: o[k] for k in ("Q", "C", "D99", "Ebar")}; out[other][f]["n_av"] = n_av
    return out

if __name__ == "__main__":
    import time
    for key, fn in [("S1", S1_all), ("S2", S2_all), ("S3", S3_all), ("S3_dense", S3_dense),
                    ("strat1_journal", strat1_journal), ("delay", delay_all), ("mixed", mixed_all)]:
        t = time.time(); cached(key, fn); print(key, f"{time.time()-t:.0f} s", flush=True)
