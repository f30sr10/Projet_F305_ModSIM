"""Figures du rapport final (reproduites aussi par le notebook)."""
import functools
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from experiments import *

STYLE = ({"figure.dpi": 150, "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "font.family": "DejaVu Sans"})

def styled(fn):
    """Applique le style des figures du rapport sans modifier le style global du notebook."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        with plt.rc_context(STYLE):
            return fn(*a, **k)
    return wrapper
SHORT = {"IDM-debit": "IDM-débit", "SC-ACC": "SC-ACC", "AD-FVD": "AD-FVD", "IDM": "IDM", "OVM": "OVM", "SG-F": "SG-F"}
LAB = {"IDM-debit": "IDM-débit (strat. 1)", "SC-ACC": "SC-ACC (strat. 2)", "AD-FVD": "AD-FVD (strat. 3)", "IDM": "IDM (réf.)",
       "OVM": "OVM (réf.)", "SG-F": "SG-F (alternative)"}
os.makedirs("figures", exist_ok=True)

res_S1 = cached("S1", S1_all); res_S2 = cached("S2", S2_all); res_S3 = cached("S3", S3_all)
jr = pd.DataFrame(cached("strat1_journal", strat1_journal)); res_dl = cached("delay", delay_all); res_mx = cached("mixed", mixed_all)

def agg(n, key):
    a = np.array([mean_ci(res_S2[n][N][key]) for N in N_LIST]); return a[:, 0], a[:, 1]

# ---------------- Figure 1 : évolution de la stratégie 1 ----------------
@styled
def fig_strat1():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.25), gridspec_kw=dict(width_ratios=[1.15, 1, 1.05]))
    ref = jr[jr.etape.str.startswith("IDM")]
    g = jr[jr.etape == "grille"]
    Ts = [1.5, 1.2, 1.0, 0.8]
    ax = axs[0]
    ax.plot(Ts, ref["debit_moyen"], "o--", color=COLORS["IDM"], label="It. 1 : IDM, T fixe")
    for k, c in ((0.0, "#bbbbbb"), (0.7, COLORS["IDM-debit"])):
        gg = g[g.k == k].sort_values("T_min")
        ax.plot(gg["T_min"], gg["debit_moyen"], "o-", color=c, ms=3,
                label="T_eff avec k = 0 (= T fixe)" if k == 0 else "It. 2–4 : T_eff, k = 0,7")
    ax.axvspan(0.25, 0.6, color="red", alpha=0.07); ax.axvline(0.6, color="k", lw=0.8, ls=":")
    ax.text(0.43, 1250, "T_min < 0,6 s :\nexclu (CACC)", ha="center", va="bottom", fontsize=6.2, color="darkred")
    ax.annotate("choix final\n(0,6 ; 0,7)", (0.6, g[(g.T_min == 0.6) & (g.k == 0.7)]["debit_moyen"].iloc[0]), xytext=(1.05, 2450),
                arrowprops=dict(arrowstyle="->", lw=0.7), fontsize=6.5)
    ax.invert_xaxis(); ax.set(xlabel="temps de suivi T ou T_min [s]", ylabel="débit moyen [véh/h]", title="(a) Débit moyen (S1 + S2, N = 30…90)")
    ax.legend(loc="upper left", fontsize=5.8, frameon=False)
    ax = axs[1]
    Tm = sorted(g.T_min.unique(), reverse=True); ks = sorted(g.k.unique())
    M = np.array([[g[(g.T_min == t) & (g.k == k)]["S2_N90_debit"].iloc[0] for k in ks] for t in Tm])
    im = ax.imshow(M, cmap="YlOrBr", aspect="auto", origin="upper")
    for i in range(len(Tm)):
        for j in range(len(ks)):
            ax.text(j, i, f"{M[i,j]/1000:.1f}", ha="center", va="center", fontsize=6, color="k" if M[i, j] < 3200 else "w")
    ax.add_patch(plt.Rectangle((ks.index(0.7) - .5, Tm.index(0.6) - .5), 1, 1, fill=False, ec="b", lw=1.5))
    ax.set_xticks(range(len(ks)), [f"{k:g}" for k in ks]); ax.set_yticks(range(len(Tm)), [f"{t:g}" for t in Tm]); ax.grid(False)
    ax.set(xlabel="k [s/(m/s)]", ylabel="T_min [s]", title="(b) Débit à N = 90 [10³ véh/h]")
    ax = axs[2]
    for k, c in ((0.0, "#bbbbbb"), (0.7, COLORS["IDM-debit"])):
        gg = g[g.k == k].sort_values("T_min")
        ax.plot(gg["T_min"], np.maximum(gg["S1_Ebar"], 1e-4), "o-", color=c, ms=3, label=f"T_eff, k = {k:g}")
    ax.plot(Ts, ref["S1_Ebar"], "o--", color=COLORS["IDM"], label="IDM, T fixe")
    ax.text(0.55, 2.5e-4, "Ē < 10⁻¹² : aucun bouchon", fontsize=6.2, color=COLORS["IDM-debit"], ha="center")
    ax.invert_xaxis(); ax.set(xlabel="T ou T_min [s]", ylabel="Ē (S1)", title="(c) Bouchons fantômes en S1", yscale="log", ylim=(1e-4, 5))
    ax.legend(fontsize=5.8, loc="center left", bbox_to_anchor=(0.2, 0.3), frameon=False)
    plt.tight_layout(w_pad=0.6); plt.savefig("figures/fig1_strategie1.pdf", bbox_inches="tight"); plt.savefig("figures/fig1_strategie1.png", bbox_inches="tight"); plt.close()

# ---------------- Figure 2 : S2 ----------------
@styled
def fig_S2():
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.05))
    for n in ALL:
        for ax, key in zip(axs, ("Q", "C", "D99", "Ebar")):
            m, h = agg(n, key)
            if key == "C": h = np.minimum(h, m)
            ax.plot(N_LIST, m, color=COLORS[n], ls=LS[n], lw=1.3, label=LAB[n], marker="o", ms=1.8)
            ax.fill_between(N_LIST, m - h, m + h, color=COLORS[n], alpha=0.2, lw=0)
    axs[0].set(ylabel="Q [véh/h]", title="(a) Débit Q")
    axs[1].set(ylabel="C par simulation", title="(b) Collisions C", yscale="symlog", ylim=(0, 3e4))
    axs[2].set(ylabel="D99 [m/s²]", title="(c) Décélération D99", yscale="log", ylim=(1e-4, 20))
    axs[3].set(ylabel="Ē", title="(d) Distance à l'équilibre Ē", yscale="log", ylim=(1e-3, 5))
    for ax in axs: ax.set_xlabel("N (véhicules)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07), frameon=False, fontsize=7)
    plt.tight_layout(w_pad=0.4); plt.savefig("figures/fig2_S2.pdf", bbox_inches="tight"); plt.savefig("figures/fig2_S2.png", bbox_inches="tight"); plt.close()

# ---------------- Figure 3 : S1 espace-temps + S3 ----------------
@styled
def fig_S1_S3():
    fig = plt.figure(figsize=(7.2, 3.7)); gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.05], hspace=0.7, wspace=0.22)
    ax = fig.add_subplot(gs[0, :3])
    for n in ALL:
        r = res_S1[n]; ax.semilogy(r["t"], np.maximum(r["E"].mean(axis=0), 1e-12), color=COLORS[n], ls=LS[n], lw=1.3, label=LAB[n])
    ax.axvline(SIM["t_w"], color="k", lw=0.6, ls=":"); ax.text(305, 3e-12, "t_w", fontsize=6)
    ax.set(xlabel="t [s]", ylabel="E(t) (moyenne 20 graines)", title="(a) S1 : distance à l'équilibre", ylim=(1e-12, 10))
    ax.legend(fontsize=5.8, ncol=2, loc="center", bbox_to_anchor=(0.68, 0.45), frameon=False)
    for j, n in enumerate(["AD-FVD", "OVM"]):
        a = fig.add_subplot(gs[0, 3 + j]); tr = res_S1[n]; m = tr["traj_t"] <= 120
        T = np.repeat(tr["traj_t"][m][:, None], N_S1, 1)
        sc = a.scatter(T.ravel(), np.mod(tr["traj_x"][m], CIRC_S1.L).ravel(), c=tr["traj_v"][m].ravel(), s=0.3,
                       cmap="RdYlGn", vmin=0, vmax=V_LIM, rasterized=True)
        a.set_title(("(b) " if j == 0 else "(c) ") + f"S1 {SHORT[n]}" + ("" if j == 0 else " (λ=0)"), fontsize=7.5)
        a.grid(False); a.set_xlabel("t [s]", fontsize=7)
        a.set_yticks([0, 115, 230]); a.set_yticklabels([] if j else ["0", "115", "230 m"], fontsize=6)
    for j, n in enumerate(ALL):
        r = res_S3[n]; a = fig.add_subplot(gs[1, j]); m = (r["traj_t"] >= 195) & (r["traj_t"] <= 330)
        im = a.imshow(r["traj_v"][m].T, aspect="auto", origin="lower", cmap="RdYlGn", vmin=0, vmax=V_LIM, extent=[195, 330, 0, N_S3])
        a.set_title(f"({'defgh'[j]}) S3 – {SHORT[n]}", fontsize=7.5); a.grid(False); a.set_xlabel("t [s]", fontsize=7)
        if j == 0: a.set_ylabel("n° véhicule\n(0 = freineur)", fontsize=7)
        else: a.set_yticklabels([])
    cb = fig.colorbar(im, ax=fig.axes, shrink=0.75, pad=0.015); cb.set_label("vitesse [m/s]")
    plt.savefig("figures/fig3_S1_S3.pdf", bbox_inches="tight"); plt.savefig("figures/fig3_S1_S3.png", bbox_inches="tight"); plt.close()

# ---------------- Figure 4 : Pareto + extensions ----------------
def pareto_front(pts):
    pts = np.asarray(pts); idx = []
    for i, (q, d) in enumerate(pts):
        if not np.any((pts[:, 0] >= q) & (pts[:, 1] <= d) & ((pts[:, 0] > q) | (pts[:, 1] < d))): idx.append(i)
    return idx

def pareto_panel(ax, pts, title, ylab, log=True):
    floor = 1e-4; safe = [i for i, r in enumerate(pts) if not r["coll"]]
    fr = [safe[i] for i in pareto_front([(pts[i]["Q"], pts[i]["D"]) for i in safe])]
    for i, r in enumerate(pts):
        y = max(r["D"], floor)
        ax.scatter(r["Q"], y, s=40, marker="X" if r["coll"] else "o", color="red" if r["coll"] else COLORS[r["name"]],
                   edgecolor="k", lw=0.5, zorder=3, alpha=0.55 if r["name"] == "SG-F" else 1)
        ax.annotate(SHORT[r["name"]] + (" (collisions)" if r["coll"] else ""), (r["Q"], y), xytext=(4, 3), textcoords="offset points", fontsize=6)
    f = sorted(fr, key=lambda i: pts[i]["Q"])
    if len(f) > 1: ax.step([pts[i]["Q"] for i in f], [max(pts[i]["D"], floor) for i in f], "k--", where="post", lw=0.8)
    ax.set(xlabel="Q moyen S2, N ≤ 100 [véh/h]", ylabel=ylab, title=title)
    if log: ax.set_yscale("log")

@styled
def fig_pareto_ext():
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.25))
    NA = [N for N in N_LIST if N <= 100]
    pts1, pts2 = [], []
    for n in ALL_X:
        q = np.mean([res_S2[n][N]["Q"].mean() for N in NA]); coll = bool(sum(res_S2[n][N]["C"].sum() for N in NA) > 0)
        pts1.append(dict(name=n, Q=q, D=np.mean([res_S2[n][N]["D99"].mean() for N in NA]), coll=coll))
        pts2.append(dict(name=n, Q=q, D=float(res_S3[n]["Dmax_f"][0]), coll=coll or res_S3[n]["C"][0] > 0))
    pareto_panel(axs[0], pts1, "(a) Pareto Q / D99 (S2)", "D99 moyen [m/s²]")
    pareto_panel(axs[1], pts2, "(b) Pareto Q / urgence (S3)", "Dmax suiveurs S3 [m/s²]", log=False)
    ax = axs[2]
    for n in ALL:
        ax.plot(TAUS, [res_dl[n][t]["C"].mean() for t in TAUS], color=COLORS[n], ls=LS[n], marker="o", ms=2.5, lw=1.2, label=SHORT[n])
    ax.set(xlabel="temps de réaction τ [s]", ylabel="collisions (S2, N = 50)", title="(c) Ext. 1 : temps de réaction", yscale="symlog")
    ax.set_ylim(0, 1e4)
    ax.legend(fontsize=5.5, loc="upper left", frameon=False)
    ax = axs[3]; fr = [100 * f for f in FRACS]
    for n in DESIGNS:
        ax.plot(fr, [max(res_mx[n][f]["D99"].mean(), 1e-3) for f in FRACS], "o-", color=COLORS[n], ms=2.5, lw=1.2, label=SHORT[n])
    ax.set(xlabel="% de véhicules équipés", ylabel="D99 [m/s²] (S1)", title="(d) Ext. 2 : trafic mixte", yscale="log")
    ax.legend(fontsize=5.8, loc="lower left")
    plt.tight_layout(w_pad=0.5); plt.savefig("figures/fig4_pareto_ext.pdf", bbox_inches="tight"); plt.savefig("figures/fig4_pareto_ext.png", bbox_inches="tight"); plt.close()

if __name__ == "__main__":
    fig_strat1(); fig_S2(); fig_S1_S3(); fig_pareto_ext(); print("figures ok")
