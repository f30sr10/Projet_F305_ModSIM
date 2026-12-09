from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path
from scipy.interpolate import splev, splprep
import pandas as pd

LANE_WIDTH = 3.5      # largeur d'une voie [m]
MEDIAN_WIDTH = 3.0    # largeur du terre-plein central [m]
N_LANES = 2           # nombre de voies par sens
VEH_LENGTH = 5.0      # longueur d'un véhicule [m]
VEH_WIDTH = 1.9       # largeur d'un véhicule [m]

# demi-largeur totale de la route (de l'axe jusqu'au bord extérieur)
HALF_ROAD = MEDIAN_WIDTH / 2 + N_LANES * LANE_WIDTH


def lane_offset(direction, lane):
    """Décalage latéral (signé) du centre d'une voie par rapport à l'axe du circuit."""
    d = MEDIAN_WIDTH / 2 + (np.asarray(lane) + 0.5) * LANE_WIDTH
    return -np.asarray(direction) * d

class Circuit:
    """Courbe fermée paramétrée par l'abscisse curviligne s dans [0, L)."""
    def __init__(self, xy, smoothing=0.0, n_samples=4000):
        xy = np.asarray(xy, dtype=float)
        if np.allclose(xy[0], xy[-1]):
            xy = xy[:-1]

        tck, _ = splprep([xy[:, 0], xy[:, 1]], s=smoothing * len(xy), per=1)
        u = np.linspace(0, 1, n_samples, endpoint=False)
        dx, dy = splev(u, tck, der=1)
        s_of_u = np.concatenate([[0], np.cumsum(np.hypot(dx, dy)) / n_samples])
        self.L = s_of_u[-1]
        self.s_grid = np.linspace(0, self.L, n_samples, endpoint=False)
        u_grid = np.interp(self.s_grid, s_of_u, np.append(u, 1.0))
        x, y = splev(u_grid, tck)
        dx, dy = splev(u_grid, tck, der=1)
        ddx, ddy = splev(u_grid, tck, der=2)
        self.x = np.asarray(x)
        self.y = np.asarray(y)
        self.heading = np.unwrap(np.arctan2(dy, dx))
        self.kappa = (np.asarray(dx) * ddy - np.asarray(dy) * ddx) / np.hypot(dx, dy) ** 3

    def _lookup(self, table, s):
        """Valeur de 'table' en s (périodique : s et s+L sont le même point)."""
        return np.interp(np.mod(s, self.L), self.s_grid, table, period=self.L)

    def heading_at(self, s):
        """Angle de la tangente en s. On interpole cos et sin séparément
        pour éviter le saut entre +pi et -pi."""
        return np.arctan2(self._lookup(np.sin(self.heading), s), self._lookup(np.cos(self.heading), s))

    def curvature(self, s):
        """Courbure en s (> 0 si le circuit tourne à gauche)."""
        return self._lookup(self.kappa, s)

    def position(self, s, d=0.0):
        """Point (x, y) à l'abscisse s, décalé latéralement de d (gauche > 0)."""
        theta = self.heading_at(s)
        x = self._lookup(self.x, s) - d * np.sin(theta)
        y = self._lookup(self.y, s) + d * np.cos(theta)
        return x, y

    def lane_metric(self, s, d):
        """Longueur d'une voie décalée de d, par unité de longueur de l'axe : 1 - kappa*d."""
        return 1.0 - self.curvature(s) * d

    def min_radius(self):
        """Plus petit rayon de courbure du circuit."""
        return 1.0 / np.abs(self.kappa).max()

def make_circle(length=600.0):
    R = length / (2 * np.pi)
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    points = np.c_[R * np.cos(t), R * np.sin(t)]
    return Circuit(points)


def make_stadium(straight=300.0, radius=60.0):
    t = np.linspace(-np.pi / 2, np.pi / 2, 40, endpoint=False)
    xs = np.linspace(-straight / 2, straight / 2, 40, endpoint=False)
    bas = np.c_[xs, -radius * np.ones_like(xs)]
    droite = np.c_[straight / 2 + radius * np.cos(t), radius * np.sin(t)]
    haut = np.c_[-xs, radius * np.ones_like(xs)]
    gauche = np.c_[-straight / 2 - radius * np.cos(t), -radius * np.sin(t)]
    return Circuit(np.vstack([bas, droite, haut, gauche]))


def load_csv(path, smoothing=1.0):
    xy = np.loadtxt(path, delimiter=",", comments="#", usecols=(0, 1))
    return Circuit(xy, smoothing)

def place_vehicles(circuit, n_per_lane, layout="uniform", min_gap=2.0, seed=0):
    rng = np.random.default_rng(seed)
    L = circuit.L
    pas = VEH_LENGTH + min_gap

    if n_per_lane * pas > L:
        raise ValueError("Trop de véhicules pour ce circuit")

    s_all, lane_all, dir_all = [], [], []

    for direction in (+1, -1):
        for lane in range(N_LANES):
            if layout == "uniform":
                s = np.linspace(0, L, n_per_lane, endpoint=False)
                s = s + 0.5 * lane * L / n_per_lane
            elif layout == "random":
                espace_libre = L - n_per_lane * pas
                coupures = np.sort(rng.uniform(0, espace_libre, n_per_lane))
                s = coupures + np.arange(n_per_lane) * pas
                s = s + rng.uniform(0, L)
            elif layout == "platoon":
                s = np.arange(n_per_lane) * pas
            else:
                raise ValueError(f"Layout inconnu : {layout}")
            s_all.append(np.mod(s, L))
            lane_all.append(np.full(n_per_lane, lane))
            dir_all.append(np.full(n_per_lane, direction))
    s = np.concatenate(s_all)
    return {"s": s, "v": np.zeros_like(s), "lane": np.concatenate(lane_all), "direction": np.concatenate(dir_all)}

def neighbours(veh, L, lane=None):
    s, direction = veh["s"], veh["direction"]
    N = len(s)
    lane = veh["lane"] if lane is None else np.asarray(lane)
    dist_avant = np.mod(direction[:, None] * (s[None, :] - s[:, None]), L)
    candidat = (direction[:, None] == direction[None, :]) & (veh["lane"][None, :] == lane[:, None])
    candidat[np.arange(N), np.arange(N)] = False
    devant = np.where(candidat, dist_avant, np.inf)
    derriere = np.where(candidat, np.mod(-dist_avant, L), np.inf)
    leader = devant.argmin(axis=1)
    follower = derriere.argmin(axis=1)
    gap_front = devant.min(axis=1) - VEH_LENGTH
    gap_back = derriere.min(axis=1) - VEH_LENGTH
    vide = ~candidat.any(axis=1)
    leader[vide] = -1
    follower[vide] = -1
    return leader, gap_front, follower, gap_back

def vehicle_colors(veh, color_by, v_max):
    if color_by == "speed":
        norm = plt.Normalize(0, v_max)
        return plt.cm.RdYlGn(norm(veh["v"])), norm
    if color_by == "lane":
        orange, bleu = [0.9, 0.5, 0.1, 1], [0.2, 0.5, 0.9, 1]
        return np.where((veh["lane"] == 0)[:, None], [orange], [bleu]), None
    rouge, bleu = [0.85, 0.2, 0.2, 1], [0.2, 0.3, 0.85, 1]
    return np.where((veh["direction"] > 0)[:, None], [rouge], [bleu]), None

def band_path(circuit, d_in, d_out, k):
    """Anneau fermé entre les courbes décalées de d_in*k et d_out*k."""
    s = circuit.s_grid
    x_ext, y_ext = circuit.position(s, d_out * k)
    x_int, y_int = circuit.position(s, d_in * k)
    verts = np.vstack([np.c_[x_ext, y_ext], [[x_ext[0], y_ext[0]]], np.c_[x_int[::-1], y_int[::-1]], [[x_int[-1], y_int[-1]]]])
    codes = ([Path.MOVETO] + [Path.LINETO] * (len(s) - 1) + [Path.CLOSEPOLY]) * 2
    return Path(verts, codes)


def draw_road(ax, circuit, k):
    s = circuit.s_grid
    for sign in (+1, -1):
        bande = band_path(circuit, sign * MEDIAN_WIDTH / 2, sign * HALF_ROAD, k)
        ax.add_patch(PathPatch(bande, fc="0.55", ec="none", zorder=0))
        ax.plot(*circuit.position(s, sign * HALF_ROAD * k), "w-", lw=1, zorder=1)
        ax.plot(*circuit.position(s, sign * MEDIAN_WIDTH / 2 * k), "w-", lw=1, zorder=1)
        for lane in range(1, N_LANES):
            d = sign * (MEDIAN_WIDTH / 2 + lane * LANE_WIDTH) * k
            ax.plot(*circuit.position(s, d), color="w", ls=(0, (4, 6)), lw=0.8, zorder=1)
    median = band_path(circuit, -MEDIAN_WIDTH / 2, MEDIAN_WIDTH / 2, k)
    ax.add_patch(PathPatch(median, fc="#6a9f58", ec="none", zorder=0))
    arrow_len = min(0.04 * circuit.L, 2.5 * HALF_ROAD * k)
    for direction in (+1, -1):
        d = lane_offset(direction, 0.5) * k
        x0, y0 = circuit.position(0.0, d)
        x1, y1 = circuit.position(direction * arrow_len, d)
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color="k", lw=1.5), zorder=5)

def draw_vehicles(ax, circuit, veh, colors, k, label_cars=False):
    s, direction, lane = veh["s"], veh["direction"], veh["lane"]
    s_centre = s - direction * VEH_LENGTH / 2
    xc, yc = circuit.position(s_centre, lane_offset(direction, lane) * k)
    theta = circuit.heading_at(s_centre) + np.where(direction > 0, 0.0, np.pi)
    zoom_veh = max(1.0, k * 0.8)
    coins = 0.5 * zoom_veh * np.array([[-VEH_LENGTH, -VEH_WIDTH],
                                       [ VEH_LENGTH, -VEH_WIDTH],
                                       [ VEH_LENGTH,  VEH_WIDTH],
                                       [-VEH_LENGTH,  VEH_WIDTH]])

    for i in range(len(s)):
        R = np.array([[np.cos(theta[i]), -np.sin(theta[i])], [np.sin(theta[i]),  np.cos(theta[i])]])
        coins_i = coins @ R.T + [xc[i], yc[i]]
        ax.add_patch(Polygon(coins_i, closed=True, fc=colors[i], ec="k", lw=0.5, zorder=3))
        if label_cars:
            ax.annotate(str(i), (xc[i], yc[i]), fontsize=6, ha="center", va="center", zorder=4)

def finish_plot(ax, circuit, veh, color_by, norm, title):
    if color_by == "speed":
        if not hasattr(ax, "_cbar"):
            ax._cbar = ax.figure.colorbar(plt.cm.ScalarMappable(cmap="RdYlGn", norm=norm), ax=ax, shrink=0.5, label="vitesse [m/s]")
    elif color_by == "direction":
        ax.plot([], [], "s", color=[0.85, 0.2, 0.2], mec="k", label="sens +1")
        ax.plot([], [], "s", color=[0.2, 0.3, 0.85], mec="k", label="sens -1")
        ax.legend(loc="upper right", fontsize=8)
    elif color_by == "lane":
        ax.plot([], [], "s", color=[0.9, 0.5, 0.1], mec="k", label="voie 0 (gauche)")
        ax.plot([], [], "s", color=[0.2, 0.5, 0.9], mec="k", label="voie 1 (droite)")
        ax.legend(loc="upper right", fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title or f"L = {circuit.L:.0f} m, {len(veh['s'])} véhicules, 2 x {N_LANES} voies")


def plot_schematic(circuit, veh, color_by, v_max, ax, title):
    ax.plot(np.append(circuit.x, circuit.x[0]), np.append(circuit.y, circuit.y[0]), color="0.6", lw=7, solid_capstyle="round", zorder=0)
    ax.plot(circuit.x, circuit.y, color="#6a9f58", lw=1, zorder=1)
    s, direction = veh["s"], veh["direction"]
    x, y = circuit.position(s, lane_offset(direction, veh["lane"]))
    angle = np.degrees(circuit.heading_at(s)) + np.where(direction > 0, 0, 180) - 90
    colors, norm = vehicle_colors(veh, color_by, v_max)
    for i in range(len(s)):
        ax.plot(x[i], y[i], marker=(3, 0, angle[i]), ms=7, color=colors[i], mec="k", mew=0.5, zorder=3)
    finish_plot(ax, circuit, veh, color_by, norm, title)
    ax.text(0.01, 0.01, "vue schématique (voies pas à l'échelle) : utiliser zoom pour les voir", transform=ax.transAxes, fontsize=8, color="0.4")
    return ax

def plot_state(circuit, veh, color_by="direction", v_max=30.0, ax=None, title="", label_cars=False, zoom=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(15, 12))
    ax.clear()
    taille = max(np.ptp(circuit.x), np.ptp(circuit.y))
    k_voulu = taille / 250.0
    k_max = 0.8 * circuit.min_radius() / HALF_ROAD
    if zoom:
        k, schematique = 1.0, False
    else:
        k = max(1.0, min(k_voulu, k_max))
        schematique = k_voulu > 2 * k
    if schematique:
        return plot_schematic(circuit, veh, color_by, v_max, ax, title)
    draw_road(ax, circuit, k)
    colors, norm = vehicle_colors(veh, color_by, v_max)
    draw_vehicles(ax, circuit, veh, colors, k, label_cars)
    finish_plot(ax, circuit, veh, color_by, norm, title)
    if k > 1:
        ax.text(0.01, 0.01, f"largeur de la route dessinée x{k:.1f} (visuel uniquement)", transform=ax.transAxes, fontsize=8, color="0.4")
    if zoom:
        ax.set_xlim(zoom[0], zoom[1])
        ax.set_ylim(zoom[2], zoom[3])
    else:
        ax.autoscale_view()
    return ax


def zoom_box(circuit, s, half_width=60.0):
    """Fenêtre carrée (x0, x1, y0, y1) centrée sur l'abscisse s."""
    x, y = circuit.position(s)
    return (x - half_width, x + half_width, y - half_width, y + half_width)

def print_neighbours_table(veh, L):
    """Tableau des voisins de chaque véhicule (voie propre et voie adjacente)."""
    leader, gap, follower, gap_back = neighbours(veh, L)
    leader_adj, gap_adj, _, _ = neighbours(veh, L, lane=1 - veh["lane"])

    df = pd.DataFrame({
        "sens": veh["direction"],
        "voie": veh["lane"],
        "s [m]": veh["s"],
        "v [m/s]": veh["v"],
        "leader": leader,
        "gap avant [m]": gap,
        "suiveur": follower,
        "gap arrière [m]": gap_back,
        "leader autre voie": leader_adj,
        "gap autre voie [m]": gap_adj,
    })
    df.index.name = "i"

    df["_pos"] = df["sens"] * df["s [m]"]
    df = df.sort_values(["sens", "voie", "_pos"], ascending=[False, True, True]).drop(columns="_pos")
    df = df.replace(np.inf, np.nan)
    cols_gap = ["gap avant [m]", "gap arrière [m]", "gap autre voie [m]"]
    return (df.style.format({"s [m]": "{:.1f}", "v [m/s]": "{:.1f}", **{c: "{:.1f}" for c in cols_gap}}, na_rep="—")
   
.background_gradient(subset=cols_gap, cmap="RdYlGn", vmin=0, vmax=60).set_caption("Voisins de chaque véhicule (gap = pare-chocs à pare-chocs)"))


# =============================================================================
#  PARTIE AJOUTÉE PAR LE GROUPE : stratégies, intégrateur, simulateur
# =============================================================================
#  Les fonctions fournies ci-dessus (Circuit, place_vehicles, plot_state, ...)
#  sont inchangées. Tout ce qui suit est ajouté pour le projet.
#
#  Convention (modèle à une voie, anneau fermé) :
#    * les véhicules sont rangés dans l'ordre de circulation : le leader du
#      véhicule n est le véhicule n+1 (indices cycliques, le leader du dernier
#      est le véhicule 0 « un tour plus loin ») ;
#    * les positions x_n sont NON repliées modulo L (utile pour le débit Q) ;
#    * comme les dépassements sont impossibles (règle de collision : le suiveur
#      est replacé derrière son leader), l'ordre est invariant : il n'est donc
#      pas nécessaire de trier à chaque pas de temps ;
#    * tous les tableaux peuvent avoir une forme (N,) ou (R, N) : on simule
#      ainsi R réalisations indépendantes en parallèle (vectorisation NumPy).
# =============================================================================

A_MAX = 3.0      # accélération maximale imposée par le simulateur [m/s^2]
B_MAX = 9.0      # décélération maximale imposée par le simulateur [m/s^2]
V_LIM = 30.0     # vitesse limite [m/s]
EPS_GAP = 1e-9   # tolérance numérique pour détecter s_n < 0

# ----------------------------------------------------------------------------
#  Stratégies  f(s, v, dv)   (formules détaillées dans le notebook)
# ----------------------------------------------------------------------------

def _f_sgf(s, v, dv, p):
    """SG-F (Safe-Gap Flow) : vitesse sûre de type Gipps, version différentiable.
    v_safe = -b*theta + sqrt((b*theta)^2 + v_l^2 + 2 b (s - s0)),  f = (min(v0, v_safe) - v)/t_rel
    """
    v_l = np.maximum(v + dv, 0.0)
    bt = p["b"] * p["theta"]
    net = np.maximum(s - p["s0"], 0.0)
    v_safe = -bt + np.sqrt(bt * bt + v_l * v_l + 2.0 * p["b"] * net)
    return (np.minimum(p["v0"], v_safe) - v) / p["trel"]


def _f_scacc(s, v, dv, p):
    """SC-ACC (Soft-Comfort ACC) : PD à écart temporel constant, saturé en douceur
    + terme d'urgence activé seulement si la décélération requise dépasse b_c."""
    g = p["ks"] * (s - p["s0"] - p["T"] * v) + p["kv"] * dv
    f_pd = np.where(g > 0.0,
                    p["a_c"] * np.tanh(g / p["a_c"]),
                    p["b_c"] * np.tanh(g / p["b_c"]))
    b_req = np.maximum(-dv, 0.0) ** 2 / (2.0 * np.maximum(s - p["s_m"], 0.05))
    f_em = -p["kappa"] * np.maximum(b_req - p["b_c"], 0.0)
    return f_pd + f_em


def _f_adfv(s, v, dv, p):
    """AD-FVD (Adaptive-Damping Full Velocity Difference) :
    f = kappa (V(s) - v) + lambda(s) dv,  lambda(s) = lam0 + lam1 * s_ref/(s + s_ref)."""
    V = p["Vp"] * np.tanh(np.maximum(s - p["s0"], 0.0) / p["sd"])
    lam = p["lam0"] + p["lam1"] * p["s_ref"] / (np.maximum(s, 0.0) + p["s_ref"])
    return p["kappa"] * (V - v) + lam * dv


def _f_idm(s, v, dv, p):
    """IDM (Treiber, Hennecke, Helbing 2000) — référence de la littérature."""
    s_star = p["s0"] + v * p["T"] - v * dv / (2.0 * np.sqrt(p["a"] * p["b"]))
    s_eff = np.maximum(s, 0.1)
    return p["a"] * (1.0 - (v / p["v0"]) ** p["delta"] - (np.maximum(s_star, 0.0) / s_eff) ** 2)


def _f_idm_debit(s, v, dv, p):
    """IDM-débit (stratégie 1) : IDM (Treiber et al., 2000) avec temps de suivi adaptatif.
    T_eff = T_min + k * max(0, -dv)   (T grandit seulement si le leader se rapproche)
    s*    = s0 + v T_eff - v dv / (2 sqrt(a b))
    f     = a [1 - (v/v0)^delta - (s*/s)^2]
    """
    T_eff = p["T_min"] + p["k"] * np.maximum(0.0, -dv)                         # <- NOUVEAU
    s_star = p["s0"] + v * T_eff - v * dv / (2.0 * np.sqrt(p["a"] * p["b"]))  # <- T remplacé par T_eff
    s_eff = np.maximum(s, 0.1)
    return p["a"] * (1.0 - (v / p["v0"]) ** p["delta"] - (np.maximum(s_star, 0.0) / s_eff) ** 2)


def _f_ovm(s, v, dv, p):
    """OVM (Bando et al. 1995) — référence instable (ondes stop-and-go)."""
    V = p["Vp"] * np.tanh(np.maximum(s - p["s0"], 0.0) / p["sd"])
    return p["kappa"] * (V - v)


def _f_mix(s, v, dv, p):
    """Trafic mixte (extension) : chaque véhicule suit la stratégie p['base'] ou,
    si p['mask'][n] est vrai, la stratégie p['other']. p['mask'] : tableau (N,) de booléens."""
    a_base = STRATEGIES[p["base"]](s, v, dv, {**DEFAULTS[p["base"]], **p.get("p_base", {})})
    a_oth = STRATEGIES[p["other"]](s, v, dv, {**DEFAULTS[p["other"]], **p.get("p_other", {})})
    return np.where(np.asarray(p["mask"], bool), a_oth, a_base)


STRATEGIES = {"IDM-debit": _f_idm_debit, "SC-ACC": _f_scacc, "AD-FVD": _f_adfv,
              "SG-F": _f_sgf, "IDM": _f_idm, "OVM": _f_ovm, "MIX": _f_mix}

# Paramètres par défaut (fixés une fois pour toutes ; justification dans le notebook)
DEFAULTS = {
    # IDM-débit (stratégie 1, débit sous contrainte de sécurité) : mêmes paramètres que l'IDM, sauf T remplacé par
    #        T_min [s] temps de suivi quand le leader ne se rapproche pas ;
    #        k [s/(m/s)] augmentation du temps de suivi par m/s de rapprochement du leader.
    "IDM-debit": dict(a=1.0, b=1.5, v0=30.0, T_min=0.6, k=0.7, s0=2.0, delta=4.0),
    # SG-F : theta [s] écart temporel visé, s0 [m] marge à l'arrêt, b [m/s^2] freinage anticipé du leader,
    #        trel [s] temps de relaxation, v0 [m/s] vitesse de croisière
    "SG-F":   dict(b=9.0, theta=0.6, trel=0.2, s0=1.0, v0=30.0),
    # SC-ACC : ks [1/s^2], kv [1/s] gains du PD ; T [s] écart temporel ; s0 [m] ; a_c, b_c [m/s^2] bornes de confort ;
    #          kappa [-] gain d'urgence ; s_m [m] marge de l'estimateur de freinage requis
    "SC-ACC": dict(ks=0.2, kv=0.9, T=1.8, s0=2.0, a_c=1.5, b_c=2.5, kappa=4.0, s_m=2.0),
    # AD-FVD : Vp [m/s], sd [m], s0 [m] fonction de vitesse optimale ; kappa [1/s] sensibilité ;
    #          lam0, lam1 [1/s] amortissement sur dv ; s_ref [m] échelle de l'amortissement adaptatif
    "AD-FVD": dict(Vp=25.0, sd=16.0, s0=2.0, kappa=0.8, lam0=1.2, lam1=1.6, s_ref=10.0),
    # IDM (Treiber et al. 2000), paramètres « manuel » : non ajustés
    "IDM":    dict(a=1.0, b=1.5, v0=30.0, T=1.5, s0=2.0, delta=4.0),
    # OVM = AD-FVD sans terme d'amortissement (lam0 = lam1 = 0) : ablation / référence instable
    "OVM":    dict(Vp=25.0, sd=16.0, s0=2.0, kappa=0.8),
    # MIX (extension trafic mixte) : base / other = noms de stratégies, mask = véhicules qui suivent `other`
    "MIX":    dict(base="OVM", other="AD-FVD", mask=None),
}


def get_params(name, **override):
    """Dictionnaire complet de paramètres pour la stratégie `name`."""
    p = dict(type=name, a_max=A_MAX, b_max=B_MAX, v_lim=V_LIM, l=VEH_LENGTH)
    p.update(DEFAULTS[name])
    p.update(override)
    return p


def acceleration(gap, v, dv, params):
    """Accélération f(s, v, dv) du modèle params['type'], saturée dans [-b_max, a_max].
    Vectorisé NumPy : gap, v, dv sont des tableaux de même forme."""
    typ = params.get("type", "IDM")
    if typ not in STRATEGIES:
        raise ValueError(f"Stratégie inconnue : {typ}")
    p = {**DEFAULTS[typ], **params}
    a = STRATEGIES[typ](gap, v, dv, p)
    return np.clip(a, -p.get("b_max", B_MAX), p.get("a_max", A_MAX))


# ----------------------------------------------------------------------------
#  Intégration numérique
# ----------------------------------------------------------------------------

def _leader(x, v, L):
    """Position et vitesse du leader de chaque véhicule (dernier -> véhicule 0 + L)."""
    xl = np.roll(x, -1, axis=-1)
    xl[..., -1] += L
    return xl, np.roll(v, -1, axis=-1)


def _applied_accel(x, v, L, params, forced=None):
    """Accélération effectivement appliquée : f saturée dans [-b_max, a_max],
    puis limitée par 0 <= v <= v_lim (pas de marche arrière, pas de dépassement de v_lim)."""
    xl, vl = _leader(x, v, L)
    a = acceleration(xl - x - params["l"], v, vl - v, params)
    if forced is not None:                       # véhicule forcé (freinage d'urgence S3)
        a[..., forced[0]] = forced[1]
    a = np.where((v <= 0.0) & (a < 0.0), 0.0, a)
    return np.where((v >= params["v_lim"]) & (a > 0.0), 0.0, a)


def _integrate(x, v, dt, L, params, scheme, forced):
    """Un pas de la méthode `scheme` pour le système  x' = v, v' = a(x, v)."""
    vmax = params["v_lim"]
    a1 = _applied_accel(x, v, L, params, forced)
    if scheme == "euler":                        # Euler explicite
        v1 = v + dt * a1
        x1 = x + dt * v
    elif scheme == "symplectic":                 # Euler semi-implicite (Euler-Cromer)
        v1 = v + dt * a1
        x1 = x + dt * np.clip(v1, 0.0, vmax)
    elif scheme == "heun":                       # RK2 (Heun)
        vp = np.clip(v + dt * a1, 0.0, vmax)
        a2 = _applied_accel(x + dt * v, vp, L, params, forced)
        v1 = v + 0.5 * dt * (a1 + a2)
        x1 = x + 0.5 * dt * (v + vp)
    elif scheme == "rk4":                        # Runge-Kutta d'ordre 4
        v2 = np.clip(v + 0.5 * dt * a1, 0.0, vmax)
        a2 = _applied_accel(x + 0.5 * dt * v, v2, L, params, forced)
        v3 = np.clip(v + 0.5 * dt * a2, 0.0, vmax)
        a3 = _applied_accel(x + 0.5 * dt * v2, v3, L, params, forced)
        v4 = np.clip(v + dt * a3, 0.0, vmax)
        a4 = _applied_accel(x + dt * v3, v4, L, params, forced)
        v1 = v + dt / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4)
        x1 = x + dt / 6.0 * (v + 2 * v2 + 2 * v3 + v4)
    else:
        raise ValueError(f"Schéma inconnu : {scheme}")
    return x1, np.clip(v1, 0.0, vmax)


def _resolve_collisions(x, v, L, l):
    """Règle du sujet : si s_n < 0, on compte l'événement, le suiveur est replacé
    à distance nulle derrière son leader et prend la vitesse de celui-ci.
    Retourne x, v corrigés, nb de collisions, somme et max des vitesses relatives
    à l'impact (par réalisation) et les distances s_n finales."""
    shape = x.shape[:-1]
    n_coll = np.zeros(shape, dtype=int)
    vsum = np.zeros(shape)
    vmax = np.zeros(shape)
    for _ in range(x.shape[-1] + 1):
        xl, vl = _leader(x, v, L)
        gap = xl - x - l
        coll = gap < -EPS_GAP
        if not coll.any():
            return x, v, n_coll, vsum, vmax, gap
        proc = coll & ~np.roll(coll, -1, axis=-1)   # on traite d'abord les plus avancés
        if not proc.any():
            proc = coll
        closing = np.where(proc, np.maximum(v - vl, 0.0), 0.0)
        n_coll += proc.sum(axis=-1)
        vsum += closing.sum(axis=-1)
        vmax = np.maximum(vmax, closing.max(axis=-1))
        x = np.where(proc, xl - l, x)
        v = np.where(proc, vl, v)
    xl, vl = _leader(x, v, L)
    return x, v, n_coll, vsum, vmax, xl - x - l


def step(s, v, dt, circuit, params, scheme=None, forced=None, return_info=False):
    """Un pas de temps pour N véhicules sur une voie (ou R x N pour R réalisations).

    s, v    : abscisses (non repliées) et vitesses, dans l'ordre de circulation
    dt      : pas de temps [s]
    circuit : Circuit (seule la longueur L intervient)
    params  : dict de paramètres (voir get_params), params['scheme'] : euler | symplectic | heun | rk4
    forced  : None ou (indice, accélération imposée) -> véhicule piloté (freinage d'urgence)

    Retourne (s_next, v_next), et si return_info=True un dict avec
    l'accélération appliquée 'a', le nombre de collisions 'n_coll', les vitesses
    relatives à l'impact 'v_imp_sum' / 'v_imp_max' et les distances 'gap'.
    """
    s = np.asarray(s, dtype=float)
    v = np.asarray(v, dtype=float)
    if s.shape != v.shape:
        raise ValueError("s et v doivent avoir la même forme.")
    scheme = scheme or params.get("scheme", "heun")
    x1, v1 = _integrate(s, v, dt, circuit.L, params, scheme, forced)
    a_eff = (v1 - v) / dt                       # accélération réellement appliquée
    x2, v2, n_coll, vsum, vmax, gap = _resolve_collisions(x1, v1, circuit.L, params["l"])
    if return_info:
        return x2, v2, dict(a=a_eff, n_coll=n_coll, v_imp_sum=vsum, v_imp_max=vmax, gap=gap)
    return x2, v2


# ----------------------------------------------------------------------------
#  Conditions initiales et équilibre
# ----------------------------------------------------------------------------

def equilibrium_speed(se, params):
    """Vitesse d'équilibre v_e(s_e) : solution de f(s_e, v, 0) = 0 dans [0, v_lim].
    Si f > 0 même à v_lim, v_e = v_lim (route libre) ; si f < 0 même à v = 0, v_e = 0."""
    from scipy.optimize import brentq
    f = lambda vv: float(acceleration(np.array(se), np.array(vv), np.array(0.0), {**params, "a_max": 1e9, "b_max": 1e9}))
    if f(0.0) <= 0.0:
        return 0.0
    if f(params["v_lim"]) >= 0.0:
        return float(params["v_lim"])
    return float(brentq(f, 0.0, params["v_lim"], xtol=1e-12))


def initial_state(circuit, N, layout="random", seed=0, perturb=0.0, v_init=0.0):
    """Positions/vitesses initiales d'une seule voie, triées dans l'ordre de circulation.
    On réutilise place_vehicles (premier groupe : sens +1, voie 0) puis on ajoute
    éventuellement une perturbation uniforme de ±perturb [m] (S1)."""
    veh = place_vehicles(circuit, N, layout=layout, seed=seed)
    s = veh["s"][:N].astype(float)
    if perturb:
        s = s + np.random.default_rng(10_000 + seed).uniform(-perturb, perturb, N)
    s = np.sort(np.mod(s, circuit.L))
    return s, np.full(N, float(v_init))


def uniform_equilibrium_state(circuit, N, params):
    """État d'équilibre homogène : écarts s_e = L/N - l, vitesse v_e(s_e) (S3)."""
    se = circuit.L / N - params["l"]
    ve = equilibrium_speed(se, params)
    return np.arange(N) * circuit.L / N, np.full(N, ve), se, ve


# ----------------------------------------------------------------------------
#  Simulation complète avec calcul des critères
# ----------------------------------------------------------------------------

def _E_distance(x, v, a, L, l, se, a_max, gap=None):
    """Distance normalisée à l'équilibre homogène E(t) (formule du sujet)."""
    if gap is None:
        xl, _ = _leader(x, v, L)
        gap = xl - x - l
    vbar = v.mean(axis=-1, keepdims=True)
    t1 = ((gap - se) / se) ** 2
    t2 = ((v - vbar) / np.maximum(vbar, 1.0)) ** 2
    t3 = (a / a_max) ** 2
    return np.sqrt((t1 + t2 + t3).mean(axis=-1))


from collections import deque


def simulate(circuit, x0, v0, params, dt=0.1, t_end=600.0, t_w=300.0, scheme=None,
             brake_event=None, tau_react=0.0, record_traj=False, traj_every=5):
    """Simule R réalisations (x0, v0 de forme (R, N) ou (N,)) et calcule les critères.

    brake_event = dict(vehicle=0, t_start=200, duration=3) : le véhicule `vehicle`
        freine à b_max pendant `duration` secondes (S3), puis reprend sa stratégie.
    tau_react   : temps de réaction [s] (extension) : f est évaluée sur l'état à t - tau_react.

    Retourne un dict de tableaux (une valeur par réalisation) :
      Q, C, vimp_mean, vimp_max, Dmax, Dmax_f (hors véhicule forcé), D99, frac_sat,
      Ebar, E (série temporelle (R, nt+1)), t (instants), v_mean, x_t0, x_end.
    """
    scheme = scheme or params.get("scheme", "heun")
    x = np.atleast_2d(np.asarray(x0, dtype=float)).copy()
    v = np.atleast_2d(np.asarray(v0, dtype=float)).copy()
    R, N = x.shape
    L, l, a_max, b_max = circuit.L, params["l"], params["a_max"], params["b_max"]
    nsteps = int(round(t_end / dt))
    kw = int(round(t_w / dt))
    se = L / N - l
    m = int(round(tau_react / dt)) if tau_react > 0 else 0

    E = np.empty((R, nsteps + 1))
    a0 = _applied_accel(x, v, L, params)
    E[:, 0] = _E_distance(x, v, a0, L, l, se, a_max)
    C = np.zeros(R, dtype=int)
    vsum = np.zeros(R)
    vmax = np.zeros(R)
    Dbuf = np.empty((R, nsteps - kw, N), dtype=np.float32)
    gmin = np.full(R, np.inf)                            # plus petite distance s_n rencontrée
    x_w = x.copy() if kw == 0 else None
    traj_x, traj_v, traj_t = [], [], []
    if record_traj:
        traj_x.append(x[0].copy()); traj_v.append(v[0].copy()); traj_t.append(0.0)
    ah = deque([a0.copy()], maxlen=m + 2) if m else None   # historique d'accélérations (retard)
    ev_i = ev_a = ev_b = None
    if brake_event is not None:
        ev_i = brake_event["vehicle"]
        ev_a = int(round(brake_event["t_start"] / dt))
        ev_b = ev_a + int(round(brake_event["duration"] / dt))

    for k in range(nsteps):
        forced = (ev_i, -b_max) if (ev_i is not None and ev_a <= k < ev_b) else None
        if m == 0:
            x1, v1 = _integrate(x, v, dt, L, params, scheme, forced)
        else:   # extension : f évaluée sur l'état retardé de m pas (tau_react = m dt), schéma des trapèzes
            ah.append(_applied_accel(x, v, L, params))      # ah[-1] = a(état_k)
            A_k = ah[-m - 1] if len(ah) > m else ah[0]       # a(état_{k-m})
            A_k1 = ah[-m] if len(ah) >= m else ah[0]         # a(état_{k+1-m}) : déjà connu car m >= 1
            if forced is not None:                           # la commande forcée n'est pas retardée
                A_k = A_k.copy(); A_k1 = A_k1.copy()
                A_k[..., ev_i] = -b_max; A_k1[..., ev_i] = -b_max
            v1 = np.clip(v + 0.5 * dt * (A_k + A_k1), 0.0, params["v_lim"])
            x1 = x + 0.5 * dt * (v + v1)
        a_eff = (v1 - v) / dt
        x, v, nc, vs, vm, gap = _resolve_collisions(x1, v1, L, l)
        C += nc; vsum += vs; vmax = np.maximum(vmax, vm)
        gmin = np.minimum(gmin, gap.min(axis=-1))
        E[:, k + 1] = _E_distance(x, v, a_eff, L, l, se, a_max, gap)
        if k + 1 == kw:
            x_w = x.copy()
        if k >= kw:
            Dbuf[:, k - kw, :] = np.maximum(-a_eff, 0.0)
        if record_traj and (k + 1) % traj_every == 0:
            traj_x.append(x[0].copy()); traj_v.append(v[0].copy()); traj_t.append((k + 1) * dt)

    t = np.arange(nsteps + 1) * dt
    Dflat = Dbuf.reshape(R, -1)
    mask_f = np.ones(N, bool)
    if ev_i is not None:
        mask_f[ev_i] = False
    out = dict(
        Q=3600.0 / (L * (t_end - t_w)) * (x - x_w).sum(axis=-1),
        C=C, vimp_mean=np.where(C > 0, vsum / np.maximum(C, 1), 0.0), vimp_max=vmax,
        Dmax=Dflat.max(axis=-1), Dmax_f=Dbuf[:, :, mask_f].reshape(R, -1).max(axis=-1),
        D99=np.percentile(Dflat, 99, axis=-1),
        frac_sat=(Dbuf[:, :, mask_f] >= b_max - 1e-6).reshape(R, -1).mean(axis=-1),   # hors véhicule forcé (S3)
        gap_min=gmin, Ebar=E[:, kw:].mean(axis=-1), E=E, t=t, v_mean=v.mean(axis=-1),
        x_final=x, v_final=v, se=se,
    )
    if record_traj:
        out.update(traj_t=np.array(traj_t), traj_x=np.array(traj_x), traj_v=np.array(traj_v))
    return out


def convergence_time(E, t, eps, t_from=0.0):
    """Premier instant (>= t_from) à partir duquel E(t) < eps jusqu'à la fin ; +inf sinon.
    E : (R, nt) -> retourne un tableau (R,)."""
    E = np.atleast_2d(E)
    sel = t >= t_from
    Es, ts = E[:, sel], t[sel]
    out = np.full(E.shape[0], np.inf)
    bad = Es >= eps
    for r in range(E.shape[0]):
        idx = np.nonzero(bad[r])[0]
        if len(idx) == 0:
            out[r] = ts[0]
        elif idx[-1] + 1 < len(ts):
            out[r] = ts[idx[-1] + 1]
    return out
