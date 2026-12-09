# INFO-F305 — Stratégies de suivi de véhicules sur circuit fermé

Projet de modélisation et simulation 2026–27, **groupe 2** : Yassin Saidi, Enga Noukoubon, Cédric Diefe Kemzeu.

On a conçu trois lois de conduite `f(s, v, Δv)` et on les a comparées à l'IDM et à l'OVM sur les trois scénarios de l'énoncé (S1, S2, S3), selon le débit, les collisions, le freinage et la distance à l'équilibre :

| Stratégie | Objectif | Idée en une phrase |
|---|---|---|
| **IDM-débit** | débit sous contrainte de sécurité | IDM dont le temps de suivi augmente quand le leader se rapproche |
| **SC-ACC** | éviter les freinages brusques | régulateur PD saturé en douceur, avec un terme d'urgence qui ne s'active que si nécessaire |
| **AD-FVD** | amortir les ondes stop-and-go | OVM + amortissement sur Δv, plus fort quand les véhicules sont proches |

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `Template_final.ipynb` | le notebook : démarche, tests, calibration, résultats, extensions, animation |
| `circuit_template.py` | le gabarit fourni, complété : stratégies, `acceleration`, `step`, `simulate`, calcul des critères |
| `common.py` | paramètres communs des scénarios (graines, durées, circuits) et intervalles de confiance |
| `experiments.py` | toutes les simulations des résultats finaux, mises en cache dans `results/` |
| `figures.py` | les 4 figures du rapport, enregistrées dans `figures/` |
| `rapport_INFOF305_groupe2.pdf` | le rapport (4 pages) |
| `INFOF305_projet_26_27-9.pdf` | l'énoncé |

## Lancer le projet

```bash
pip install -r requirements.txt
jupyter notebook Template_final.ipynb      # puis Kernel > Restart & Run All
```

Testé avec Python 3.10 et 3.13.

**Temps d'exécution.** Le premier *Run All* prend environ **12 minutes**. La cellule qui importe `figures` (section 0) dure à elle seule environ 5 minutes : elle lance toutes les simulations des résultats finaux et les enregistre dans `results/`. Les exécutions suivantes relisent ce cache et sont beaucoup plus rapides. Le journal de la stratégie 1 (sections 1 et 2) n'est pas mis en cache, car c'est la trace de nos essais.

Pour tout recalculer : supprimer `results/` ou mettre `experiments.RECOMPUTE = True`. Pour régénérer l'animation : `RECALCULER_ANIM = True` dans la dernière cellule de code.

On peut aussi générer les résultats sans ouvrir le notebook : `python experiments.py`.

## Reproductibilité

- Tout est déterministe : les mêmes graines donnent les mêmes chiffres.
- Graines d'évaluation : `0…19` (20 réalisations pour S1 et S2).
- Intégrateur : Heun (RK2), avec Δt = 0,1 s. Le journal de la stratégie 1 a été fait en RK4 et le notebook le reproduit tel quel.
- Les paramètres de chaque stratégie sont fixés une fois pour toutes dans `DEFAULTS` (`circuit_template.py`) et sont les mêmes dans tous les scénarios.

## Sorties générées

- `results/*.pkl` : résultats bruts des simulations (cache)
- `figures/fig1…fig4` (`.png` et `.pdf`) : les figures du rapport
- `figures/animation_S1.gif` : l'animation de S1 (OVM contre AD-FVD contre IDM-débit)
