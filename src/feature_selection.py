"""Choice of the spectral indices given to the models (notebook 04b).

Three steps, all on ranks, because several indices (BAI, CSI, EVI) have heavy tails:
1. Relevance: the separation of the fires from the pseudo-fires by the change of each index across the fire,
   dSI = SI(t_pre) - SI(t_post), as the AUC taken in the direction in which the index responds to fire
   (max(AUC, 1 - AUC)), overall and in every land-cover class with enough fires. An index below min_separation
   overall is kept only if it is the best index of one class and reaches the limit there.
2. Redundancy: NBR first, then the relevant indices in order of separation; an index is kept if its absolute
   Spearman correlation with every index already kept is below max_redundancy, both in dSI and in the values the
   models receive.
3. Variance inflation: while an index other than NBR has VIF_j = 1 / (1 - R^2_j) above max_vif on the values, the
   least relevant of those indices is dropped.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def auc(fires, pseudo):
    """AUC of the fires against the pseudo-fires (NaN when either group is empty)."""
    if len(fires) == 0 or len(pseudo) == 0:
        return np.nan
    y = np.r_[np.ones(len(fires)), np.zeros(len(pseudo))]
    return roc_auc_score(y, np.r_[fires, pseudo])


def relevance(d_si, names, class_names, min_class_fires):
    """Step 1 table, one row per index, sorted by separation: AUC, the direction of the response, the separation
    overall and in every land-cover class with at least min_class_fires fires, and the best class.

    d_si: one row per fire or pseudo-fire with the dSI of every index (columns `names`), `is_fire` and `lc`."""
    is_fire = d_si.is_fire.to_numpy(bool)

    def sep(col, mask):
        return auc(d_si.loc[mask & is_fire, col].dropna().to_numpy(), d_si.loc[mask & ~is_fire, col].dropna().to_numpy())

    everywhere = np.ones(len(d_si), bool)
    rel = pd.DataFrame({"AUC": [sep(c, everywhere) for c in names]}, index=pd.Index(names, name="index"))
    rel["responds_to_fire"] = np.where(rel.AUC >= 0.5, "falls", "rises")
    rel["separation"] = np.maximum(rel.AUC, 1 - rel.AUC)
    classes = [c for c, n in d_si.loc[is_fire, "lc"].value_counts().items() if n >= min_class_fires]
    cols = []
    for c in classes:
        name = class_names.get(c, str(c))
        a = pd.Series([sep(i, (d_si.lc == c).to_numpy()) for i in names], index=names)
        rel[name] = np.maximum(a, 1 - a)
        cols.append(name)
    rel["best_class"] = rel[cols].idxmax(axis=1) if cols else None
    rel["best_class_separation"] = rel[cols].max(axis=1) if cols else np.nan
    rel.attrs["class_columns"] = cols
    return rel.sort_values("separation", ascending=False)


def relevant(rel, min_separation):
    """Indices kept by step 1: those with an overall separation of at least min_separation, then those below it
    that are the best index of a class and reach min_separation there."""
    cols = rel.attrs.get("class_columns", [])
    overall = rel.index[rel.separation >= min_separation].tolist()
    best = set(rel[cols].idxmax()) if cols else set()
    by_class = [i for i in rel.sort_values("best_class_separation", ascending=False).index
                if rel.at[i, "separation"] < min_separation and i in best
                and rel.at[i, "best_class_separation"] >= min_separation]
    return overall, by_class


def vif(values):
    """Variance inflation factor of every column, on ranks: the diagonal of the inverse correlation matrix."""
    r = values.rank().corr().to_numpy()
    return pd.Series(np.diag(np.linalg.pinv(r)), index=values.columns)


def select(d_si, values, names, class_names, min_separation, max_redundancy, max_vif, min_class_fires):
    """The three steps. Returns a dict: selected (list), relevance table, the indices kept by step 1 (overall and
    by class), the decisions of steps 2 and 3 (a list of strings) and the VIF of the selected indices.

    values: clear observations with the value of every index (columns `names`)."""
    rel = relevance(d_si, names, class_names, min_class_fires)
    overall, by_class = relevant(rel, min_separation)
    order = ["NBR"] + [i for i in overall + by_class if i != "NBR"]
    rho_change, rho_values = d_si[order].rank().corr(), values[order].rank().corr()
    selected, log = [], []
    for i in order:
        close = [(j, kind, r.loc[i, j]) for kind, r in (("change", rho_change), ("values", rho_values))
                 for j in selected if abs(r.loc[i, j]) >= max_redundancy]
        if close:
            j, kind, r_ij = close[0]
            log.append(f"{i} dropped (step 2): Spearman {r_ij:+.2f} with {j} ({kind})")
        else:
            selected.append(i)
    v = vif(values[selected])
    while (v.drop("NBR") > max_vif).any():
        high = v.drop("NBR")[v.drop("NBR") > max_vif].index
        worst = rel.loc[high, "separation"].idxmin()
        log.append(f"{worst} dropped (step 3): VIF {v[worst]:.1f}, separation {rel.at[worst, 'separation']:.3f}")
        selected.remove(worst)
        v = vif(values[selected])
    return {"selected": selected, "relevance": rel, "relevant_overall": overall, "relevant_by_class": by_class,
            "log": log, "vif": v}
