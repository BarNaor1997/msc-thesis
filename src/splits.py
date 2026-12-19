"""Evaluation cells: spatial folds of 5 km blocks and a temporal split.

Every pixel carries the 5 km block of notebook 01 (split_zone, split_block): for a burned pixel, the block of the
centroid of its first fire polygon; for an unburned pixel, its own block. A later fire can cover pixels whose first
fires lie in different blocks, so the burned pixels are first joined into fire groups: fires that share at least one
pixel, directly or through other fires, form one group, and every pixel of a group takes the block that most of its
pixels carry (`group_blocks`). Blocks, not pixels, are then assigned to folds, so that no fire has pixels on both
sides of a split and neighbouring pixels of one block stay together (spatially blocked cross-validation, Roberts et
al. 2017). The folds are written by notebook 04b, before the input channels are chosen.

Cells
    fold<k>   test = fold k, validation = fold (k + 1) mod N_FOLDS, training = the remaining folds
    temporal  by the year of the last fire (cut_date; pseudo-date of an unburned pixel): training before the first
              validation year, validation in the validation years, test from the test year on
"""
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROLES = ("train", "val", "test")


def block_id(pixels):
    """Integer id of the 5 km block of every pixel."""
    keys = pixels.split_zone.astype(np.int64) * 100_000 + pixels.split_block.astype(np.int64)
    return pd.factorize(keys, sort=True)[0]


def fire_groups(events):
    """Fire group of every burned pixel, as a Series indexed by pixel_id: fires (global_id, fire_date) that share at
    least one pixel, directly or through other fires, are one group (connected components of the graph of fires and
    pixels)."""
    fire = pd.factorize(pd.MultiIndex.from_arrays([events.global_id, pd.to_datetime(events.fire_date)]))[0]
    pixel_codes, pixel_ids = pd.factorize(events.pixel_id)
    n_fire, n_pixel = fire.max() + 1, len(pixel_ids)
    graph = coo_matrix((np.ones(len(events)), (fire, n_fire + pixel_codes)), shape=(n_fire + n_pixel,) * 2)
    _, label = connected_components(graph, directed=False)
    return pd.Series(label[n_fire:], index=pd.Index(pixel_ids, name="pixel_id"), name="fire_group")


def group_blocks(pixels, events):
    """Copy of pixels in which every burned pixel carries the block (split_zone, split_block) that most pixels of its
    fire group carry (ties: the lowest zone, then block), and its group in the column fire_group (-1 for unburned
    pixels). Unburned pixels keep their own block."""
    out = pixels.copy()
    group = fire_groups(events[events.pixel_id.isin(pixels.pixel_id)])
    out["fire_group"] = out.pixel_id.map(group).fillna(-1).astype(np.int64)
    b = out[out.fire_group >= 0]
    counts = b.groupby(["fire_group", "split_zone", "split_block"]).size().rename("n").reset_index()
    counts = counts.sort_values(["fire_group", "n", "split_zone", "split_block"], ascending=[True, False, True, True])
    main = counts.drop_duplicates("fire_group").set_index("fire_group")
    burned = out.fire_group >= 0
    for c in ("split_zone", "split_block"):
        out.loc[burned, c] = main[c].reindex(out.loc[burned, "fire_group"]).to_numpy()
    return out


def spatial_folds(pixels, n_folds, weight=None):
    """Fold (0 ... n_folds - 1) of every pixel. Blocks are taken in decreasing number of burned pixels (ties: block
    id) and each goes to the fold with the fewest burned pixels so far (ties: fewest pixels, then lowest fold), so
    the folds hold similar numbers of burned pixels. weight: optional boolean array, the pixels counted in the
    balance (all pixels by default). Deterministic."""
    bid = block_id(pixels)
    n_blocks = bid.max() + 1
    w = np.ones(len(pixels), bool) if weight is None else np.asarray(weight, bool)
    burned = np.bincount(bid, weights=(pixels.burned.eq(1).to_numpy() & w).astype(float), minlength=n_blocks)
    total = np.bincount(bid, weights=w.astype(float), minlength=n_blocks)
    fold_of_block = np.zeros(n_blocks, np.int64)
    fold_burned, fold_total = np.zeros(n_folds), np.zeros(n_folds)
    for b in np.lexsort((np.arange(n_blocks), -burned)):
        k = int(np.lexsort((np.arange(n_folds), fold_total, fold_burned))[0])
        fold_of_block[b] = k
        fold_burned[k] += burned[b]
        fold_total[k] += total[b]
    return fold_of_block[bid]


def fold_table(pixels, events, n_folds, weight=None):
    """One row per pixel: pixel_id, fire_group, the block after joining the fire groups (split_zone, split_block,
    block) and the spatial fold."""
    g = group_blocks(pixels, events)
    return pd.DataFrame({"pixel_id": g.pixel_id.to_numpy(), "fire_group": g.fire_group.to_numpy(),
                         "split_zone": g.split_zone.to_numpy(), "split_block": g.split_block.to_numpy(),
                         "block": block_id(g), "fold": spatial_folds(g, n_folds, weight)})


def split_fires(events, fold):
    """Fires (global_id, fire_date) whose pixels lie in more than one fold; fold is a Series indexed by pixel_id."""
    f = events.assign(fold=fold.reindex(events.pixel_id).to_numpy())
    n = f.groupby(["global_id", "fire_date"]).fold.nunique()
    return n[n > 1].index


def temporal_role(pixels, validation_years, test_from_year):
    """'train', 'val' or 'test' of every pixel from the year of its cut date (last fire, or pseudo-date of an unburned
    pixel): training before the first validation year, validation in validation_years (first, last), test from
    test_from_year on; None for years between the last validation year and test_from_year."""
    year = pd.to_datetime(pixels.cut_date).dt.year.to_numpy()
    first, last = validation_years
    role = np.full(len(pixels), None, dtype=object)
    role[year < first] = "train"
    role[(year >= first) & (year <= last)] = "val"
    role[year >= test_from_year] = "test"
    return role


def split_table(pixels, folds, validation_years, test_from_year):
    """One row per pixel: pixel_id, block and fold (from the fold table of notebook 04b) and the temporal role."""
    f = folds.set_index("pixel_id").reindex(pixels.pixel_id)
    if f.fold.isna().any():
        raise ValueError(f"{int(f.fold.isna().sum())} pixels have no fold: run notebook 04b again")
    return pd.DataFrame({"pixel_id": pixels.pixel_id.to_numpy(), "block": f.block.to_numpy(np.int64),
                         "fold": f.fold.to_numpy(np.int64),
                         "temporal": temporal_role(pixels, validation_years, test_from_year)})


def cell_roles(splits, cell, n_folds):
    """Role of every pixel of the split table in an evaluation cell: 'train', 'val', 'test' or None."""
    if cell == "temporal":
        return splits.temporal.to_numpy(dtype=object)
    if not cell.startswith("fold"):
        raise ValueError(f"unknown evaluation cell {cell}")
    k = int(cell[4:])
    fold = splits.fold.to_numpy()
    role = np.full(len(splits), "train", dtype=object)
    role[fold == k] = "test"
    role[fold == (k + 1) % n_folds] = "val"
    return role


def cell_index(splits, cell, n_folds, role):
    """Boolean array over the rows of the split table: the pixels with the given role in the cell."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    return cell_roles(splits, cell, n_folds) == role


def shared_history(events, roles, role="test"):
    """True for the pixels of `role` that share a fire (global_id, fire_date) with a training pixel: such a pixel is
    not spatially independent of the training data (a fire of 2019 with pixels in training, and pixels of the same
    fire burned again in 2024 in the test). roles: Series indexed by pixel_id. Returns a Series indexed like roles."""
    e = events.assign(role=roles.reindex(events.pixel_id).to_numpy())
    train_fires = set(map(tuple, e.loc[e.role == "train", ["global_id", "fire_date"]].to_numpy()))
    hit = e[e.role == role].loc[lambda d: [tuple(x) in train_fires for x in d[["global_id", "fire_date"]].to_numpy()]]
    return pd.Series(roles.index.isin(hit.pixel_id.unique()), index=roles.index, name=f"{role}_shared_history")
