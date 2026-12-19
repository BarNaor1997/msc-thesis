"""Spectral indices and the clear-observation mask for Sentinel-2 surface reflectance.

The exported bands are surface reflectance multiplied by 10,000, as stored in COPERNICUS/S2_SR_HARMONIZED.

The candidate indices are the unitemporal indices of the burnt-area benchmark of Sdraka et al. (2024, FLOGA,
Table IV), computed with the Sentinel-2 bands Blue = B2, Green = B3, Red = B4, NIR = B8, SWIR1 = B11, SWIR2 = B12,
and SWIR = B12 where the benchmark names a single shortwave-infrared band (as in NBR). BAIS2 and NBR+ use the bands
of their original Sentinel-2 definitions (B6, B7, B8A; B8A). MIRBI follows its original definition (Trigg and Flasse
2001): the longer shortwave-infrared band carries the factor 10.
"""
import numpy as np
import pandas as pd

REFLECTANCE_SCALE = 1e-4
BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
INDEX_NAMES = ["NDVI", "SAVI", "EVI", "NDWI", "BAI", "NBR", "NBR2", "NBR+", "MIRBI", "CSI", "BAIS2", "NBI", "ABAI"]
EPS = 1e-6


MAX_REFLECTANCE = 10_000   # reflectance of 1 in the stored scale; higher values are not physical for the surface


def clear_mask(df, threshold):
    """True where Cloud Score+ marks the acquisition clear and every band holds a physical value: zero means no
    data, and a reflectance above 1 comes from saturation, residual cloud or specular reflection."""
    b = df[BANDS]
    return (df["cs_cdf"] >= threshold).to_numpy() & (b > 0).all(axis=1).to_numpy() \
        & (b <= MAX_REFLECTANCE).all(axis=1).to_numpy()


def single_spikes(pixel_id, date, value, level, max_gap_days):
    """True for the acquisitions whose value departs by more than `level` from both neighbouring acquisitions of the
    same pixel, in the same direction, while both neighbours lie within `max_gap_days` days of it and differ from each
    other by less than level / 2. The first and last acquisition of a pixel are never flagged. Order-independent:
    the result is aligned with the input."""
    pixel_id = np.asarray(pixel_id)
    date = np.asarray(date, dtype="datetime64[D]")
    value = np.asarray(value, dtype=np.float64)
    order = np.lexsort((date, pixel_id))
    p, d, v = pixel_id[order], date[order], value[order]
    n = len(v)
    flag = np.zeros(n, dtype=bool)
    if n >= 3:
        mid = np.arange(1, n - 1)
        same = (p[mid - 1] == p[mid]) & (p[mid + 1] == p[mid])
        gap_prev = (d[mid] - d[mid - 1]).astype(np.int64)
        gap_next = (d[mid + 1] - d[mid]).astype(np.int64)
        near = same & (gap_prev <= max_gap_days) & (gap_next <= max_gap_days)
        prev, nxt, cur = v[mid - 1], v[mid + 1], v[mid]
        agree = np.abs(prev - nxt) < level / 2
        up = cur - np.maximum(prev, nxt) > level
        down = np.minimum(prev, nxt) - cur > level
        flag[mid] = near & agree & (up | down)
    out = np.zeros(n, dtype=bool)
    out[order] = flag
    return out


def neighbour_departure(pixel_id, date, value, max_gap_days):
    """Absolute departure of every acquisition from the mean of its two neighbouring acquisitions of the same pixel,
    when both lie within `max_gap_days` days of it (NaN otherwise, and for the first and last acquisition of a pixel).
    Order-independent: the result is aligned with the input."""
    pixel_id = np.asarray(pixel_id)
    date = np.asarray(date, dtype="datetime64[D]")
    value = np.asarray(value, dtype=np.float64)
    order = np.lexsort((date, pixel_id))
    p, d, v = pixel_id[order], date[order], value[order]
    dep = np.full(len(v), np.nan)
    if len(v) >= 3:
        mid = np.arange(1, len(v) - 1)
        near = ((p[mid - 1] == p[mid]) & (p[mid + 1] == p[mid])
                & ((d[mid] - d[mid - 1]).astype(np.int64) <= max_gap_days)
                & ((d[mid + 1] - d[mid]).astype(np.int64) <= max_gap_days))
        dep[mid[near]] = np.abs(v[mid[near]] - (v[mid[near] - 1] + v[mid[near] + 1]) / 2)
    out = np.empty(len(v))
    out[order] = dep
    return out


def nbr(df):
    """Normalized Burn Ratio, (B8 - B12) / (B8 + B12)."""
    b8, b12 = df["B8"].to_numpy(np.float64), df["B12"].to_numpy(np.float64)
    return ((b8 - b12) / (b8 + b12 + EPS)).astype(np.float32)


def indices(df):
    """The candidate spectral indices in their published form, one column each, aligned with df."""
    b = {k: df[k].to_numpy(np.float64) * REFLECTANCE_SCALE for k in BANDS}
    blue, green, red, nir, swir1, swir2 = b["B2"], b["B3"], b["B4"], b["B8"], b["B11"], b["B12"]
    out = {
        # Normalized Difference Vegetation Index (Rouse et al. 1974).
        "NDVI": (nir - red) / (nir + red + EPS),
        # Soil Adjusted Vegetation Index (Huete 1988), soil factor 0.5.
        "SAVI": 1.5 * (nir - red) / (nir + red + 0.5),
        # Enhanced Vegetation Index (Huete et al. 2002).
        "EVI": 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1 + EPS),
        # Normalized Difference Water Index (McFeeters 1996).
        "NDWI": (green - nir) / (green + nir + EPS),
        # Burned Area Index (Chuvieco et al. 2002): inverse squared distance to the charcoal reference point.
        "BAI": 1 / ((0.1 - red) ** 2 + (0.06 - nir) ** 2 + EPS),
        # Normalized Burn Ratio (Key and Benson 2006).
        "NBR": (nir - swir2) / (nir + swir2 + EPS),
        # Normalized Burn Ratio 2, the normalized difference of the two shortwave-infrared bands.
        "NBR2": (swir1 - swir2) / (swir1 + swir2 + EPS),
        # Normalized Burn Ratio Plus (Alcaras et al. 2022).
        "NBR+": (swir2 - b["B8A"] - green - blue) / (swir2 + b["B8A"] + green + blue + EPS),
        # Mid-Infrared Burn Index (Trigg and Flasse 2001).
        "MIRBI": 10 * swir2 - 9.8 * swir1 + 2,
        # Char Soil Index (Smith et al. 2005).
        "CSI": nir / (swir2 + EPS),
        # Burned Area Index for Sentinel-2 (Filipponi 2018).
        "BAIS2": (1 - np.sqrt(b["B6"] * b["B7"] * b["B8A"] / (red + EPS)))
                 * ((swir2 - b["B8A"]) / np.sqrt(swir2 + b["B8A"] + EPS) + 1),
        # Normalized Burn Index.
        "NBI": (swir2 - blue) / (swir2 + blue + EPS),
        # Analytical Burnt Area Index.
        "ABAI": (3 * swir1 - 2 * swir2 - 3 * green) / (3 * swir1 + 2 * swir2 + 3 * green + EPS),
    }
    return pd.DataFrame({k: v.astype(np.float32) for k, v in out.items()}, index=df.index)
