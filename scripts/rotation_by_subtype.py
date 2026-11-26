# -*- coding: utf-8 -*-
"""Compare star-level median projected rotational velocities by spectral subtype and luminosity class."""

from pathlib import Path
import os
import argparse
import matplotlib
matplotlib.use("Agg")  # Non-interactive, portable batch output
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from scipy.stats import linregress, t


# ============================================================
# Input paths and analysis settings
# ============================================================

BASE = Path(os.environ.get("BE_DATA_DIR", ".")).expanduser().resolve()

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--b-master", type=Path, required=True)
parser.add_argument("--be-master", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, default=Path("outputs/rotation"))
args = parser.parse_args()
B_PATH = BASE / args.b_master
BE_PATH = BASE / args.be_master
OUT = args.output_dir

SAVE_OUTPUTS = True
SHOW = False

# Data selection
EXCLUDE_ZERO = False
EXCLUDE_EXPLICIT_SB = True

# Frémat (2005) is an observational catalogue focused on Be stars.
# Exclude its sources from the normal B sample.

# Statistical settings
N_BOOT = 10000
MIN_N_CI = 3
MIN_N_FIT = 3
MIN_BINS_FIT = 4
SEED = 42

LC = ["V", "IV", "III", "I"]

RANK = {
    "I": 0,
    "II": 1,
    "III": 2,
    "IV": 3,
    "V": 4
}

TITLES = {
    "V": "Main Sequence (V)",
    "IV": "Subgiants (IV)",
    "III": "Giants (III)",
    "I": "Supergiants (I)"
}

COLORS = {
    "B": "#0072B2",
    "Be": "#D55E00"
}

MARKERS = {
    "B": "o",
    "Be": "D"
}

MARKER_SIZES = {
    "B": 36,
    "Be": 60
}

MARKER_ZORDER = {
    "B": 6,
    "Be": 5
}


# ============================================================
# Plot styling
# ============================================================

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",

    "axes.labelsize": 14,
    "axes.titlesize": 14,

    "xtick.labelsize": 12,
    "ytick.labelsize": 12,

    "figure.dpi": 300,
    "savefig.dpi": 600,

    "axes.linewidth": 1.1,

    "xtick.direction": "in",
    "ytick.direction": "in",

    "xtick.top": True,
    "ytick.right": True,

    "xtick.major.size": 5,
    "ytick.major.size": 5,

    "legend.fontsize": 10,

    "pdf.fonttype": 42,
    "ps.fonttype": 42
})


# ============================================================
# Helper functions
# ============================================================

def norm_id(v):

    if pd.isna(v):
        return None

    s = re.sub(r"\s+", "", str(v).upper())

    m = re.fullmatch(
        r"(HD|HIP)0*(\d+)(?:\.0+)?",
        s
    )

    if m:
        return m[1] + str(int(m[2]))

    return s or None


def hd_id(v):

    if pd.isna(v):
        return None

    s = str(v).strip()

    m = re.fullmatch(
        r"(?:HD\s*)?0*(\d+)(?:\.0+)?",
        s,
        re.I
    )

    if m and int(m[1]) > 0:
        return "HD" + str(int(m[1]))

    return None


def parse_spectral_type(v):

    if pd.isna(v):
        return np.nan, None

    s = re.sub(r"\s+", "", str(v).upper())

    # B0.5 -> B0
    # B3/B4 -> B3
    # B1-2 -> B1

    m = re.match(
        r"^BN?([0-9])(?:\.\d+)?"
        r"(?:(?:/|-)(?:B|A)?\d(?:\.\d+)?)?",
        s
    )

    if not m:
        return np.nan, None

    sn = int(m[1])
    suffix = s[m.end():]

    if "VI" in suffix:
        return sn, None

    classes = re.findall(
        r"IV|III|II|V|I",
        suffix
    )

    if classes:
        lum = max(classes, key=RANK.get)
    else:
        lum = None

    return sn, lum


def extract_bin(v):

    if pd.isna(v):
        return np.nan

    m = re.fullmatch(
        r"(?:B)?([0-9])(?:\.0+)?",
        str(v).strip().upper()
    )

    if m:
        return int(m[1])

    return parse_spectral_type(v)[0]


def valid_velocity(v):

    if EXCLUDE_ZERO:
        return np.isfinite(v) & (v > 0)

    return np.isfinite(v) & (v >= 0)


def join_unique(s):

    return " | ".join(
        sorted(s.dropna().astype(str).unique())
    )


def save_csv(df, name):

    if SAVE_OUTPUTS:

        df.to_csv(
            OUT / name,
            index=False,
            encoding="utf-8-sig"
        )


def print_table(title, df, decimals=3):

    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)

    print(df.round(decimals).to_string(index=False))


# ============================================================
# Load and filter the B catalogue
# ============================================================

def load_b(path):

    print("\n" + "=" * 80)
    print("B STAR CATALOG")
    print("=" * 80)

    df = pd.read_excel(path, sheet_name="Sheet1")
    df.columns = df.columns.astype(str).str.strip()

    required = {
        "HD", "catID", "SpType", "vsini", "Source"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in the B catalogue: {missing}"
        )

    print("B initial measurement rows:", len(df))

    # --------------------------------------------------------
    # Normalize stellar identifiers
    # --------------------------------------------------------

    df["HD_ID"] = df["HD"].map(hd_id)
    df["Alias"] = df["catID"].map(norm_id)

    links = (
        df.dropna(subset=["HD_ID", "Alias"])
        .groupby("Alias")["HD_ID"]
        .agg(lambda x: list(x.unique()))
    )

    alias_map = {
        a: ids[0]
        for a, ids in links.items()
        if len(ids) == 1
    }

    ambiguous = {
        a
        for a, ids in links.items()
        if len(ids) > 1
    }

    def choose(row):

        if pd.notna(row.HD_ID):
            return row.HD_ID

        a = row.Alias

        if a in ambiguous:
            return None

        return alias_map.get(a, a)

    df["Star_ID"] = df.apply(choose, axis=1)

    df["vsini"] = pd.to_numeric(
        df["vsini"],
        errors="coerce"
    )

    # --------------------------------------------------------
    # Zero projected velocities
    # --------------------------------------------------------

    zero_rows = df[df["vsini"].eq(0)]

    print(
        "Zero velocity measurements:",
        len(zero_rows)
    )

    save_csv(zero_rows, "B_Zero_Velocity.csv")

    # ========================================================
    # Frémat (2005) catalogue check
    #
    # DOI: 10.1051/0004-6361:20042229
    # VizieR: J/A+A/440/305
    #
    # Exclude Frémat stars from the normal B sample.
    # Exclude measurements of the same stars from other sources as well.
    # ========================================================

    fm = (
        df["Source"]
        .astype(str)
        .str.strip()
        .str.upper()
        .eq("FREMAT")
    )

    fm_ids = set(
        df.loc[fm, "Star_ID"].dropna()
    )

    fm_related = (
        fm | df["Star_ID"].isin(fm_ids)
    )

    print("\nFREMAT CATALOG CHECK")

    print(
        "FREMAT measurement rows:",
        int(fm.sum())
    )

    print(
        "FREMAT unique identifiers:",
        len(fm_ids)
    )

    print(
        "All FREMAT-related rows removed:",
        int(fm_related.sum())
    )

    fremat_rows = df.loc[fm_related].copy()

    save_csv(
        fremat_rows,
        "B_Fremat_Related.csv"
    )

    # Remove Frémat-related sources
    df = df.loc[~fm_related].copy()

    assert not df["Star_ID"].isin(fm_ids).any()

    print(
        "FREMAT-related stars remaining in B:",
        int(df["Star_ID"].isin(fm_ids).sum())
    )

    # --------------------------------------------------------
    # Explicit spectroscopic binary flags
    # --------------------------------------------------------

    sb = (
        df["SpType"]
        .astype(str)
        .str.upper()
        .str.contains(r"SB[12]?\b", regex=True)
    )

    sb_ids = set(
        df.loc[sb, "Star_ID"].dropna()
    )

    sb_related = (
        sb | df["Star_ID"].isin(sb_ids)
    )

    save_csv(
        df[sb_related],
        "B_Explicit_SB.csv"
    )

    if EXCLUDE_EXPLICIT_SB:
        df = df.loc[~sb_related].copy()

    # --------------------------------------------------------
    # Unidentified stars
    # --------------------------------------------------------

    save_csv(
        df[df["Star_ID"].isna()],
        "B_Unidentified.csv"
    )

    df = df.dropna(
        subset=["Star_ID"]
    ).copy()

    # --------------------------------------------------------
    # Spectral subtype and luminosity class
    # --------------------------------------------------------

    df[["sn", "lum"]] = pd.DataFrame(
        df["SpType"].map(parse_spectral_type).tolist(),
        index=df.index
    )

    # --------------------------------------------------------
    # Star-level median projected rotational velocity
    # --------------------------------------------------------

    stars = []
    conflicts = []

    for star, sub in df.groupby("Star_ID", sort=True):

        cl = (
            sub[["sn", "lum"]]
            .dropna()
            .drop_duplicates()
        )

        v = sub["vsini"].to_numpy(dtype=float)
        v = v[valid_velocity(v)]

        reason = None

        if len(cl) == 0:
            reason = "Missing classification"

        elif len(cl) > 1:
            reason = "Conflicting classifications"

        elif not len(v):
            reason = "No valid velocity"

        if reason:

            conflicts.append({
                "Star_ID": star,
                "Reason": reason,
                "SpType_original": join_unique(sub["SpType"]),
                "Source": join_unique(sub["Source"])
            })

            continue

        sn = int(cl.iloc[0]["sn"])
        lum = cl.iloc[0]["lum"]

        stars.append({
            "Star_ID": star,
            "Group": "B",
            "sn": sn,
            "lum": lum,
            "Subtype_bin": f"B{sn}",
            "LC_clean": lum,

            "vsini_med": np.median(v),
            "vsini_median_clean": np.median(v),
            "vsini_mean": np.mean(v),

            "N_measurements": len(v),

            "SpType_original": join_unique(sub["SpType"]),
            "Source": join_unique(sub["Source"])
        })

    stars = pd.DataFrame(stars)

    conflicts = pd.DataFrame(
        conflicts,
        columns=[
            "Star_ID",
            "Reason",
            "SpType_original",
            "Source"
        ]
    )

    save_csv(
        conflicts,
        "B_Classification_Conflicts.csv"
    )

    if stars.empty:
        raise ValueError(
            "No eligible stars in the B catalogue."
        )

    if SAVE_OUTPUTS:

        stars.to_excel(
            OUT / "B_Star_Level_Catalog.xlsx",
            index=False
        )

    print(
        "B stars including class II:",
        len(stars)
    )

    print(
        "Excluded classification/velocity records:",
        len(conflicts)
    )

    stars = stars[
        stars["lum"].isin(LC)
    ].copy()

    print(
        "B stars selected for four panels:",
        len(stars)
    )

    return stars, fm_ids


# ============================================================
# Load the Be catalogue
# ============================================================

def load_be(path):

    print("\n" + "=" * 80)
    print("Be STAR CATALOG")
    print("=" * 80)

    sheet = "Yildiz_Bazli_Ortalama"

    with pd.ExcelFile(path) as xls:

        if sheet not in xls.sheet_names:
            raise ValueError(
                f"Be worksheet not found: {sheet}"
                f"\nAvailable worksheets: {xls.sheet_names}"
            )

        df = pd.read_excel(
            xls,
            sheet_name=sheet,
            dtype=object
        )

    df.columns = df.columns.astype(str).str.strip()

    required = {
        "Subtype_bin",
        "LC_clean",
        "vsini_median_clean"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in the Be catalogue: {missing}"
        )

    print("Initial Be stars:", len(df))

    df["Group"] = "Be"

    df["sn"] = df["Subtype_bin"].map(extract_bin)

    df["lum"] = (
        df["LC_clean"]
        .astype("string")
        .str.strip()
        .str.upper()
        .str.replace(r"E$", "", regex=True)
    )

    df["vsini_med"] = pd.to_numeric(
        df["vsini_median_clean"],
        errors="coerce"
    ).astype(float)

    # --------------------------------------------------------
    # Normalize Be identifiers
    # --------------------------------------------------------

    names = {
        re.sub(r"[^a-z0-9]", "", str(c).lower()): c
        for c in df.columns
    }

    ids = pd.Series(
        None,
        index=df.index,
        dtype=object
    )

    for key in [
        "hd",
        "hdid",
        "hdnumber",
        "hdno"
    ]:

        if key in names:

            ids = ids.combine_first(
                df[names[key]].map(hd_id)
            )

    for key in [
        "starid",
        "catid",
        "mainid",
        "objectid",
        "id",
        "star",
        "name",
        "starname",
        "hip"
    ]:

        if key in names:

            values = df[names[key]]

            if key == "hip":

                values = values.map(
                    lambda v:
                    "HIP" + str(v)
                    if pd.notna(v)
                    else None
                )

            ids = ids.combine_first(
                values.map(norm_id)
            )

    df["Star_ID"] = ids

    # --------------------------------------------------------
    # Select valid records
    # --------------------------------------------------------

    good = (
        df["sn"].notna()
        & df["lum"].isin(LC)
        & valid_velocity(df["vsini_med"])
    )

    save_csv(
        df.loc[~good],
        "Be_Excluded_Rows.csv"
    )

    df = df.loc[good].copy()
    df["sn"] = df["sn"].astype(int)

    duplicate = (
        df["Star_ID"].notna()
        & df["Star_ID"].duplicated(keep=False)
    )

    if duplicate.any():

        save_csv(
            df.loc[duplicate],
            "Be_Duplicate_IDs.csv"
        )

        raise ValueError(
            "Duplicate identifiers in the star-level Be catalogue."
        )

    if df["Star_ID"].isna().any():

        warnings.warn(
            "Some Be identifiers could not be resolved."
        )

    print("Selected Be stars:", len(df))

    print(
        "Identified Be stars:",
        df["Star_ID"].notna().sum()
    )

    return df


# ============================================================
# Bootstrap and statistical functions
# ============================================================

def boot_draw(v, rng):

    v = np.asarray(v, dtype=float)

    samples = rng.choice(
        v,
        size=(N_BOOT, len(v)),
        replace=True
    )

    return np.median(samples, axis=1)


def median_ci(v, rng):

    v = np.asarray(v, dtype=float)

    med = float(np.median(v))

    if len(v) < MIN_N_CI:
        return med, np.nan, np.nan

    lo, hi = np.percentile(
        boot_draw(v, rng),
        [2.5, 97.5]
    )

    return med, lo, hi


def describe(v, rng):

    v = np.asarray(v, dtype=float)

    med, lo, hi = median_ci(v, rng)

    q25, q75 = np.percentile(v, [25, 75])

    return {
        "N": len(v),
        "Mean_vsini": np.mean(v),
        "Median_vsini": med,

        "Std_vsini": (
            np.std(v, ddof=1)
            if len(v) > 1
            else np.nan
        ),

        "Q25": q25,
        "Q75": q75,
        "IQR": q75 - q25,

        "CI95_lower": lo,
        "CI95_upper": hi
    }


# ============================================================
# Linear regression and 68% confidence band
# ============================================================

def regression(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    n = len(x)

    if n < MIN_BINS_FIT or len(np.unique(x)) < 2:
        return None

    fit = linregress(x, y)

    x_dense = np.linspace(
        x.min(),
        x.max(),
        200
    )

    y_dense = fit.slope * x_dense + fit.intercept

    residuals = (
        y - (fit.slope * x + fit.intercept)
    )

    s_err = np.sqrt(
        np.sum(residuals**2) / (n - 2)
    )

    sxx = np.sum(
        (x - x.mean())**2
    )

    # 68% pointwise confidence band

    band = (
        t.ppf(0.84, n - 2)
        * s_err
        * np.sqrt(
            1 / n
            + (x_dense - x.mean())**2 / sxx
        )
    )

    return fit, x_dense, y_dense, band


# ============================================================
# Analysis
# ============================================================

def main():

    if SAVE_OUTPUTS:
        OUT.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)

    # Load catalogues

    b, fm_ids = load_b(B_PATH)
    be = load_be(BE_PATH)

    # ========================================================
    # Check Frémat identities in the Be sample
    # ========================================================

    be_ids = set(be["Star_ID"].dropna())

    fremat_in_be = fm_ids & be_ids
    fremat_missing_be = fm_ids - be_ids

    print("\n" + "=" * 80)
    print("FREMAT - Be CATALOG CROSS-MATCH")
    print("=" * 80)

    print("FREMAT unique stars:", len(fm_ids))

    print(
        "FREMAT stars already in selected Be sample:",
        len(fremat_in_be)
    )

    print(
        "FREMAT stars not in selected Be sample:",
        len(fremat_missing_be)
    )

    fremat_audit = pd.DataFrame([
        {
            "Star_ID": star,

            "In_selected_Be_sample":
                star in fremat_in_be,

            "Status": (
                "Already included in Be sample"
                if star in fremat_in_be
                else "Requires classification and quality review"
            )
        }
        for star in sorted(fm_ids)
    ])

    save_csv(
        fremat_audit,
        "Fremat_Be_Crossmatch.csv"
    )

    save_csv(
        pd.DataFrame({
            "Star_ID": sorted(fremat_missing_be)
        }),
        "Fremat_Missing_From_Selected_Be.csv"
    )

    # Do not automatically add unmatched Frémat stars.
    # Verify classifications, quality flags and apparent versus corrected velocities.

    # --------------------------------------------------------
    # Overlapping B and Be identities
    # --------------------------------------------------------

    common = (
        set(b["Star_ID"].dropna())
        & set(be["Star_ID"].dropna())
    )

    overlap = b[
        b["Star_ID"].isin(common)
    ].copy()

    save_csv(
        overlap,
        "B_Be_Overlap_Removed_From_B.csv"
    )

    # Retain overlapping stars in the Be group.

    b = b.loc[
        ~b["Star_ID"].isin(common)
    ].copy()

    assert not b["Star_ID"].isin(fm_ids).any()

    print("\n" + "=" * 80)

    print("Known B-Be overlaps removed:", len(common))
    print("Final B sample:", len(b))
    print("Final Be sample:", len(be))
    print("Total:", len(b) + len(be))

    if b.empty or be.empty:
        raise ValueError("The B or Be group is empty.")

    df = pd.concat(
        [b, be],
        ignore_index=True
    )

    print(
        "WARNING: Full Gaia/SIMBAD identity matching "
        "and comprehensive catalogue flag checks have not been performed."
    )

    # ========================================================
    # Star counts
    # ========================================================

    counts = pd.crosstab(
        df["lum"],
        df["Group"]
    ).reindex(
        index=LC,
        columns=["B", "Be"],
        fill_value=0
    )

    idx = pd.MultiIndex.from_product(
        [LC, range(10)],
        names=["lum", "sn"]
    )

    subcounts = pd.crosstab(
        [df["lum"], df["sn"]],
        df["Group"]
    ).reindex(
        index=idx,
        columns=["B", "Be"],
        fill_value=0
    )

    publication_counts = pd.DataFrame(
        index=[f"B{i}" for i in range(10)]
    )

    for lum in LC:

        publication_counts[lum] = [
            f"{subcounts.loc[(lum, s), 'B']} / "
            f"{subcounts.loc[(lum, s), 'Be']}"
            for s in range(10)
        ]

    publication_counts.loc["Total"] = [
        f"{counts.loc[lum, 'B']} / "
        f"{counts.loc[lum, 'Be']}"
        for lum in LC
    ]

    publication_counts.index.name = "Spectral Subtype"

    print("\n" + "=" * 80)
    print("TABLE: NUMBER OF B AND Be STARS")
    print("Each cell represents N(B) / N(Be)")
    print("=" * 80)

    print(publication_counts.to_string())

    print("\nLuminosity class totals:")
    print(counts.to_string())

    # ========================================================
    # Statistics by spectral subtype and luminosity class
    # ========================================================

    stats = pd.DataFrame([

        dict(
            Group=g,
            Luminosity_Class=l,
            Subtype=s,
            Spectral_Type=f"B{s}",

            **describe(
                z["vsini_med"],
                rng
            )
        )

        for (g, l, s), z in df.groupby(
            ["Group", "lum", "sn"]
        )
    ])

    summary = pd.DataFrame([

        dict(
            Group=g,
            Luminosity_Class=l,

            **describe(
                z["vsini_med"],
                rng
            )
        )

        for (g, l), z in df.groupby(
            ["Group", "lum"]
        )
    ])

    # ========================================================
    # Low-count spectral bins
    # ========================================================

    small_sample = stats.loc[
        stats["N"] < MIN_N_CI,
        [
            "Group",
            "Luminosity_Class",
            "Spectral_Type",
            "N",
            "Median_vsini"
        ]
    ].copy()

    small_sample["Luminosity_Class"] = pd.Categorical(
        small_sample["Luminosity_Class"],
        categories=LC,
        ordered=True
    )

    small_sample = small_sample.sort_values(
        ["Luminosity_Class", "Group", "Spectral_Type"]
    )

    small_sample["Status"] = (
        "Displayed; no confidence interval; excluded from fit"
    )

    print_table(
        "LOW-N SPECTRAL SUBTYPE BINS (N = 1 or 2)",
        small_sample,
        decimals=2
    )

    # ========================================================
    # B and Be median velocity differences
    # ========================================================

    comparisons = []

    for lum in LC:

        for sn in range(10):

            a = df.loc[
                (df["Group"] == "B")
                & (df["lum"] == lum)
                & (df["sn"] == sn),
                "vsini_med"
            ].to_numpy(float)

            e = df.loc[
                (df["Group"] == "Be")
                & (df["lum"] == lum)
                & (df["sn"] == sn),
                "vsini_med"
            ].to_numpy(float)

            if not len(a) or not len(e):
                continue

            ma = np.median(a)
            me = np.median(e)

            lo = np.nan
            hi = np.nan

            if min(len(a), len(e)) >= MIN_N_CI:

                delta_boot = (
                    boot_draw(e, rng)
                    - boot_draw(a, rng)
                )

                lo, hi = np.percentile(
                    delta_boot,
                    [2.5, 97.5]
                )

            comparisons.append({
                "Luminosity_Class": lum,
                "Spectral_Type": f"B{sn}",

                "N_B": len(a),
                "N_Be": len(e),

                "Median_B": ma,
                "Median_Be": me,

                "Delta_vsini_Be_minus_B": me - ma,

                "Delta_CI95_lower": lo,
                "Delta_CI95_upper": hi,

                "Ratio_Be_over_B": (
                    me / ma
                    if ma > 0
                    else np.nan
                ),

                "CI_status":
                    "Provisional: complete identity cross-match pending"
            })

    comparison = pd.DataFrame(comparisons)

    # ========================================================
    # Four-panel figure
    # ========================================================

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 8),
        sharex=True,
        sharey=True
    )

    fits = []

    for i, (ax, lum) in enumerate(zip(axes.flat, LC)):

        for group in ["B", "Be"]:

            z = stats[
                (stats["Group"] == group)
                & (stats["Luminosity_Class"] == lum)
            ].sort_values("Subtype")

            if z.empty:
                continue

            x = z["Subtype"].to_numpy(dtype=float)
            y = z["Median_vsini"].to_numpy(dtype=float)

            color = COLORS[group]
            marker = MARKERS[group]

            # ------------------------------------------------
            # Use the same x coordinate for B and Be points.
            # No horizontal offset.
            #
            # Group labels appear only in panel (a).
            # ------------------------------------------------

            ax.scatter(
                x,
                y,

                color=color,
                marker=marker,

                edgecolor="black",
                linewidth=0.5,

                s=MARKER_SIZES[group],

                label=(
                    f"{group} stars"
                    if i == 0
                    else "_nolegend_"
                ),

                zorder=MARKER_ZORDER[group]
            )

            # ------------------------------------------------
            # 95% bootstrap confidence intervals
            # ------------------------------------------------

            ok = (
                z["CI95_lower"].notna()
                & z["CI95_upper"].notna()
            ).to_numpy()

            if ok.any():

                yl = z["CI95_lower"].to_numpy(
                    dtype=float
                )[ok]

                yh = z["CI95_upper"].to_numpy(
                    dtype=float
                )[ok]

                lower_error = np.maximum(
                    y[ok] - yl,
                    0
                )

                upper_error = np.maximum(
                    yh - y[ok],
                    0
                )

                ax.errorbar(
                    x[ok],
                    y[ok],

                    yerr=[
                        lower_error,
                        upper_error
                    ],

                    fmt="none",
                    ecolor=color,

                    elinewidth=1.1,
                    capsize=3,
                    capthick=1.0,

                    alpha=0.85,
                    zorder=4
                )

            # ------------------------------------------------
            # Linear regression
            #
            # At least three stars per spectral bin
            # At least four eligible spectral bins
            # ------------------------------------------------

            fit_z = z[
                z["N"] >= MIN_N_FIT
            ]

            result = regression(
                fit_z["Subtype"],
                fit_z["Median_vsini"]
            )

            if result is not None:

                fit, xd, yd, band = result

                # Display fit parameters in the legends.

                ax.plot(
                    xd,
                    yd,
                    "--",

                    color=color,
                    linewidth=1.8,

                    label=(
                        rf"{group} fit "
                        rf"($m={fit.slope:.1f}"
                        rf"\pm{fit.stderr:.1f}$)"
                    ),

                    zorder=3
                )

                ax.fill_between(
                    xd,

                    yd - band,
                    yd + band,

                    color=color,
                    alpha=0.12,

                    linewidth=0,
                    zorder=1
                )

                fits.append({
                    "Group": group,
                    "Luminosity_Class": lum,

                    "N_stars_total":
                        int(z["N"].sum()),

                    "N_stars_in_fit":
                        int(fit_z["N"].sum()),

                    "N_subtypes_in_fit":
                        len(fit_z),

                    "Slope":
                        fit.slope,

                    "Slope_Error":
                        fit.stderr,

                    "Intercept":
                        fit.intercept,

                    "Intercept_Error":
                        fit.intercept_stderr,

                    "R_squared":
                        fit.rvalue**2,

                    "p_value":
                        fit.pvalue
                })

        # ----------------------------------------------------
        # Panel layout
        # ----------------------------------------------------

        ax.set_title(
            TITLES[lum],
            fontsize=14,
            pad=9
        )

        ax.set_xlim(-0.5, 9.5)

        ax.set_xticks(range(10))

        ax.set_xticklabels([
            f"B{j}" for j in range(10)
        ])

        ax.set_yticks(
            np.arange(0, 401, 50)
        )

        # Panel labels

        ax.text(
            0.025,
            0.95,

            f"({chr(97+i)})",

            transform=ax.transAxes,

            va="top",
            ha="left",

            fontweight="bold",
            fontsize=12
        )

        ax.tick_params(
            axis="both",
            which="major",
            direction="in",
            length=5
        )

        # ====================================================
        # Legend layout
        #
        # Panel (a): group labels and fit parameters
        # Panel (b): fit parameters only
        # Panel (c): fit parameters only
        # Panel (d): available fit parameters only
        #
        # Omit the Be class I fit if it does not satisfy the criteria.
        # ====================================================

        handles, labels = ax.get_legend_handles_labels()

        if handles:

            ax.legend(
                handles,
                labels,

                loc="upper right",
                fontsize=9,

                frameon=True,
                framealpha=0.95,
                edgecolor="0.8",

                borderpad=0.5,
                labelspacing=0.35,
                handlelength=2.4
            )

    # --------------------------------------------------------
    # Shared axis limits
    # --------------------------------------------------------

    max_velocity = stats[
        ["Median_vsini", "CI95_upper"]
    ].max().max()

    ymax = max(
        400,
        1.12 * max_velocity
    )

    axes.flat[0].set_ylim(0, ymax)

    fig.supxlabel(
        "Spectral Subtype",
        fontsize=15,
        y=0.035
    )

    fig.supylabel(
        r"Median $v\sin i$ (km s$^{-1}$)",
        fontsize=15,
        x=0.025
    )

    # --------------------------------------------------------
    # Panel spacing
    # --------------------------------------------------------

    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        bottom=0.115,
        top=0.94,
        wspace=0.045,
        hspace=0.15
    )

    # --------------------------------------------------------
    # Save figure
    # --------------------------------------------------------

    if SAVE_OUTPUTS:

        fig.savefig(
            OUT / "B_Be_rotation_4panels.png",
            dpi=600,
            bbox_inches="tight"
        )

        fig.savefig(
            OUT / "B_Be_rotation_4panels.pdf",
            bbox_inches="tight"
        )

    if SHOW:
        plt.show()

    plt.close(fig)

    # ========================================================
    # Regression results
    # ========================================================

    fit_df = pd.DataFrame(fits)

    print_table(
        "LINEAR REGRESSION RESULTS",
        fit_df
    )

    # ========================================================
    # Luminosity-class statistics
    # ========================================================

    print_table(
        "LUMINOSITY CLASS SUMMARY",
        summary
    )

    # --------------------------------------------------------
    # Median velocity comparison table
    # --------------------------------------------------------

    summary_table = []

    for lum in LC:

        b_row = summary[
            (summary["Group"] == "B")
            & (summary["Luminosity_Class"] == lum)
        ]

        be_row = summary[
            (summary["Group"] == "Be")
            & (summary["Luminosity_Class"] == lum)
        ]

        if b_row.empty or be_row.empty:
            continue

        mb = b_row["Median_vsini"].iloc[0]
        mbe = be_row["Median_vsini"].iloc[0]

        summary_table.append({
            "Luminosity_Class": lum,

            "N_B":
                int(b_row["N"].iloc[0]),

            "N_Be":
                int(be_row["N"].iloc[0]),

            "Median_B": mb,
            "Median_Be": mbe,

            "Difference_Be_minus_B": mbe - mb,

            "B_CI95_lower":
                b_row["CI95_lower"].iloc[0],

            "B_CI95_upper":
                b_row["CI95_upper"].iloc[0],

            "Be_CI95_lower":
                be_row["CI95_lower"].iloc[0],

            "Be_CI95_upper":
                be_row["CI95_upper"].iloc[0]
        })

    summary_table = pd.DataFrame(summary_table)

    print_table(
        "B AND Be MEDIAN ROTATIONAL VELOCITIES",
        summary_table,
        decimals=2
    )

    # ========================================================
    # Subtype-dependent comparisons
    # ========================================================

    print_table(
        "SUBTYPE-DEPENDENT B-Be COMPARISON",
        comparison
    )

    # ========================================================
    # LaTeX star-count table
    # ========================================================

    print("\n" + "=" * 80)
    print("LATEX TABLE - SAMPLE COUNTS")
    print("=" * 80)

    print(r"\begin{table}[htbp]")
    print(r"\centering")

    print(
        r"\caption{Number of B and Be stars "
        r"by spectral subtype and luminosity class. "
        r"Each entry gives $N_{\rm B}/N_{\rm Be}$.}"
    )

    print(r"\label{tab:subtype_counts}")
    print(r"\begin{tabular}{lcccc}")
    print(r"\hline\hline")

    print(
        r"Spectral subtype & V & IV & III & I \\"
    )

    print(r"\hline")

    for subtype, row in publication_counts.iterrows():

        name = subtype

        if subtype == "Total":

            print(r"\hline")
            name = r"\textbf{Total}"

        line = " & ".join(
            [name] + [str(row[lum]) for lum in LC]
        )

        print(line + r" \\")

    print(r"\hline\hline")
    print(r"\end{tabular}")
    print(r"\end{table}")

    # ========================================================
    # Workbook outputs
    # ========================================================

    if SAVE_OUTPUTS:

        notes = pd.DataFrame({
            "Note": [

                "Fremat et al. (2005) is excluded "
                "from the normal B sample.",

                "Fremat DOI: 10.1051/0004-6361:20042229",

                f"Fremat unique stars: {len(fm_ids)}",

                f"Fremat stars in selected Be sample: "
                f"{len(fremat_in_be)}",

                f"Fremat stars absent from selected Be sample: "
                f"{len(fremat_missing_be)}",

                "Missing Fremat stars are not automatically "
                "added to the Be sample.",

                "Apparent and gravity-darkening-corrected "
                "Fremat velocities require separate verification.",

                f"Zero exclusion: {EXCLUDE_ZERO}",

                f"Explicit SB exclusion: {EXCLUDE_EXPLICIT_SB}",

                f"Known overlaps removed: {len(common)}",

                "Complete identity cross-match is pending.",

                "B catalogue flags are not fully audited.",

                "The Be pre-cleaned catalogue is used as supplied.",

                "Within-bin comparison uses all available stars.",

                "Overall luminosity-class statistics are descriptive; "
                "spectral subtype composition is not controlled.",

                "Bootstrap difference intervals assume independent samples.",

                "No equal-N matching has been applied.",

                "Fits are descriptive and cross-sectional.",

                "Luminosity class II is excluded from the four panels.",

                "All markers are filled.",

                "No horizontal offsets are applied.",

                "Full legend is displayed only in panel (a).",

                "Only fit parameters are displayed in the "
                "legends of panels (b), (c), and (d).",

                "Bins with N < 3 have no bootstrap confidence interval "
                "and are excluded from regression fits.",

                "A minimum of four eligible spectral subtype bins "
                "is required for linear regression.",

                "KDE analysis has been removed."
            ]
        })

        with pd.ExcelWriter(
            OUT / "B_Be_Rotation_Comparison.xlsx",
            engine="openpyxl"
        ) as writer:

            counts.to_excel(
                writer,
                sheet_name="Sample_Counts"
            )

            subcounts.to_excel(
                writer,
                sheet_name="Subtype_Counts"
            )

            publication_counts.to_excel(
                writer,
                sheet_name="Publication_Counts"
            )

            stats.to_excel(
                writer,
                sheet_name="Subtype_Statistics",
                index=False
            )

            fit_df.to_excel(
                writer,
                sheet_name="Regression_Results",
                index=False
            )

            comparison.to_excel(
                writer,
                sheet_name="B_Be_Comparison",
                index=False
            )

            summary.to_excel(
                writer,
                sheet_name="Luminosity_Summary",
                index=False
            )

            summary_table.to_excel(
                writer,
                sheet_name="Publication_Summary",
                index=False
            )

            small_sample.to_excel(
                writer,
                sheet_name="Small_Sample_Bins",
                index=False
            )

            fremat_audit.to_excel(
                writer,
                sheet_name="Fremat_Audit",
                index=False
            )

            df.to_excel(
                writer,
                sheet_name="Selected_Stars",
                index=False
            )

            notes.to_excel(
                writer,
                sheet_name="Notes",
                index=False
            )

        print("\nOutputs saved to:", OUT)

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETED")
    print("=" * 80)


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":

    main()