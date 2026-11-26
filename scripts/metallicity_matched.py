# -*- coding: utf-8 -*-
"""
B and Be Stars - Metallicity Analysis

1. Gaia - Master Catalogue Cross-match
2. Removal of Fremat-related normal B records
3. Removal of duplicate and overlapping Gaia sources
4. Spectral subtype and luminosity class matching
5. Main-sequence matched ECDF
6. Appendix ECDF: IV, III, I
7. Independent comparisons for each spectral subtype
8. KS and Mann-Whitney permutation tests
9. Cliff's delta and bootstrap confidence intervals
10. Holm multiple-testing correction
11. Sensitivity analysis excluding B2 stars
"""

import re
from pathlib import Path
import os
import argparse
import matplotlib
matplotlib.use("Agg")  # Non-interactive, portable batch output
from collections import defaultdict
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from scipy import stats


# ============================================================
# Input paths and analysis settings
# ============================================================

BASE = Path(os.environ.get("BE_DATA_DIR", ".")).expanduser().resolve()

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--b-master", type=Path, required=True)
parser.add_argument("--be-master", type=Path, required=True)
parser.add_argument("--b-gaia", type=Path, required=True)
parser.add_argument("--be-gaia", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, default=Path("outputs/metallicity_matched"))
args = parser.parse_args()
B_MASTER_PATH = BASE / args.b_master
BE_MASTER_PATH = BASE / args.be_master
B_GAIA_PATH = BASE / args.b_gaia
BE_GAIA_PATH = BASE / args.be_gaia
OUT = args.output_dir

# Luminosity classes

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

# Random number generation

SEED = 42

# Simulation and resampling counts

N_PERM = 10000
N_REPEAT = 10000
N_BOOT = 10000

# Minimum sample size for independent subtype tests
# At least three stars are required in each group.
# Smaller groups are retained for descriptive statistics only.

MIN_TEST = 3

# Metallicity quality cuts

RUWE_MAX = 1.4
MH_MIN = -3.9
MH_MAX = 0.79

# Plot and output settings

PLOT_MAIN = True
PLOT_APPENDIX = True
PLOT_WITHOUT_B2 = False

SHOW = False

SAVE_OUTPUTS = True

if SAVE_OUTPUTS:
    OUT.mkdir(parents=True, exist_ok=True)

COLORS = {
    "B": "#0072B2",
    "Be": "#D55E00"
}


# ============================================================
# Plot styling
# ============================================================

mpl.rcParams.update({
    "font.family": "serif",

    "font.serif": [
        "Times New Roman",
        "DejaVu Serif"
    ],

    "mathtext.fontset": "stix",

    "axes.labelsize": 13,
    "axes.titlesize": 14,

    "xtick.labelsize": 12,
    "ytick.labelsize": 12,

    "axes.linewidth": 1.1,

    "xtick.direction": "in",
    "ytick.direction": "in",

    "xtick.top": True,
    "ytick.right": True,

    "figure.dpi": 300,
    "savefig.dpi": 600,

    "pdf.fonttype": 42,
    "ps.fonttype": 42
})


# ============================================================
# Read input workbooks
# ============================================================

def read_excel(path, sheet="Sheet1"):

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_excel(
        path,
        sheet_name=sheet,
        dtype=object
    )

    df.columns = df.columns.astype(str).str.strip()

    df = df.replace(
        r"^\s*$",
        np.nan,
        regex=True
    )

    return df


B_master = read_excel(
    B_MASTER_PATH
)

Be_master = read_excel(
    BE_MASTER_PATH,
    "Yildiz_Bazli_Ortalama"
)

Be_measurements = read_excel(
    BE_MASTER_PATH,
    "Final_Temiz_Olcumler"
)

print("=" * 100)
print("INITIAL MASTER CATALOGUES")
print("=" * 100)

print("B master rows:", len(B_master))
print("Be master stars:", len(Be_master))
print("Be measurement rows:", len(Be_measurements))


# ============================================================
# Normalize stellar identifiers
# ============================================================

def normalize_name(value):

    if pd.isna(value):
        return None

    s = str(value).strip().upper()

    s = (
        s.replace("MINUS", "-")
         .replace("PLUS", "+")
         .replace("−", "-")
    )

    if s in ["", "NAN", "NONE", "--"]:
        return None

    # HD and HIP identifiers

    m = re.fullmatch(
        r"(HD|HIP)\s*0*(\d+)(?:\.0+)?",
        s
    )

    if m:
        return m[1] + str(int(m[2]))

    # BD, CD and CPD identifiers

    m = re.fullmatch(
        r"(BD|CD|CPD|CP)\s*([+-])\s*0*(\d+)\s+0*(\d+)",
        s
    )

    if m:

        prefix = (
            "CPD"
            if m[1] == "CP"
            else m[1]
        )

        return (
            prefix
            + m[2]
            + str(int(m[3]))
            + " "
            + str(int(m[4]))
        )

    return re.sub(r"\s+", "", s)


def normalize_hd(value):

    if pd.isna(value):
        return None

    m = re.fullmatch(
        r"(?:HD\s*)?0*(\d+)(?:\.0+)?",
        str(value).strip(),
        re.I
    )

    if m and int(m[1]) > 0:
        return "HD" + str(int(m[1]))

    return None


def normalize_gaia(value):

    # Do not use a numeric source_id.
    # Excel may truncate significant digits.
    # Use the complete designation instead.

    m = re.fullmatch(
        r"Gaia\s+DR3\s+(\d+)",
        str(value).strip(),
        re.I
    )

    return m[1] if m else None


def get_aliases(row, columns):

    names = [
        normalize_hd(row.get("HD"))
    ]

    names.extend([
        normalize_name(row.get(c))
        for c in columns
    ])

    return {
        n for n in names
        if n is not None
    }


# ============================================================
# Match master catalogue identities
# ============================================================

def canonical_id(row, columns, links):

    h = normalize_hd(row.get("HD"))

    if h:
        return h

    names = [
        normalize_name(row.get(c))
        for c in columns
    ]

    names = [
        n for n in names
        if n is not None
    ]

    candidates = set().union(
        *(links.get(n, set()) for n in names)
    )

    if len(candidates) > 1:
        return None

    if len(candidates) == 1:
        return next(iter(candidates))

    return names[0] if names else None


def build_master(df, columns, extra=None):

    rows = df.to_dict("records")

    extra_rows = (
        []
        if extra is None
        else extra.to_dict("records")
    )

    extra_columns = [
        "Key",
        "Name",
        "catID"
    ]

    links = defaultdict(set)

    for records, cols in [
        (rows, columns),
        (extra_rows, extra_columns)
    ]:

        for row in records:

            h = normalize_hd(
                row.get("HD")
            )

            if h:

                for alias in get_aliases(row, cols):
                    links[alias].add(h)

    groups = defaultdict(list)
    lookup = defaultdict(set)

    for row in rows:

        star_id = canonical_id(
            row,
            columns,
            links
        )

        if star_id is None:
            continue

        groups[star_id].append(row)

        aliases = (
            get_aliases(row, columns)
            | {star_id}
        )

        for alias in aliases:
            lookup[alias].add(star_id)

    for row in extra_rows:

        star_id = canonical_id(
            row,
            extra_columns,
            links
        )

        if star_id in groups:

            for alias in get_aliases(
                row,
                extra_columns
            ):

                lookup[alias].add(star_id)

    return groups, lookup


B_groups, B_lookup = build_master(
    B_master,
    ["catID"]
)

Be_groups, Be_lookup = build_master(
    Be_master,
    ["Key", "Name"],
    extra=Be_measurements
)


# ============================================================
# Frémat and spectroscopic binary checks
# ============================================================

# Fremat et al. (2005)
# DOI: 10.1051/0004-6361:20042229
#
# This observational catalogue focuses on Be stars.
# Do not include these stars in the normal B sample.
#
# Do not automatically add unmatched stars to the Be sample.
# Verify their classifications first.

FREMAT_IDS = {
    star_id

    for star_id, rows in B_groups.items()

    if any(
        "FREMAT" in str(
            r.get("Source", "")
        ).upper()

        for r in rows
    )
}

SB_IDS = {
    star_id

    for star_id, rows in B_groups.items()

    if any(
        re.search(
            r"SB[12]?\b",
            str(r.get("SpType", "")).upper()
        )

        for r in rows
    )
}

print("\n" + "=" * 100)
print("FREMAT AND BINARY CONTROL")
print("=" * 100)

print(
    "Fremat unique identities:",
    len(FREMAT_IDS)
)

print(
    "Explicit spectroscopic binaries:",
    len(SB_IDS)
)


# ============================================================
# Spectral subtype and luminosity class
# ============================================================

def parse_spectral_type(value):

    if pd.isna(value):
        return None

    s = re.sub(
        r"\s+",
        "",
        str(value).upper()
    )

    # Spectral subtype binning:
    # B0.5 -> B0
    # B2.5 -> B2
    # B3/B4 -> B3

    m = re.match(
        r"^BN?([0-9])(?:\.\d+)?"
        r"(?:(?:/|-)(?:B|A)?\d(?:\.\d+)?)?",
        s
    )

    if not m:
        return None

    suffix = s[m.end():]

    if "VI" in suffix:
        return None

    classes = re.findall(
        r"IV|III|II|V|I",
        suffix
    )

    if not classes:
        return None

    subtype = int(m[1])

    lum = max(
        classes,
        key=RANK.get
    )

    return subtype, lum


def classification(rows, group):

    classes = set()

    for row in rows:

        if group == "B":

            result = parse_spectral_type(
                row.get("SpType")
            )

        else:

            subtype = str(
                row.get("Subtype_bin")
            )

            lum = row.get("LC_clean")

            if (
                re.fullmatch(r"B[0-9]", subtype)
                and lum in RANK
            ):

                result = (
                    int(subtype[1:]),
                    lum
                )

            else:
                result = None

        if result is not None:
            classes.add(result)

    # Require one consistent classification.

    if len(classes) != 1:
        return None

    return next(iter(classes))


# ============================================================
# Read Gaia catalogues
# ============================================================

def read_gaia(path):

    df = read_excel(path)

    df["Gaia_ID"] = df["designation"].map(
        normalize_gaia
    )

    for col in [
        "mh_gspphot",
        "ruwe",
        "separation_arcsec"
    ]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    return df


B_gaia = read_gaia(B_GAIA_PATH)
Be_gaia = read_gaia(BE_GAIA_PATH)

B_gaia_ids = set(
    B_gaia["Gaia_ID"].dropna()
)

Be_gaia_ids = set(
    Be_gaia["Gaia_ID"].dropna()
)

common_gaia_ids = (
    B_gaia_ids & Be_gaia_ids
)

print("\n" + "=" * 100)
print("GAIA CATALOGUE CONTROL")
print("=" * 100)

print("B Gaia rows:", len(B_gaia))
print("Be Gaia rows:", len(Be_gaia))

print("Unique B Gaia IDs:", len(B_gaia_ids))
print("Unique Be Gaia IDs:", len(Be_gaia_ids))

print("Common Gaia IDs:", len(common_gaia_ids))


# ============================================================
# 9. GAIA - MASTER CATALOGUE CROSS-MATCH
# ============================================================

def crossmatch(df, group):

    if group == "B":

        groups = B_groups
        lookup = B_lookup

    else:

        groups = Be_groups
        lookup = Be_lookup

    accepted = []
    rejected = []

    for row in df.to_dict("records"):

        name = normalize_name(
            row.get("input_name")
        )

        candidates = lookup.get(
            name,
            set()
        )

        star_id = None
        reason = None

        if len(candidates) != 1:

            reason = (
                "Missing/ambiguous master match"
            )

        elif row["Gaia_ID"] is None:

            reason = "Missing Gaia designation"

        else:

            star_id = next(iter(candidates))

            if group == "B":

                if star_id in FREMAT_IDS:

                    reason = "Fremat-related"

                elif star_id in SB_IDS:

                    reason = "Explicit SB"

                elif row["Gaia_ID"] in Be_gaia_ids:

                    reason = "Common Gaia source"

                elif (
                    name in Be_lookup
                    or star_id in Be_groups
                ):

                    reason = "Be master identity"

        if reason is None:

            cl = classification(
                groups[star_id],
                group
            )

            mh = row["mh_gspphot"]
            ruwe = row["ruwe"]

            if cl is None:

                reason = (
                    "Missing/conflicting classification"
                )

            elif not (
                np.isfinite(mh)
                and np.isfinite(ruwe)
                and ruwe < RUWE_MAX
                and MH_MIN < mh < MH_MAX
            ):

                reason = "Metallicity/RUWE quality filter"

        if reason:

            rejected.append(
                dict(
                    row,
                    Star_ID=star_id,
                    Reason=reason
                )
            )

            continue

        subtype, lum = cl

        accepted.append(
            dict(
                row,

                Star_ID=star_id,
                Group=group,

                Subtype=subtype,
                Spectral_Type=f"B{subtype}",

                LC=lum,
                Metallicity=float(mh)
            )
        )

    data = pd.DataFrame(accepted)

    if data.empty:
        raise ValueError(
            f"{group}: No eligible matched stars."
        )

    # --------------------------------------------------------
    # Check whether a master identity matches multiple Gaia sources.
    # --------------------------------------------------------

    multiple_gaia = set(

        data.groupby("Star_ID")["Gaia_ID"]

        .nunique()

        .loc[lambda x: x > 1]

        .index
    )

    keep = []

    for _, sub in data.groupby(
        "Gaia_ID",
        sort=False
    ):

        conflict = (
            sub["Star_ID"].nunique() > 1

            or sub["Star_ID"].isin(
                multiple_gaia
            ).any()

            or len(
                sub[["Subtype", "LC"]]
                .drop_duplicates()
            ) > 1

            or sub["Metallicity"].nunique() > 1
        )

        if conflict:

            rejected.extend(

                sub.assign(
                    Reason=(
                        "Conflicting Gaia/master "
                        "identity or values"
                    )
                ).to_dict("records")

            )

            continue

        # For identical duplicate sources, retain the smallest angular separation.

        chosen = sub.sort_values(
            "separation_arcsec",
            kind="stable"
        ).iloc[[0]]

        keep.append(chosen)

    if not keep:
        raise ValueError(
            f"{group}: No unique eligible stars."
        )

    result = pd.concat(
        keep,
        ignore_index=True
    )

    rejected = pd.DataFrame(rejected)

    print("\n" + "=" * 100)
    print(f"{group} CROSS-MATCH RESULTS")
    print("=" * 100)

    print("Unique eligible stars:", len(result))

    if not rejected.empty:

        print(
            rejected["Reason"]
            .value_counts()
            .to_string()
        )

    return result, rejected


B_unique, B_rejected = crossmatch(
    B_gaia,
    "B"
)

Be_unique, Be_rejected = crossmatch(
    Be_gaia,
    "Be"
)

# Final identity checks

assert not B_unique["Gaia_ID"].duplicated().any()

assert not Be_unique["Gaia_ID"].duplicated().any()

assert not (
    set(B_unique["Gaia_ID"])
    & set(Be_unique["Gaia_ID"])
)

assert not B_unique["Star_ID"].isin(
    FREMAT_IDS
).any()


# ============================================================
# Sample counts
# ============================================================

all_unique = pd.concat(
    [B_unique, Be_unique],
    ignore_index=True
)

available_counts = pd.crosstab(
    all_unique["LC"],
    all_unique["Group"]
).reindex(
    index=LC,
    columns=["B", "Be"],
    fill_value=0
)

print("\n" + "=" * 100)
print("AVAILABLE STARS BEFORE EQUAL-N MATCHING")
print("=" * 100)

print(available_counts.to_string())


# ============================================================
# Statistical functions
# ============================================================

def ecdf(data):

    x = np.sort(
        np.asarray(data, dtype=float)
    )

    y = np.arange(
        1,
        len(x) + 1
    ) / len(x)

    return x, y


def ks_distance(a, e):

    x = np.unique(
        np.r_[a, e]
    )

    Fa = np.searchsorted(
        np.sort(a),
        x,
        side="right"
    ) / len(a)

    Fe = np.searchsorted(
        np.sort(e),
        x,
        side="right"
    ) / len(e)

    return np.max(
        np.abs(Fa - Fe)
    )


def holm_correction(pvalues):

    p = np.asarray(
        pvalues,
        dtype=float
    )

    adjusted = np.full(
        p.shape,
        np.nan
    )

    valid = np.flatnonzero(
        np.isfinite(p)
    )

    if len(valid) == 0:
        return adjusted

    order = valid[
        np.argsort(p[valid])
    ]

    correction = (
        p[order]
        * (
            len(order)
            - np.arange(len(order))
        )
    )

    adjusted[order] = np.minimum(
        1.0,
        np.maximum.accumulate(correction)
    )

    return adjusted


# ============================================================
# Independent subtype permutation tests
#
# Do not equalize group sizes for these tests.
# Use all available stars in each spectral subtype.
#
# Evaluate KS and Mann–Whitney U statistics on the same permutation draws.
# ============================================================

def subtype_permutation_test(a, e, rng):

    n = len(a)
    m = len(e)

    values = np.r_[a, e]

    order = np.argsort(
        values,
        kind="stable"
    )

    sorted_values = values[order]

    # Evaluate ECDF steps at the ends of tied metallicity values.

    tie_ends = np.flatnonzero(
        np.r_[
            sorted_values[1:] != sorted_values[:-1],
            True
        ]
    )

    ranks = stats.rankdata(
        sorted_values,
        method="average"
    )

    original_labels = order < n

    def calculate_statistics(labels):

        cum_b = np.cumsum(
            labels
        )[tie_ends]

        cum_be = (
            tie_ends + 1 - cum_b
        )

        D = np.max(
            np.abs(
                cum_b / n
                - cum_be / m
            )
        )

        U = (
            ranks[labels].sum()
            - n * (n + 1) / 2
        )

        return D, U

    D_observed, U_observed = (
        calculate_statistics(original_labels)
    )

    # Number of possible label allocations

    total_combinations = comb(
        n + m,
        n
    )

    # Use exact permutations for small samples when feasible.

    exact = (
        total_combinations <= N_PERM
    )

    if exact:

        draws = combinations(
            range(n + m),
            n
        )

        method = "Exact"

    else:

        draws = (
            rng.choice(
                n + m,
                size=n,
                replace=False
            )

            for _ in range(N_PERM)
        )

        method = "Monte Carlo"

    ks_hits = 0
    mw_hits = 0

    U_center = n * m / 2

    for indices in draws:

        labels = np.zeros(
            n + m,
            dtype=bool
        )

        labels[list(indices)] = True

        D_perm, U_perm = (
            calculate_statistics(labels)
        )

        ks_hits += (
            D_perm >= D_observed - 1e-12
        )

        mw_hits += (
            abs(U_perm - U_center)

            >= abs(U_observed - U_center)
            - 1e-12
        )

    if exact:

        denominator = total_combinations
        addition = 0

    else:

        denominator = N_PERM + 1
        addition = 1

    p_ks = (
        ks_hits + addition
    ) / denominator

    p_mw = (
        mw_hits + addition
    ) / denominator

    # Cliff's delta
    #
    # Positive values indicate that B stars tend to have higher metallicity than Be stars.
    #
    # Negative values indicate the reverse tendency.

    cliff_delta = (
        2 * U_observed / (n * m)
        - 1
    )

    return (
        D_observed,
        U_observed,
        p_ks,
        p_mw,
        cliff_delta,
        method
    )


# ============================================================
# Independent analysis of each spectral subtype
# ============================================================

def independent_subtype_analysis():

    rng = np.random.default_rng(
        SEED + 100
    )

    rows = []

    for lum in LC:

        for subtype in range(10):

            a = B_unique.loc[
                (B_unique["LC"] == lum)

                & (
                    B_unique["Subtype"]
                    == subtype
                ),

                "Metallicity"
            ].to_numpy(float)

            e = Be_unique.loc[
                (Be_unique["LC"] == lum)

                & (
                    Be_unique["Subtype"]
                    == subtype
                ),

                "Metallicity"
            ].to_numpy(float)

            n_b = len(a)
            n_be = len(e)

            median_b = (
                np.median(a)
                if n_b
                else np.nan
            )

            median_be = (
                np.median(e)
                if n_be
                else np.nan
            )

            row = {
                "LC": lum,

                "TT": f"B{subtype}",

                "N_B": n_b,
                "N_Be": n_be,

                "Median_B": median_b,
                "Median_Be": median_be,

                "Delta": (
                    median_b - median_be
                ),

                "CI_low": np.nan,
                "CI_high": np.nan,

                "KS_D": np.nan,
                "KS_p": np.nan,

                "MW_U": np.nan,
                "MW_p": np.nan,

                "Cliff_delta": np.nan,

                "Status": (
                    "No common sample"

                    if min(n_b, n_be) == 0

                    else "Descriptive only"
                )
            }

            # ------------------------------------------------
            # Retain medians for groups with N < 3.
            # Do not perform inferential tests for these groups.
            # ------------------------------------------------

            if min(n_b, n_be) >= MIN_TEST:

                (
                    D,
                    U,
                    p_ks,
                    p_mw,
                    delta,
                    method

                ) = subtype_permutation_test(
                    a,
                    e,
                    rng
                )

                # Bootstrap median difference

                boot_b = np.median(

                    rng.choice(
                        a,

                        size=(N_BOOT, n_b),

                        replace=True
                    ),

                    axis=1
                )

                boot_be = np.median(

                    rng.choice(
                        e,

                        size=(N_BOOT, n_be),

                        replace=True
                    ),

                    axis=1
                )

                boot_delta = (
                    boot_b - boot_be
                )

                lo, hi = np.percentile(
                    boot_delta,
                    [2.5, 97.5]
                )

                row.update({

                    "CI_low": lo,
                    "CI_high": hi,

                    "KS_D": D,
                    "KS_p": p_ks,

                    "MW_U": U,
                    "MW_p": p_mw,

                    "Cliff_delta": delta,

                    "Status": method
                })

            rows.append(row)

    results = pd.DataFrame(rows)

    # --------------------------------------------------------
    # Holm correction for eligible subtype tests.
    #
    # Correct KS and Mann–Whitney tests as separate families.
    # Exclude untested rows from the correction.
    # --------------------------------------------------------

    results["KS_p_Holm"] = holm_correction(
        results["KS_p"]
    )

    results["MW_p_Holm"] = holm_correction(
        results["MW_p"]
    )

    return results


subtype_results = (
    independent_subtype_analysis()
)


# ============================================================
# Report independent subtype comparisons
# ============================================================

main_subtypes = subtype_results.loc[
    subtype_results["LC"] == "V"
].copy()

appendix_subtypes = subtype_results.loc[
    subtype_results["LC"].isin(
        ["IV", "III", "I"]
    )
].copy()

# Retain bins with at least one star in each population.

appendix_common = appendix_subtypes.loc[

    (appendix_subtypes["N_B"] > 0)

    & (appendix_subtypes["N_Be"] > 0)

].copy()

print("\n" + "=" * 120)
print("INDEPENDENT SPECTRAL SUBTYPE ANALYSIS - CLASS V")
print("All available stars; no equal-N subsampling")
print("=" * 120)

print(
    main_subtypes.round(5)
    .to_string(index=False)
)

print("\n" + "=" * 120)
print("INDEPENDENT SPECTRAL SUBTYPE ANALYSIS - APPENDIX")
print("Classes IV, III and I")
print("=" * 120)

print(
    appendix_common.round(5)
    .to_string(index=False)
)

print("\n" + "=" * 100)
print("MULTIPLE TESTING CONTROL")
print("=" * 100)

print(
    "Number of valid KS tests:",
    subtype_results["KS_p"].notna().sum()
)

print(
    "Number of valid MW tests:",
    subtype_results["MW_p"].notna().sum()
)

significant_subtypes = subtype_results.loc[
    subtype_results["KS_p_Holm"] < 0.05
].copy()

print("\nSignificant KS comparisons after Holm correction:")

print(
    significant_subtypes[
        [
            "LC",
            "TT",
            "N_B",
            "N_Be",
            "Delta",
            "KS_D",
            "KS_p",
            "KS_p_Holm",
            "Cliff_delta"
        ]
    ].round(5).to_string(index=False)
)


# ============================================================
# Equal-size matched ECDF analysis
#
#
# For each spectral subtype:
# N_matched = min(N_B, N_Be)
#
# Ensure identical subtype distributions.
# ============================================================

def pooled_analysis(
    lum,
    rng,
    exclude_subtypes=()
):

    parts = []
    rows = []
    strata = []

    for subtype in range(10):

        if subtype in exclude_subtypes:
            continue

        a = B_unique.loc[
            (B_unique["LC"] == lum)

            & (
                B_unique["Subtype"]
                == subtype
            )
        ].copy()

        e = Be_unique.loc[
            (Be_unique["LC"] == lum)

            & (
                Be_unique["Subtype"]
                == subtype
            )
        ].copy()

        n = min(len(a), len(e))

        rows.append({

            "LC": lum,

            "TT": f"B{subtype}",

            "N_B": len(a),
            "N_Be": len(e),

            "N_matched": n
        })

        if n == 0:
            continue

        av = a["Metallicity"].to_numpy(float)
        ev = e["Metallicity"].to_numpy(float)

        strata.append(
            (av, ev, n)
        )

        parts.append((

            a.iloc[
                rng.choice(
                    len(a),
                    n,
                    replace=False
                )
            ],

            e.iloc[
                rng.choice(
                    len(e),
                    n,
                    replace=False
                )
            ]
        ))

    count_table = pd.DataFrame(rows)

    if not parts:

        return (
            None,
            count_table,
            None,
            None
        )

    matched_b = pd.concat(
        [x[0] for x in parts],
        ignore_index=True
    )

    matched_be = pd.concat(
        [x[1] for x in parts],
        ignore_index=True
    )

    assert (

        matched_b.groupby("Subtype").size()

        .equals(

            matched_be.groupby("Subtype").size()
        )
    )

    a = matched_b[
        "Metallicity"
    ].to_numpy(float)

    e = matched_be[
        "Metallicity"
    ].to_numpy(float)

    n = len(a)

    assert n == len(e)

    combined = pd.concat(
        [matched_b, matched_be],
        ignore_index=True
    )

    # --------------------------------------------------------
    # Stratified permutation test
    # --------------------------------------------------------

    labels = combined["Group"].eq(
        "B"
    ).to_numpy(int)

    order = np.argsort(

        combined["Metallicity"].to_numpy(),

        kind="mergesort"
    )

    sorted_values = combined[
        "Metallicity"
    ].to_numpy()[order]

    tie_ends = np.flatnonzero(
        np.r_[
            sorted_values[1:] != sorted_values[:-1],
            True
        ]
    )

    groups = list(

        combined.groupby(
            ["LC", "Subtype"],
            sort=True
        ).indices.values()
    )

    def calculate_D(lab):

        c = np.cumsum(
            lab[order]
        )[tie_ends]

        return np.max(
            np.abs(
                c / n
                - (tie_ends + 1 - c) / n
            )
        )

    D = calculate_D(labels)

    hits = 0

    for _ in range(N_PERM):

        lab = labels.copy()

        for indices in groups:

            lab[indices] = rng.permutation(
                labels[indices]
            )

        hits += (
            calculate_D(lab)
            >= D - 1e-12
        )

    p_perm = (
        hits + 1
    ) / (N_PERM + 1)

    # --------------------------------------------------------
    # 10,000 random matches
    # --------------------------------------------------------

    sensitivity = np.empty(
        (N_REPEAT, 3)
    )

    for j in range(N_REPEAT):

        rb = []
        re_ = []

        for av, ev, k in strata:

            rb.append(
                rng.choice(
                    av,
                    k,
                    replace=False
                )
            )

            re_.append(
                rng.choice(
                    ev,
                    k,
                    replace=False
                )
            )

        rb = np.concatenate(rb)
        re_ = np.concatenate(re_)

        sensitivity[j] = [

            np.mean(rb) - np.mean(re_),

            np.median(rb) - np.median(re_),

            ks_distance(rb, re_)
        ]

    result = {

        "LC": lum,

        "N_each": n,

        "N_common_subtypes": len(strata),

        "Mean_B": np.mean(a),
        "Mean_Be": np.mean(e),

        "Median_B": np.median(a),
        "Median_Be": np.median(e),

        "Delta": (
            np.median(a)
            - np.median(e)
        ),

        "KS_D": D,

        "p_perm": p_perm,

        "Positive_median_percent": (
            100 * np.mean(
                sensitivity[:, 1] > 0
            )
        )
    }

    for i, key in enumerate([

        "Mean_delta",

        "Median_delta",

        "KS_D"
    ]):

        percentiles = np.percentile(
            sensitivity[:, i],
            [2.5, 50, 97.5]
        )

        for q, value in zip(
            ["P025", "P50", "P975"],
            percentiles
        ):

            result[
                key + "_" + q
            ] = value

    return (
        result,
        count_table,
        combined,
        (a, e)
    )


# ============================================================
# ECDF analyses for classes V, IV, III and I
# ============================================================

pooled_results = []
pooled_counts = []
pooled_stars = []

plot_data = {}

# Use separate seeded random number streams for these analyses.

rng_appendix = np.random.default_rng(SEED)

for lum in LC:

    rng = (

        np.random.default_rng(SEED)

        if lum == "V"

        else rng_appendix
    )

    result, counts, matched, values = (
        pooled_analysis(
            lum,
            rng
        )
    )

    pooled_counts.append(counts)

    if result is None:
        continue

    pooled_results.append(result)

    pooled_stars.append(matched)

    plot_data[lum] = {
        "Result": result,
        "Values": values
    }

pooled_results = pd.DataFrame(
    pooled_results
)

pooled_counts = pd.concat(
    pooled_counts,
    ignore_index=True
)

pooled_stars = pd.concat(
    pooled_stars,
    ignore_index=True
)

# Holm correction across four luminosity classes

pooled_results["Holm_p"] = holm_correction(
    pooled_results["p_perm"]
)

print("\n" + "=" * 120)
print("POOLED MATCHED ECDF RESULTS")
print("=" * 120)

print(
    pooled_results.round(6)
    .to_string(index=False)
)

print("\n" + "=" * 100)
print("MATCHING COUNTS")
print("=" * 100)

print(
    pooled_counts.to_string(index=False)
)


# ============================================================
# ECDF plotting function
# ============================================================

def plot_ecdf(
    ax,
    a,
    e,
    result,
    title=None,
    panel=None,
    legend=True,
    main=False
):

    xb, yb = ecdf(a)
    xe, ye = ecdf(e)

    n = len(a)

    x_all = np.unique(
        np.r_[a, e]
    )

    Fb = np.searchsorted(
        xb,
        x_all,
        side="right"
    ) / len(a)

    Fe = np.searchsorted(
        xe,
        x_all,
        side="right"
    ) / len(e)

    idx = np.argmax(
        np.abs(Fb - Fe)
    )

    x_max = x_all[idx]

    y_low = min(Fb[idx], Fe[idx])

    y_high = max(Fb[idx], Fe[idx])

    # ECDF curves

    line_b, = ax.step(

        np.r_[-4, xb, 1],

        np.r_[0, yb, 1],

        where="post",

        color=COLORS["B"],

        linewidth=1.7,

        label=(
            f"B stars ($N={n}$)"
            if main
            else "B stars"
        )
    )

    line_be, = ax.step(

        np.r_[-4, xe, 1],

        np.r_[0, ye, 1],

        where="post",

        color=COLORS["Be"],

        linewidth=1.7,

        label=(
            f"Be stars ($N={n}$)"
            if main
            else "Be stars"
        )
    )

    # Maximum KS separation

    ax.vlines(

        x_max,

        y_low,
        y_high,

        color="black",

        linewidth=1.5
    )

    if title:

        ax.set_title(
            title,
            fontsize=14,
            pad=9
        )

    if panel:

        ax.text(

            0.025,
            0.95,

            panel,

            transform=ax.transAxes,

            va="top",
            ha="left",

            fontsize=12,
            fontweight="bold"
        )

    ax.set_xlim(-4, 1)
    ax.set_ylim(-0.025, 1.025)

    ax.set_xticks(
        [-4, -3, -2, -1, 0, 1]
    )

    ax.set_yticks(
        np.arange(0, 1.01, 0.2)
    )

    ax.tick_params(
        direction="in",
        top=True,
        right=True,
        length=5
    )

    ax.grid(False)

    if legend:

        if main:

            ax.legend(
                loc="upper left",
                frameon=False,
                fontsize=11
            )

        else:

            ax.legend(

                handles=[line_b, line_be],

                loc="upper left",

                bbox_to_anchor=(0.03, 0.89),

                frameon=False,

                fontsize=11
            )

    D = result["KS_D"]
    p = result["p_perm"]

    # Scientific notation for small p-values

    if p < 0.001:

        p_string = f"{p:.2e}"

    else:

        p_string = f"{p:.3f}"

    # --------------------------------------------------------
    # Position statistics at the lower left to reduce overlap.
    # --------------------------------------------------------

    ax.text(

        0.045,
        0.075,

        rf"$N_{{\rm B}}=N_{{\rm Be}}={n}$"
        "\n"
        rf"$D_{{\rm KS}}={D:.3f}$"
        "\n"
        rf"$p_{{\rm perm}}={p_string}$",

        transform=ax.transAxes,

        ha="left",
        va="bottom",

        fontsize=11
    )


def finish_figure(fig, filename):

    if SAVE_OUTPUTS:

        fig.savefig(

            OUT / f"{filename}.png",

            dpi=600,

            bbox_inches="tight"
        )

        fig.savefig(

            OUT / f"{filename}.pdf",

            bbox_inches="tight"
        )

    if SHOW:
        plt.show()

    plt.close(fig)


# ============================================================
# Class V ECDF
# ============================================================

if PLOT_MAIN and "V" in plot_data:

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    a, e = plot_data["V"]["Values"]

    result = plot_data["V"]["Result"]

    plot_ecdf(

        ax,

        a,
        e,

        result,

        title=None,

        legend=True,

        main=True
    )

    ax.set_xlabel(
        r"Metallicity, [M/H]$_{\rm GSP-Phot}$ [dex]"
    )

    ax.set_ylabel(
        "Cumulative probability"
    )

    ax.text(

        0.97,
        0.07,

        "Luminosity class V\n"
        "Spectral subtype-matched samples",

        transform=ax.transAxes,

        ha="right",
        va="bottom",

        fontsize=10
    )

    plt.tight_layout()

    finish_figure(
        fig,
        "Fig7_ECDF_Matched_V"
    )


# ============================================================
# Three-panel ECDF for evolved stars
# ============================================================

if PLOT_APPENDIX:

    fig, axes = plt.subplots(

        1,
        3,

        figsize=(15, 4.8),

        sharex=True,
        sharey=True
    )

    for i, (ax, lum) in enumerate(

        zip(
            axes,
            ["IV", "III", "I"]
        )
    ):

        if lum not in plot_data:

            ax.set_title(
                TITLES[lum]
            )

            ax.text(

                0.5,
                0.5,

                "No matched sample",

                transform=ax.transAxes,

                ha="center",
                va="center"
            )

            continue

        a, e = plot_data[lum]["Values"]

        result = plot_data[lum]["Result"]

        plot_ecdf(

            ax,

            a,
            e,

            result,

            title=TITLES[lum],

            panel=f"({chr(97+i)})",

            legend=(i == 0),

            main=False
        )

    fig.supxlabel(

        r"Metallicity, [M/H]$_{\rm GSP-Phot}$ [dex]",

        fontsize=15,

        y=0.025
    )

    fig.supylabel(

        "Cumulative probability",

        fontsize=15,

        x=0.015
    )

    fig.subplots_adjust(

        left=0.065,
        right=0.985,

        bottom=0.15,
        top=0.90,

        wspace=0.07
    )

    finish_figure(
        fig,
        "FigA1_ECDF_3panels"
    )


# ============================================================
# Sensitivity analysis excluding B2 stars
#
# Assess the influence of B2 stars on the class V comparison.
# Repeat the analysis without B2 stars.
#
# Exploratory sensitivity check.
# ============================================================

(
    without_b2_result,

    without_b2_counts,

    without_b2_stars,

    without_b2_values

) = pooled_analysis(

    "V",

    np.random.default_rng(
        SEED + 200
    ),

    exclude_subtypes=(2,)
)

without_b2_table = pd.DataFrame(
    [without_b2_result]
    if without_b2_result is not None
    else []
)

print("\n" + "=" * 120)
print("SENSITIVITY ANALYSIS EXCLUDING B2 STARS")
print("=" * 120)

print(
    without_b2_table.round(6)
    .to_string(index=False)
)

if (
    PLOT_WITHOUT_B2
    and without_b2_result is not None
):

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    a, e = without_b2_values

    plot_ecdf(

        ax,

        a,
        e,

        without_b2_result,

        title="Main Sequence - B2 Excluded",

        legend=True,

        main=True
    )

    ax.set_xlabel(
        r"Metallicity, [M/H]$_{\rm GSP-Phot}$ [dex]"
    )

    ax.set_ylabel(
        "Cumulative probability"
    )

    plt.tight_layout()

    finish_figure(
        fig,
        "ECDF_V_without_B2"
    )


# ============================================================
# Low-count spectral bins
# ============================================================

low_n = subtype_results.loc[

    (subtype_results["N_B"] > 0)

    & (subtype_results["N_Be"] > 0)

    & (

        subtype_results[
            ["N_B", "N_Be"]
        ].min(axis=1)

        < MIN_TEST
    )

].copy()

print("\n" + "=" * 100)
print("LOW-N SUBTYPE BINS")
print("Descriptive results only")
print("=" * 100)

print(

    low_n[

        [

            "LC",

            "TT",

            "N_B",

            "N_Be",

            "Median_B",

            "Median_Be",

            "Delta",

            "Status"
        ]

    ].round(4).to_string(index=False)
)


# ============================================================
# Compact subtype comparison tables
# ============================================================

publication_columns = [

    "LC",

    "TT",

    "N_B",

    "N_Be",

    "Median_B",

    "Median_Be",

    "Delta",

    "KS_D",

    "KS_p",

    "KS_p_Holm",

    "Cliff_delta"
]

publication_v = main_subtypes[
    publication_columns
].copy()

publication_appendix = appendix_common[
    publication_columns
].copy()

print("\n" + "=" * 120)
print("PUBLICATION TABLE - MAIN SEQUENCE")
print("=" * 120)

print(
    publication_v.round(4)
    .to_string(
        index=False,
        na_rep="--"
    )
)

print("\n" + "=" * 120)
print("PUBLICATION TABLE - APPENDIX")
print("=" * 120)

print(
    publication_appendix.round(4)
    .to_string(
        index=False,
        na_rep="--"
    )
)


# ============================================================
# LaTeX table function
# ============================================================

def latex_number(value, decimals=3):

    if pd.isna(value):
        return "--"

    return f"{value:.{decimals}f}"


def latex_p(value):

    if pd.isna(value):
        return "--"

    if value < 0.001:

        mantissa, exponent = (
            f"{value:.2e}".split("e")
        )

        return (

            f"${mantissa}"

            r"\times 10^{"

            + str(int(exponent))

            + "}$"
        )

    return f"{value:.3f}"


def print_latex_table(
    data,
    label,
    appendix=False
):

    print("\n" + "=" * 100)
    print("LATEX TABLE:", label)
    print("=" * 100)

    print(r"\begin{table*}[htbp]")
    print(r"\centering")

    if appendix:

        caption = (

            r"Subtype-dependent comparison of Gaia DR3 "
            r"GSP-Phot metallicities for B and emission-line "
            r"B stars in luminosity classes IV, III, and I."
        )

    else:

        caption = (

            r"Subtype-dependent comparison of Gaia DR3 "
            r"GSP-Phot metallicities for main-sequence "
            r"B and Be stars."
        )

    caption += (

        r" All available stars are used within each "
        r"spectral subtype and luminosity class. "
        r"Metallicity differences are defined as "
        r"$\Delta[\mathrm{M/H}]="
        r"\widetilde{[\mathrm{M/H}]}_{\rm B}"
        r"-\widetilde{[\mathrm{M/H}]}_{\rm Be}$. "
        r"Permutation tests are performed only for "
        r"bins containing at least three stars in "
        r"each population. "
        r"The adjusted $p$-values account for all "
        r"eligible subtype-level KS tests using "
        r"the Holm correction. "
        r"Metallicities and their differences are "
        r"given in dex."
    )

    print(
        r"\caption{"
        + caption
        + "}"
    )

    print(
        r"\label{"
        + label
        + "}"
    )

    if appendix:

        print(
            r"\begin{tabular}{llccccccccc}"
        )

    else:

        print(
            r"\begin{tabular}{lccccccccc}"
        )

    print(r"\hline\hline")

    header = (

        r"Subtype & "

        r"$N_{\rm B}$ & "

        r"$N_{\rm Be}$ & "

        r"Median B & "

        r"Median Be & "

        r"$\Delta[\mathrm{M/H}]$ & "

        r"$D_{\rm KS}$ & "

        r"$p_{\rm perm}$ & "

        r"$p_{\rm Holm}$ & "

        r"$\delta_{\rm Cliff}$"
    )

    if appendix:

        header = (
            "LC & " + header
        )

    print(header + r" \\")

    print(r"\hline")

    previous_lc = None

    for _, row in data.iterrows():

        if appendix:

            if (

                previous_lc is not None

                and row["LC"] != previous_lc
            ):

                print(r"\hline")

            previous_lc = row["LC"]

        values = [

            row["TT"],

            str(int(row["N_B"])),

            str(int(row["N_Be"])),

            latex_number(row["Median_B"]),

            latex_number(row["Median_Be"]),

            latex_number(row["Delta"]),

            latex_number(row["KS_D"]),

            latex_p(row["KS_p"]),

            latex_p(row["KS_p_Holm"]),

            latex_number(row["Cliff_delta"])
        ]

        if appendix:

            values = [
                row["LC"]
            ] + values

        print(

            " & ".join(values)

            + r" \\"
        )

    print(r"\hline\hline")
    print(r"\end{tabular}")
    print(r"\end{table*}")


# Class V LaTeX table

print_latex_table(

    publication_v,

    label="tab:metallicity_subtypes_v",

    appendix=False
)

# Evolved-star LaTeX tables

print_latex_table(

    publication_appendix,

    label="tab:metallicity_subtypes_appendix",

    appendix=True
)


# ============================================================
# Workbook outputs
# ============================================================

if SAVE_OUTPUTS:

    notes = pd.DataFrame({

        "Note": [

            "Fremat-related stars are excluded "
            "from the normal B sample.",

            "Gaia designation is used instead "
            "of the numeric source_id.",

            "Known B-Be overlaps are excluded "
            "from the normal B sample.",

            "The original metallicity and "
            "RUWE filters are retained.",

            "The pooled ECDF uses equal numbers "
            "within each subtype and luminosity class.",

            "Independent subtype comparisons use "
            "all available stars without equal-N sampling.",

            "Bins with fewer than three stars "
            "per group are descriptive only.",

            "Bootstrap percentile intervals "
            "describe the uncertainty of median differences.",

            "Bootstrap intervals for very small "
            "samples should be interpreted cautiously.",

            "Holm correction is applied across "
            "all eligible subtype-level KS tests.",

            "Mann-Whitney permutation p-values "
            "are corrected as a separate test family.",

            "The four pooled luminosity-class tests "
            "are corrected separately.",

            "Repeated matching intervals measure "
            "subsampling sensitivity, not population "
            "confidence intervals.",

            "The analysis excluding B2 stars "
            "is an exploratory sensitivity test.",

            "Gaia GSP-Phot metallicity estimates "
            "may contain systematic uncertainties "
            "for hot and rapidly rotating stars.",

            "The original Gaia positional "
            "cross-matches have not been independently "
            "revalidated."
        ]
    })

    output_tables = {

        "Available_Counts":
            available_counts.reset_index(),

        "Independent_All":
            subtype_results,

        "Independent_V":
            main_subtypes,

        "Independent_Appendix":
            appendix_common,

        "Significant_Subtypes":
            significant_subtypes,

        "Publication_V":
            publication_v,

        "Publication_Appendix":
            publication_appendix,

        "Pooled_Results":
            pooled_results,

        "Matching_Counts":
            pooled_counts,

        "Matched_Stars":
            pooled_stars,

        "Without_B2_Results":
            without_b2_table,

        "Without_B2_Counts":
            without_b2_counts,

        "Low_N_Bins":
            low_n,

        "Eligible_B":
            B_unique,

        "Eligible_Be":
            Be_unique,

        "Rejected_B":
            B_rejected,

        "Rejected_Be":
            Be_rejected,

        "Fremat_IDs":
            pd.DataFrame({
                "Star_ID": sorted(FREMAT_IDS)
            }),

        "Notes":
            notes
    }

    if without_b2_stars is not None:

        output_tables[
            "Without_B2_Stars"
        ] = without_b2_stars

    with pd.ExcelWriter(

        OUT / "Metallicity_Complete_Analysis.xlsx",

        engine="openpyxl"

    ) as writer:

        for sheet, data in output_tables.items():

            data.to_excel(

                writer,

                sheet_name=sheet,

                index=False
            )

    print("\nOutputs saved to:", OUT)


# ============================================================
# Analysis complete
# ============================================================

print("\n" + "=" * 100)
print("ALL METALLICITY ANALYSES COMPLETED")
print("=" * 100)