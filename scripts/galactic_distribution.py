import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import argparse
from pathlib import Path
import re

# ============================================================
# Helper functions
# ============================================================

def get_col(df, names):
    for name in names:
        if name in df.columns:
            return name
    return None


def is_filled_flag(x):
    if pd.isna(x):
        return False

    s = str(x).strip().lower()

    empty_values = [
        "",
        "nan",
        "none",
        "null",
        "na",
        "n/a",
        "-",
        "--",
        "0",
        "false",
        "no",
        "hayır"
    ]

    return s not in empty_values


def detect_binary_flag(df):
    df = df.copy()

    binary_cols = [
        "Master_Bin",
        "master_bin",
        "Bin",
        "bin",
        "BinFlag",
        "binflag",
        "SBFlag",
        "sbflag",
        "SB_flag",
        "Binary",
        "binary"
    ]

    existing_cols = [col for col in binary_cols if col in df.columns]

    if len(existing_cols) == 0:
        df["is_binary_flagged"] = False
        return df, existing_cols

    df["is_binary_flagged"] = df[existing_cols].apply(
        lambda row: any(is_filled_flag(v) for v in row),
        axis=1
    )

    return df, existing_cols


def normalize_key_value(x):
    if pd.isna(x):
        return ""

    s = str(x).strip()

    try:
        f = float(s)
        if np.isfinite(f) and f.is_integer():
            return str(int(f))
    except Exception:
        pass

    s = s.upper()
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s)

    return s


def make_match_key(df, key_col):
    if key_col not in df.columns:
        return pd.Series([""] * len(df), index=df.index)

    return df[key_col].apply(normalize_key_value)


def add_binary_flag_from_reference(df, reference_file, group_name=""):
    df = df.copy()

    if reference_file is None:
        df["is_binary_from_reference"] = False
        return df

    if not os.path.exists(reference_file):
        print(f"{group_name} binary reference file not found: {reference_file}")
        df["is_binary_from_reference"] = False
        return df

    ref = pd.read_excel(reference_file)

    possible_keys = [
        "input_name",
        "Name",
        "name",
        "designation",
        "source_id"
    ]

    key_col = None

    for key in possible_keys:
        if key in df.columns and key in ref.columns:
            key_col = key
            break

    if key_col is None:
        print(f"{group_name}: no common matching column; binary flags could not be added.")
        df["is_binary_from_reference"] = False
        return df

    ref_binary_cols = [
        "Master_Bin",
        "master_bin",
        "Bin",
        "bin",
        "BinFlag",
        "binflag",
        "SBFlag",
        "sbflag",
        "SB_flag",
        "Binary",
        "binary"
    ]

    existing_ref_binary_cols = [col for col in ref_binary_cols if col in ref.columns]

    if len(existing_ref_binary_cols) == 0:
        print(f"{group_name}: no binary flag column in the reference file.")
        df["is_binary_from_reference"] = False
        return df

    ref["_match_key"] = make_match_key(ref, key_col)
    df["_match_key"] = make_match_key(df, key_col)

    ref["_binary_ref_flag"] = ref[existing_ref_binary_cols].apply(
        lambda row: any(is_filled_flag(v) for v in row),
        axis=1
    )

    binary_lookup = ref.groupby("_match_key")["_binary_ref_flag"].max()

    df["is_binary_from_reference"] = (
        df["_match_key"]
        .map(binary_lookup)
        .fillna(False)
        .astype(bool)
    )

    matched_count = int(df["_match_key"].isin(binary_lookup.index).sum())
    binary_count = int(df["is_binary_from_reference"].sum())

    print(f"{group_name} binary reference matched using '{key_col}'.")
    print(f"{group_name} rows matched to the reference:", matched_count)
    print(f"{group_name} rows flagged as binary by the reference:", binary_count)

    df.drop(columns=["_match_key"], inplace=True, errors="ignore")

    return df


def normalize_sptype(s):
    if pd.isna(s):
        return ""

    s = str(s).upper().strip()

    s = s.replace("–", "-")
    s = s.replace("—", "-")
    s = s.replace("−", "-")

    s = re.sub(r"\s+", "", s)

    return s


def is_main_sequence_sptype(s, accept_iv_v_as_v=True):
    st = normalize_sptype(s)

    if st == "":
        return False

    transition_iv_v = bool(
        re.search(r"IV[-/]V", st) or
        re.search(r"V[-/]IV", st)
    )

    if transition_iv_v:
        return accept_iv_v_as_v

    direct_v = bool(re.search(r"(?<!I)V", st))

    return direct_v


def prepare_spatial_df(
    file_path,
    group_name="",
    binary_reference_file=None,
    use_main_sequence_only=True,
    accept_iv_v_as_v=True,
    remove_binary_flagged=True,
    use_parallax_5_percent_cut=True,
    distance_mode="auto",
    max_distance_kpc=None
):
    df = pd.read_excel(file_path).copy()

    # --------------------------------------------------------
    # Required numeric columns
    # --------------------------------------------------------
    numeric_cols = [
        "l",
        "b",
        "parallax",
        "parallax_error",
        "distance_gspphot",
        "r_med_geo",
        "r_med_photogeo"
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # --------------------------------------------------------
    # Binary flags
    # --------------------------------------------------------
    df, binary_cols_used = detect_binary_flag(df)

    if len(binary_cols_used) > 0:
        print(f"{group_name} binary flag columns:", binary_cols_used)
    else:
        print(f"{group_name}: no binary flag column; using a reference if provided.")

    df = add_binary_flag_from_reference(
        df,
        reference_file=binary_reference_file,
        group_name=group_name
    )

    df["is_binary_flagged"] = (
        df["is_binary_flagged"].astype(bool) |
        df["is_binary_from_reference"].astype(bool)
    )

    # --------------------------------------------------------
    # Spectral type and main-sequence filter
    # --------------------------------------------------------
    sptype_col = get_col(df, [
        "SpType",
        "sptype",
        "sp_type",
        "SpectralType",
        "spectral_type"
    ])

    if use_main_sequence_only:
        if sptype_col is None:
            raise KeyError(f"{group_name}: SpType column not found; cannot apply main-sequence filter.")

        df["SpType_used"] = df[sptype_col].astype(str)
        df["SpType_normalized"] = df["SpType_used"].apply(normalize_sptype)

        df["is_main_sequence"] = df["SpType_used"].apply(
            lambda x: is_main_sequence_sptype(
                x,
                accept_iv_v_as_v=accept_iv_v_as_v
            )
        )

        before_ms = len(df)
        df = df[df["is_main_sequence"]].copy()
        after_ms = len(df)

        print(f"{group_name} after main-sequence selection: {after_ms} / {before_ms}")

    else:
        df["is_main_sequence"] = True

    # --------------------------------------------------------
    # Remove flagged binaries
    # --------------------------------------------------------
    binary_count = int(df["is_binary_flagged"].sum())
    print(f"{group_name} binary-flagged rows in the selected sample:", binary_count)

    if remove_binary_flagged:
        before_bin = len(df)
        df = df[~df["is_binary_flagged"]].copy()
        after_bin = len(df)

        print(f"{group_name} after binary exclusion: {after_bin} / {before_bin}")

    # --------------------------------------------------------
    # Parallax quality cut
    # --------------------------------------------------------
    if use_parallax_5_percent_cut:
        if "parallax" not in df.columns or "parallax_error" not in df.columns:
            raise KeyError(f"{group_name}: missing parallax or parallax_error.")

        before_plx = len(df)

        df = df[
            (df["parallax"] > 0) &
            (df["parallax_error"] / df["parallax"] <= 0.05)
        ].copy()

        after_plx = len(df)

        print(f"{group_name} after the 5% parallax uncertainty cut: {after_plx} / {before_plx}")

    else:
        if "parallax" in df.columns:
            df = df[df["parallax"] > 0].copy()

    # --------------------------------------------------------
    # Distance selection
    # --------------------------------------------------------
    distance_pc = pd.Series(np.nan, index=df.index, dtype=float)

    if distance_mode == "distance_gspphot":
        if "distance_gspphot" not in df.columns:
            raise KeyError(f"{group_name}: missing distance_gspphot.")

        distance_pc = df["distance_gspphot"].copy()

    elif distance_mode == "parallax":
        distance_pc = 1000.0 / df["parallax"]

    elif distance_mode == "auto":
        if "distance_gspphot" in df.columns:
            distance_pc = df["distance_gspphot"].copy()

        mask = distance_pc.isna() & df["parallax"].notna() & (df["parallax"] > 0)
        distance_pc.loc[mask] = 1000.0 / df.loc[mask, "parallax"]

    else:
        raise ValueError("distance_mode must be 'auto', 'distance_gspphot' or 'parallax'.")

    df["distance_pc"] = pd.to_numeric(distance_pc, errors="coerce")
    df["distance_kpc"] = df["distance_pc"] / 1000.0

    # --------------------------------------------------------
    # Galactic longitude and latitude validation
    # --------------------------------------------------------
    if "l" not in df.columns or "b" not in df.columns:
        raise KeyError(f"{group_name}: missing l or b columns.")

    mask_good = (
        df["l"].notna() &
        df["b"].notna() &
        df["distance_kpc"].notna() &
        (df["distance_kpc"] > 0)
    )

    before_good = len(df)
    df = df[mask_good].copy()
    after_good = len(df)

    print(f"{group_name} after longitude, latitude and distance validation: {after_good} / {before_good}")

    if max_distance_kpc is not None:
        before_dist = len(df)
        df = df[df["distance_kpc"] <= max_distance_kpc].copy()
        after_dist = len(df)

        print(f"{group_name} after maximum distance cut: {after_dist} / {before_dist}")

    # --------------------------------------------------------
    # Convert Galactic coordinates to heliocentric Cartesian coordinates.
    # X: toward the Galactic centre
    # Y: toward Galactic longitude 90 degrees
    # Z: toward the north Galactic pole
    # --------------------------------------------------------
    l_rad = np.radians(df["l"].values)
    b_rad = np.radians(df["b"].values)
    d = df["distance_kpc"].values

    df["X"] = d * np.cos(b_rad) * np.cos(l_rad)
    df["Y"] = d * np.cos(b_rad) * np.sin(l_rad)
    df["Z"] = d * np.sin(b_rad)

    return df


def plot_three_panel_galactic_distribution(
    df_B,
    df_Be,
    r0_kpc=8.2,
    b_color="tab:blue",
    be_color="tab:red",
    b_alpha=0.35,
    be_alpha=0.75,
    b_size=8,
    be_size=12,
    show_sun=True,
    show_galactic_center=True,
    invert_y_axis_xy=True,
    xlim_y=(-20, 20),
    ylim_x=(-10, 25),
    ylim_z=(-2.5, 2.5),
    xlim_x=(-10, 30),
    show_grid=False,
    save_figure=False,
    output_figure_name="B_Be_galactic_distribution_3panel.png"
):
    fig = plt.figure(figsize=(8, 9))

    gs = gridspec.GridSpec(
        3,
        1,
        height_ratios=[4.0, 0.9, 0.9],
        hspace=0.22
    )

    ax_xy = fig.add_subplot(gs[0])
    ax_yz = fig.add_subplot(gs[1])
    ax_xz = fig.add_subplot(gs[2])

    # ========================================================
    # Upper panel: Y–X plane
    # Horizontal axis Y; vertical axis X
    # ========================================================
    ax_xy.scatter(
        df_B["Y"],
        df_B["X"],
        s=b_size,
        c=b_color,
        alpha=b_alpha,
        marker=".",
        label="B"
    )

    ax_xy.scatter(
        df_Be["Y"],
        df_Be["X"],
        s=be_size,
        c=be_color,
        alpha=be_alpha,
        marker=".",
        label="Be"
    )

    if show_sun:
        ax_xy.scatter(
            0,
            0,
            s=80,
            facecolors="none",
            edgecolors="orange",
            marker="o",
            linewidths=1.6,
            label="The Sun"
        )

    if show_galactic_center:
        ax_xy.scatter(
            0,
            r0_kpc,
            s=55,
            c="black",
            marker="s",
            label="The Galactic center"
        )

    ax_xy.set_xlabel("Y (kpc)")
    ax_xy.set_ylabel("X (kpc)")

    ax_xy.set_xlim(xlim_y[0], xlim_y[1])
    ax_xy.set_ylim(ylim_x[0], ylim_x[1])

    if invert_y_axis_xy:
        ax_xy.invert_xaxis()

    ax_xy.set_aspect("equal", adjustable="box")
    ax_xy.tick_params(
        axis="x",
        top=True,
        labeltop=True,
        bottom=True,
        labelbottom=True
    )

    ax_xy.legend(
        loc="lower left",
        fontsize=8,
        frameon=False
    )

    # ========================================================
    # Middle panel: Y–Z plane
    # Horizontal axis Y; vertical axis Z
    # ========================================================
    ax_yz.scatter(
        df_B["Y"],
        df_B["Z"],
        s=b_size,
        c=b_color,
        alpha=b_alpha,
        marker="."
    )

    ax_yz.scatter(
        df_Be["Y"],
        df_Be["Z"],
        s=be_size,
        c=be_color,
        alpha=be_alpha,
        marker="."
    )

    if show_sun:
        ax_yz.scatter(
            0,
            0,
            s=55,
            facecolors="none",
            edgecolors="orange",
            marker="o",
            linewidths=1.3
        )

    if show_galactic_center:
        ax_yz.scatter(
            0,
            0,
            s=38,
            c="black",
            marker="s"
        )

    ax_yz.set_xlabel("Y (kpc)")
    ax_yz.set_ylabel("Z (kpc)")

    ax_yz.set_xlim(xlim_y[0], xlim_y[1])
    ax_yz.set_ylim(ylim_z[0], ylim_z[1])

    if invert_y_axis_xy:
        ax_yz.invert_xaxis()

    ax_yz.tick_params(
        axis="x",
        top=True,
        labeltop=True,
        bottom=True,
        labelbottom=True
    )

    # ========================================================
    # Lower panel: X–Z plane
    # Horizontal axis X; vertical axis Z
    # ========================================================
    ax_xz.scatter(
        df_B["X"],
        df_B["Z"],
        s=b_size,
        c=b_color,
        alpha=b_alpha,
        marker="."
    )

    ax_xz.scatter(
        df_Be["X"],
        df_Be["Z"],
        s=be_size,
        c=be_color,
        alpha=be_alpha,
        marker="."
    )

    if show_sun:
        ax_xz.scatter(
            0,
            0,
            s=55,
            facecolors="none",
            edgecolors="orange",
            marker="o",
            linewidths=1.3
        )

    if show_galactic_center:
        ax_xz.scatter(
            r0_kpc,
            0,
            s=38,
            c="black",
            marker="s"
        )

    ax_xz.set_xlabel("X (kpc)")
    ax_xz.set_ylabel("Z (kpc)")

    ax_xz.set_xlim(xlim_x[0], xlim_x[1])
    ax_xz.set_ylim(ylim_z[0], ylim_z[1])

    ax_xz.tick_params(
        axis="x",
        top=True,
        labeltop=True,
        bottom=True,
        labelbottom=True
    )

    # ========================================================
    # Plot styling
    # ========================================================
    for ax in [ax_xy, ax_yz, ax_xz]:
        if show_grid:
            ax.grid(alpha=0.25)
        else:
            ax.grid(False)

    plt.tight_layout()

    if save_figure:
        plt.savefig(output_figure_name, dpi=300, bbox_inches="tight")
        print("Figure saved:", output_figure_name)

    plt.show()


def run_spatial_distribution(
    b_file,
    be_file,
    b_binary_ref,
    be_binary_ref,
    use_main_sequence_only,
    accept_iv_v_as_v,
    remove_binary_flagged,
    use_parallax_5_percent_cut,
    distance_mode,
    max_distance_kpc,
    r0_kpc,
    b_color,
    be_color,
    b_alpha,
    be_alpha,
    b_size,
    be_size,
    show_sun,
    show_galactic_center,
    invert_y_axis_xy,
    xlim_y,
    ylim_x,
    ylim_z,
    xlim_x,
    show_grid,
    save_figure,
    output_figure_name
):
    B = prepare_spatial_df(
        b_file,
        group_name="B",
        binary_reference_file=b_binary_ref,
        use_main_sequence_only=use_main_sequence_only,
        accept_iv_v_as_v=accept_iv_v_as_v,
        remove_binary_flagged=remove_binary_flagged,
        use_parallax_5_percent_cut=use_parallax_5_percent_cut,
        distance_mode=distance_mode,
        max_distance_kpc=max_distance_kpc
    )

    Be = prepare_spatial_df(
        be_file,
        group_name="Be",
        binary_reference_file=be_binary_ref,
        use_main_sequence_only=use_main_sequence_only,
        accept_iv_v_as_v=accept_iv_v_as_v,
        remove_binary_flagged=remove_binary_flagged,
        use_parallax_5_percent_cut=use_parallax_5_percent_cut,
        distance_mode=distance_mode,
        max_distance_kpc=max_distance_kpc
    )

    print("\n==============================")
    print("FINAL SPATIAL SAMPLE COUNTS")
    print("==============================")
    print("B stars:", len(B))
    print("Be stars:", len(Be))

    plot_three_panel_galactic_distribution(
        df_B=B,
        df_Be=Be,
        r0_kpc=r0_kpc,
        b_color=b_color,
        be_color=be_color,
        b_alpha=b_alpha,
        be_alpha=be_alpha,
        b_size=b_size,
        be_size=be_size,
        show_sun=show_sun,
        show_galactic_center=show_galactic_center,
        invert_y_axis_xy=invert_y_axis_xy,
        xlim_y=xlim_y,
        ylim_x=ylim_x,
        ylim_z=ylim_z,
        xlim_x=xlim_x,
        show_grid=show_grid,
        save_figure=save_figure,
        output_figure_name=output_figure_name
    )


# ============================================================
# Configuration
# ============================================================

# ------------------------------------------------------------
# Input files
# ------------------------------------------------------------

parser = argparse.ArgumentParser(description="Plot heliocentric Galactic spatial distributions of B and Be stars.")
parser.add_argument("--b-input", type=Path, required=True)
parser.add_argument("--be-input", type=Path, required=True)
parser.add_argument("--b-binary-reference", type=Path)
parser.add_argument("--be-binary-reference", type=Path)
parser.add_argument("--output", type=Path, default=Path("outputs/galactic_distribution.png"))
args = parser.parse_args()
B_FILE = args.b_input
BE_FILE = args.be_input

# Optional reference tables supply additional binary flags.
B_BINARY_REF = args.b_binary_reference
BE_BINARY_REF = args.be_binary_reference



# ------------------------------------------------------------
# Selection filters
# ------------------------------------------------------------

# Restrict to main-sequence classifications when enabled.
USE_MAIN_SEQUENCE_ONLY = False

# Accept IV–V and V–IV transition classes as V.
ACCEPT_IV_V_AS_V = True

# Exclude flagged binaries when enabled.
REMOVE_BINARY_FLAGGED = True

# Apply a maximum relative parallax uncertainty of 0.05.
USE_PARALLAX_5_PERCENT_CUT = True


# ------------------------------------------------------------
# Distance selection
# ------------------------------------------------------------

# auto: prefer distance_gspphot, otherwise use 1000/parallax
# distance_gspphot: use only the Gaia photometric distance
# parallax: use only 1000/parallax
DISTANCE_MODE = "auto"

# Optional maximum distance in kpc; None disables the cut.
MAX_DISTANCE_KPC = None


# ------------------------------------------------------------
# Coordinate system
# ------------------------------------------------------------

# Sun–Galactic centre distance (kpc)
R0_KPC = 8.2


# ------------------------------------------------------------
# Marker colours and sizes
# ------------------------------------------------------------

B_COLOR = "tab:blue"
BE_COLOR = "tab:red"

B_ALPHA = 1
BE_ALPHA = 1

B_SIZE = 8
BE_SIZE = 14

SHOW_SUN = True
SHOW_GALACTIC_CENTER = True

# Reverse the Y axis in the upper and middle panels.
INVERT_Y_AXIS_XY = True

SHOW_GRID = False


# ------------------------------------------------------------
# Axis limits
# ------------------------------------------------------------

# Upper and middle horizontal axis: Y
XLIM_Y = (-5, 5)

# Upper vertical axis: X
YLIM_X = (-5, 10)

# Middle and lower vertical axis: Z
YLIM_Z = (-2.5, 2.5)

# Lower horizontal axis: X
XLIM_X = (-10, 10)


# ------------------------------------------------------------
# Output settings
# ------------------------------------------------------------

SAVE_FIGURE = True
OUTPUT_FIGURE_NAME = args.output
OUTPUT_FIGURE_NAME.parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# Run analysis
# ============================================================

run_spatial_distribution(
    b_file=B_FILE,
    be_file=BE_FILE,
    b_binary_ref=B_BINARY_REF,
    be_binary_ref=BE_BINARY_REF,
    use_main_sequence_only=USE_MAIN_SEQUENCE_ONLY,
    accept_iv_v_as_v=ACCEPT_IV_V_AS_V,
    remove_binary_flagged=REMOVE_BINARY_FLAGGED,
    use_parallax_5_percent_cut=USE_PARALLAX_5_PERCENT_CUT,
    distance_mode=DISTANCE_MODE,
    max_distance_kpc=MAX_DISTANCE_KPC,
    r0_kpc=R0_KPC,
    b_color=B_COLOR,
    be_color=BE_COLOR,
    b_alpha=B_ALPHA,
    be_alpha=BE_ALPHA,
    b_size=B_SIZE,
    be_size=BE_SIZE,
    show_sun=SHOW_SUN,
    show_galactic_center=SHOW_GALACTIC_CENTER,
    invert_y_axis_xy=INVERT_Y_AXIS_XY,
    xlim_y=XLIM_Y,
    ylim_x=YLIM_X,
    ylim_z=YLIM_Z,
    xlim_x=XLIM_X,
    show_grid=SHOW_GRID,
    save_figure=SAVE_FIGURE,
    output_figure_name=OUTPUT_FIGURE_NAME
)