import os
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


# =========================================================
# PATHS
# =========================================================
BASE = Path(os.environ.get("BE_DATA_DIR", os.getcwd()))
parser = argparse.ArgumentParser(description="Compare Gaia GSP-Phot metallicity distributions of B and Be stars.")
parser.add_argument("--b-input", type=Path, required=True)
parser.add_argument("--be-input", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, default=Path("outputs/metallicity_figures"))
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
FIG = args.output_dir
os.makedirs(FIG, exist_ok=True)

B_FILE = args.b_input
BE_FILE = args.be_input

rng = np.random.default_rng(42)


# =========================================================
# PUBLICATION-STYLE SETTINGS
# =========================================================
cB = "#1f77b4"
cBe = "#d62728"

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,

    # Figure titles are not used; captions should be given
    # separately in the manuscript.
    "axes.titlesize": 12,

    "axes.grid": False,
    "axes.linewidth": 1.0,

    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,

    "legend.frameon": False,

    "figure.dpi": 150,
    "savefig.dpi": 300,
})


# =========================================================
# DATA LOADING
# =========================================================
def load(filename):
    df = pd.read_excel(os.path.join(BASE, filename))

    numeric_columns = [
        "mh_gspphot",
        "mh_gspphot_lower",
        "mh_gspphot_upper",
        "ruwe",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["mh_gspphot"]).copy()

    df["sig_lo"] = (
        df["mh_gspphot"] - df["mh_gspphot_lower"]
    )

    df["sig_hi"] = (
        df["mh_gspphot_upper"] - df["mh_gspphot"]
    )

    return df


def clean(df):
    mask = (
        (df["ruwe"] < 1.4)
        & (df["mh_gspphot"] > -3.9)
        & (df["mh_gspphot"] < 0.79)
    )

    return df.loc[mask].copy()


B_full = load(B_FILE)
Be_full = load(BE_FILE)

B_clean = clean(B_full)
Be_clean = clean(Be_full)


# =========================================================
# FIGURES 1 AND 2: HISTOGRAM + KDE
# =========================================================
def plot_histogram_kde(df_B, df_Be, filename):
    metallicity_B = df_B["mh_gspphot"].to_numpy()
    metallicity_Be = df_Be["mh_gspphot"].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 5))

    bins = np.arange(-4.2, 1.01, 0.15)

    ax.hist(
        metallicity_B,
        bins=bins,
        density=True,
        alpha=0.35,
        color=cB,
        edgecolor="none",
        label=f"B stars ($N={len(metallicity_B)}$)",
    )

    ax.hist(
        metallicity_Be,
        bins=bins,
        density=True,
        alpha=0.35,
        color=cBe,
        edgecolor="none",
        label=f"Be stars ($N={len(metallicity_Be)}$)",
    )

    x_grid = np.linspace(-4.2, 1.0, 500)

    kde_B = stats.gaussian_kde(metallicity_B)
    kde_Be = stats.gaussian_kde(metallicity_Be)

    ax.plot(
        x_grid,
        kde_B(x_grid),
        color=cB,
        linewidth=2.0,
    )

    ax.plot(
        x_grid,
        kde_Be(x_grid),
        color=cBe,
        linewidth=2.0,
    )

    median_B = np.median(metallicity_B)
    median_Be = np.median(metallicity_Be)

    ax.axvline(
        median_B,
        color=cB,
        linestyle="--",
        linewidth=1.5,
        label=rf"B-star median $={median_B:.2f}$ dex",
    )

    ax.axvline(
        median_Be,
        color=cBe,
        linestyle="--",
        linewidth=1.5,
        label=rf"Be-star median $={median_Be:.2f}$ dex",
    )

    ax.set_xlabel(r"Metallicity, [M/H]$_{\mathrm{GSP\!-\!Phot}}$ [dex]")
    ax.set_ylabel("Probability density")

    ax.set_xlim(-4.2, 1.05)
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(
        os.path.join(FIG, filename),
        bbox_inches="tight",
    )
    plt.close(fig)


plot_histogram_kde(
    B_full,
    Be_full,
    "fig1_histogram_full_sample.png",
)

plot_histogram_kde(
    B_clean,
    Be_clean,
    "fig2_histogram_clean_sample.png",
)


# =========================================================
# FIGURE 3: ECDF AND KS SEPARATION
# =========================================================
metallicity_B = B_clean["mh_gspphot"].to_numpy()
metallicity_Be = Be_clean["mh_gspphot"].to_numpy()

fig, ax = plt.subplots(figsize=(8, 5))

sorted_B = np.sort(metallicity_B)
ecdf_B = np.arange(1, len(sorted_B) + 1) / len(sorted_B)

sorted_Be = np.sort(metallicity_Be)
ecdf_Be = np.arange(1, len(sorted_Be) + 1) / len(sorted_Be)

ax.step(
    sorted_B,
    ecdf_B,
    where="post",
    color=cB,
    linewidth=2.0,
    label=f"B stars ($N={len(metallicity_B)}$)",
)

ax.step(
    sorted_Be,
    ecdf_Be,
    where="post",
    color=cBe,
    linewidth=2.0,
    label=f"Be stars ($N={len(metallicity_Be)}$)",
)

# Two-sample Kolmogorov-Smirnov test
ks_result = stats.ks_2samp(
    metallicity_B,
    metallicity_Be,
    alternative="two-sided",
    method="auto",
)

# Find the location of the maximum ECDF separation
combined_x = np.sort(
    np.concatenate([metallicity_B, metallicity_Be])
)

cdf_B = (
    np.searchsorted(
        sorted_B,
        combined_x,
        side="right",
    )
    / len(sorted_B)
)

cdf_Be = (
    np.searchsorted(
        sorted_Be,
        combined_x,
        side="right",
    )
    / len(sorted_Be)
)

difference = np.abs(cdf_B - cdf_Be)
maximum_index = int(np.argmax(difference))

x_maximum = combined_x[maximum_index]
cdf_lower = min(cdf_B[maximum_index], cdf_Be[maximum_index])
cdf_upper = max(cdf_B[maximum_index], cdf_Be[maximum_index])

ax.vlines(
    x_maximum,
    cdf_lower,
    cdf_upper,
    color="black",
    linewidth=2.5,
    label=(
        rf"KS test: $D={ks_result.statistic:.3f}$, "
        rf"$p={ks_result.pvalue:.2e}$"
    ),
)

ax.set_xlabel(r"Metallicity, [M/H]$_{\mathrm{GSP\!-\!Phot}}$ [dex]")
ax.set_ylabel("Cumulative probability")

ax.legend(loc="upper left")

fig.tight_layout()
fig.savefig(
    os.path.join(FIG, "fig3_ecdf.png"),
    bbox_inches="tight",
)
plt.close(fig)


# =========================================================
# FIGURE 4: VIOLIN + BOX PLOT
# =========================================================
fig, ax = plt.subplots(figsize=(7, 5))

violin = ax.violinplot(
    [metallicity_B, metallicity_Be],
    positions=[1, 2],
    widths=0.8,
    showmeans=False,
    showmedians=False,
    showextrema=False,
)

for body, color in zip(
    violin["bodies"],
    [cB, cBe],
):
    body.set_facecolor(color)
    body.set_edgecolor(color)
    body.set_alpha(0.40)


boxplot = ax.boxplot(
    [metallicity_B, metallicity_Be],
    positions=[1, 2],
    widths=0.15,
    showfliers=False,
    patch_artist=True,
    medianprops={
        "color": "black",
        "linewidth": 2.0,
    },
    whiskerprops={
        "color": "black",
        "linewidth": 1.0,
    },
    capprops={
        "color": "black",
        "linewidth": 1.0,
    },
)

for box, color in zip(
    boxplot["boxes"],
    [cB, cBe],
):
    box.set_facecolor(color)
    box.set_edgecolor("black")
    box.set_alpha(0.70)

ax.set_xticks([1, 2])

ax.set_xticklabels([
    f"B stars\n($N={len(metallicity_B)}$)",
    f"Be stars\n($N={len(metallicity_Be)}$)",
])

ax.set_ylabel(r"Metallicity, [M/H]$_{\mathrm{GSP\!-\!Phot}}$ [dex]")

fig.tight_layout()
fig.savefig(
    os.path.join(FIG, "fig4_violin_boxplot.png"),
    bbox_inches="tight",
)
plt.close(fig)


# =========================================================
# FIGURE 5: MONTE CARLO MEDIAN DIFFERENCE
# =========================================================
def monte_carlo_median_difference(
    df_B,
    df_Be,
    n_iterations=2000,
):
    # Keep only stars with complete and physically valid
    # metallicity uncertainty limits.
    required_columns = [
        "mh_gspphot",
        "sig_lo",
        "sig_hi",
    ]

    sample_B = df_B.dropna(
        subset=required_columns
    ).copy()

    sample_Be = df_Be.dropna(
        subset=required_columns
    ).copy()

    sample_B = sample_B[
        (sample_B["sig_lo"] >= 0)
        & (sample_B["sig_hi"] >= 0)
    ]

    sample_Be = sample_Be[
        (sample_Be["sig_lo"] >= 0)
        & (sample_Be["sig_hi"] >= 0)
    ]

    value_B = sample_B["mh_gspphot"].to_numpy()
    lower_B = sample_B["sig_lo"].to_numpy()
    upper_B = sample_B["sig_hi"].to_numpy()

    value_Be = sample_Be["mh_gspphot"].to_numpy()
    lower_Be = sample_Be["sig_lo"].to_numpy()
    upper_Be = sample_Be["sig_hi"].to_numpy()

    median_differences = np.empty(n_iterations)

    for iteration in range(n_iterations):
        random_B = rng.standard_normal(len(value_B))
        random_Be = rng.standard_normal(len(value_Be))

        simulated_B = value_B + np.where(
            random_B >= 0,
            random_B * upper_B,
            random_B * lower_B,
        )

        simulated_Be = value_Be + np.where(
            random_Be >= 0,
            random_Be * upper_Be,
            random_Be * lower_Be,
        )

        median_differences[iteration] = (
            np.median(simulated_B)
            - np.median(simulated_Be)
        )

    return median_differences


median_differences = monte_carlo_median_difference(
    B_clean,
    Be_clean,
    n_iterations=2000,
)

mean_difference = np.mean(median_differences)

interval_lower, interval_upper = np.percentile(
    median_differences,
    [2.5, 97.5],
)

fig, ax = plt.subplots(figsize=(8, 5))

ax.hist(
    median_differences,
    bins=50,
    density=True,
    color="#666666",
    alpha=0.70,
    edgecolor="none",
)

ax.axvline(
    0,
    color="black",
    linestyle="-",
    linewidth=1.0,
)

ax.axvline(
    mean_difference,
    color=cBe,
    linewidth=2.0,
    label=(
        rf"Mean median difference "
        rf"$={mean_difference:.3f}$ dex"
    ),
)

ax.axvspan(
    interval_lower,
    interval_upper,
    color=cBe,
    alpha=0.12,
    label=(
        rf"95% simulation interval: "
        rf"[{interval_lower:.3f}, {interval_upper:.3f}] dex"
    ),
)

ax.set_xlabel(
    r"Median difference, "
    r"$\Delta[\mathrm{M/H}]_{\rm med}"
    r"=\mathrm{median}(\mathrm{B})"
    r"-\mathrm{median}(\mathrm{Be})$ [dex]"
)

ax.set_ylabel("Probability density")
ax.legend(loc="upper right")

fig.tight_layout()
fig.savefig(
    os.path.join(FIG, "fig5_monte_carlo.png"),
    bbox_inches="tight",
)
plt.close(fig)


print("Publication-ready figures were written to:")
print(FIG)