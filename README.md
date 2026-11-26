# B and Be Star Analysis

Python tools for analysing projected rotational velocities, Gaia photometry, metallicity distributions, and Galactic spatial distributions of B and Be stars.

## Contents

| Script | Purpose |
| --- | --- |
| `data_acquisition/gaia_by_name.py` | Gaia DR3 retrieval using SIMBAD identifiers |
| `data_acquisition/gaia_by_coordinates.py` | Gaia DR3 retrieval using ICRS coordinates |
| `scripts/rotation_by_subtype.py` | Projected rotational velocity comparisons by spectral subtype and luminosity class |
| `scripts/metallicity_statistics.py` | Distribution tests, effect sizes, bootstrap and Monte Carlo analysis |
| `scripts/metallicity_figures.py` | Metallicity histograms, density estimates, ECDFs and uncertainty visualisation |
| `scripts/metallicity_matched.py` | Catalogue matching and subtype-controlled metallicity comparisons |
| `scripts/cmd_figures.py` | Extinction-corrected colour–magnitude diagrams |
| `scripts/galactic_distribution.py` | Heliocentric Galactic Cartesian distributions |

## Installation

```bash
python -m pip install -r requirements.txt
```

## Usage

Run scripts individually from the repository root. Use `--help` to display the available arguments, for example:

```bash
python data_acquisition/gaia_by_name.py --help
python scripts/rotation_by_subtype.py --help
python scripts/metallicity_matched.py --help
```

Input and output paths are supplied as command-line arguments. The analysis scripts require compatible input tables. The two metallicity workflows address different statistical comparisons and should be interpreted independently. CMD plotting requires already extinction-corrected photometry and uses a fixed tabulated ZAMS reference.

This is a code-only repository; datasets are not distributed here. The repository is not an end-to-end reproduction of the study.

## Authors

Mert Boran, Ahmet Usta, and Cenk Kayhan.
