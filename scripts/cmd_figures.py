"""Plot dereddened Gaia colour–magnitude diagrams by luminosity class.

Inputs must contain extinction-corrected photometry. The fixed ZAMS curve
is a tabulated reference; this script does not calculate a stellar model.
"""
from pathlib import Path
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
import numpy as np
import pandas as pd

X = 'BP_RP_0_bayestar19'
Y = 'M_G_0_bayestar19'
ZAMS_COLOR = np.array([-0.006900, -0.170030, -0.241916, -0.291797,
    -0.335351, -0.365084, -0.389293, -0.411802, -0.428614, -0.444871,
    -0.460291, -0.469924, -0.480100, -0.487695, -0.493117, -0.497849,
    -0.502048])
ZAMS_MAG = np.array([1.781417, 0.721421, 0.010189, -0.493666,
    -0.943323, -1.284795, -1.597452, -1.909598, -2.116919, -2.332297,
    -2.559447, -2.707472, -2.899575, -3.050761, -3.169037, -3.287640,
    -3.392380])
# Axis limits control the displayed range only.
SETTINGS = {
    'V': ((-0.95, 0.8), (-6, 3), '#009e73', 'BandBe_V_ZAMS'),
    'IV': ((-0.534, 0.702), (-5.9, 3.05), '#e69f00', 'BandBe_IV'),
    'III': ((-0.632, 0.9), (-6, 2), '#e51e10', 'BandBe_III'),
}


def load_points(path, lc):
    data = pd.read_csv(path, sep='\t', encoding='utf-8-sig', dtype=str)
    cols = [X, Y, 'parallax', 'relative_parallax_error']
    numeric = data[cols].apply(pd.to_numeric, errors='coerce')
    valid = (np.isfinite(numeric).all(axis=1)
             & (numeric['parallax'] > 0)
             & (numeric['relative_parallax_error'].between(0, 0.05))
             & data['LC_group'].eq(lc))
    if not valid.all():
        raise ValueError(f'{path}: {int((~valid).sum())} rows fail CMD eligibility criteria; verify input file.')
    return numeric[[X, Y]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=Path(os.environ.get('BE_DATA_DIR', '.')))
    parser.add_argument('--input-pattern', required=True, help='Filename pattern relative to the input directory, with {group} and {lc} placeholders.')
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/cmd'))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                         'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.linewidth': 1, 'axes.grid': False})
    for lc, (xlim, ylim, be_color, name) in SETTINGS.items():
        # Figure dimensions and axes layout.
        fig = plt.figure(figsize=(640/72, 452/72))
        ax = fig.add_axes([46.5/640, (452-404.3)/452, 571.8/640, 388.8/452])
        for group, color in [('B', 'black'), ('Be', be_color)]:
            data = load_points(args.input_dir / args.input_pattern.format(group=group, lc=lc), lc)
            label = group if lc == 'V' else f'{group}-{lc}'
            ax.plot(data[X], data[Y], 'o', color=color, markersize=5.8,
                    markeredgewidth=0.7, linestyle='none', label=label)
            visible = data[X].between(*xlim) & data[Y].between(*ylim)
            print(f'{lc} {group}: {len(data)} input rows; {int(visible.sum())} visible centers')
        if lc == 'V':
            ax.plot(ZAMS_COLOR, ZAMS_MAG, color='#e51e10', lw=3, label='ZAMS')
        ax.set(xlim=xlim, ylim=ylim[::-1], xlabel='BP-RP(mag)', ylabel=r'$M_G$(mag)')
        ax.xaxis.set_major_locator(MultipleLocator(0.2))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{0 if abs(v)<1e-8 else v:g}'))
        ax.yaxis.set_major_locator(MultipleLocator(1))
        ax.tick_params(direction='in', top=True, right=True, length=6, width=1)
        ax.legend(loc='upper right', frameon=False, markerfirst=False, handlelength=2.8,
                  borderaxespad=0.4, labelspacing=0.25)
        fig.savefig(args.output_dir / f'{name}.pdf')
        plt.close(fig)


if __name__ == '__main__':
    main()
