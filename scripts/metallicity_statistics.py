import os
import argparse
from pathlib import Path
import numpy as np, pandas as pd, json
from scipy import stats

rng = np.random.default_rng(42)
BASE = Path(os.environ.get("BE_DATA_DIR", os.getcwd()))
parser = argparse.ArgumentParser(description="Compare Gaia GSP-Phot metallicity distributions of B and Be stars.")
parser.add_argument("--b-input", type=Path, required=True)
parser.add_argument("--be-input", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, default=Path("outputs/metallicity_statistics"))
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)

def load(name):
    df = pd.read_excel(BASE / name)
    for c in ['mh_gspphot','mh_gspphot_lower','mh_gspphot_upper','ruwe','parallax','parallax_error','teff_gspphot','logg_gspphot']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df

B  = load(args.b_input)
Be = load(args.be_input)

def prep(df):
    d = df.dropna(subset=['mh_gspphot']).copy()
    d['sig_lo'] = d['mh_gspphot'] - d['mh_gspphot_lower']
    d['sig_hi'] = d['mh_gspphot_upper'] - d['mh_gspphot']
    d['sig'] = 0.5*(d['sig_lo']+d['sig_hi'])
    return d

Bv, Bev = prep(B), prep(Be)

# Quality cuts (astro-standard):
#  - RUWE < 1.4 (astrometric quality selection; not a guarantee of metallicity accuracy)
#  - away from GSP-Phot grid edges: -4.0 < [M/H] < 0.8 boundary pileup
#  - exclude near-degenerate fits pinned at edge: mh > -3.9 and mh < 0.79
def clean(d):
    m = (d['ruwe'] < 1.4) & (d['mh_gspphot'] > -3.9) & (d['mh_gspphot'] < 0.79)
    return d[m]

Bc, Bec = clean(Bv), clean(Bev)

def edge_frac(d):
    return float(((d['mh_gspphot'] <= -3.9) | (d['mh_gspphot'] >= 0.79)).mean())

def describe(x):
    x = np.asarray(x, float)
    q16, q25, q50, q75, q84 = np.percentile(x, [16,25,50,75,84])
    mad_sigma = 1.4826*np.median(np.abs(x-q50))
    return dict(n=len(x), mean=float(np.mean(x)), std=float(np.std(x, ddof=1)),
                median=float(q50), q16=float(q16), q84=float(q84), q25=float(q25), q75=float(q75),
                mad_sigma=float(mad_sigma), skew=float(stats.skew(x)), kurt=float(stats.kurtosis(x)))

def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    # efficient via ranks
    n1, n2 = len(a), len(b)
    U = stats.mannwhitneyu(a, b, alternative='two-sided').statistic
    return float(2*U/(n1*n2) - 1)

def tests(a, b):
    a, b = np.asarray(a,float), np.asarray(b,float)
    out = {}
    ks = stats.ks_2samp(a, b)
    out['KS'] = dict(D=float(ks.statistic), p=float(ks.pvalue))
    ad = stats.anderson_ksamp([a, b], method=stats.PermutationMethod(n_resamples=9999, random_state=42))
    out['AD'] = dict(A2=float(ad.statistic), p=float(ad.pvalue))
    mw = stats.mannwhitneyu(a, b, alternative='two-sided')
    out['MW'] = dict(U=float(mw.statistic), p=float(mw.pvalue))
    tt = stats.ttest_ind(a, b, equal_var=False)
    out['Welch'] = dict(t=float(tt.statistic), p=float(tt.pvalue))
    lv = stats.levene(a, b, center='median')  # Brown-Forsythe
    out['BF_var'] = dict(W=float(lv.statistic), p=float(lv.pvalue))
    # permutation test on difference of medians
    def stat_med(x, y): return np.median(x)-np.median(y)
    pm = stats.permutation_test((a,b), stat_med, n_resamples=20000, alternative='two-sided', random_state=42)
    out['perm_median'] = dict(diff=float(pm.statistic), p=float(pm.pvalue))
    # effect sizes
    sp = np.sqrt(((len(a)-1)*np.var(a,ddof=1)+(len(b)-1)*np.var(b,ddof=1))/(len(a)+len(b)-2))
    out['cohen_d'] = float((np.mean(a)-np.mean(b))/sp)
    out['cliffs_delta'] = cliffs_delta(a,b)
    # Hodges-Lehmann shift estimate (median of pairwise differences), subsample if huge
    aa = a if len(a)<=1500 else rng.choice(a,1500,replace=False)
    out['hodges_lehmann'] = float(np.median(np.subtract.outer(aa, b)))
    return out

def bootstrap_diffs(a, b, n=10000):
    a, b = np.asarray(a,float), np.asarray(b,float)
    dm, dmed = np.empty(n), np.empty(n)
    for i in range(n):
        ra = rng.choice(a, len(a)); rb = rng.choice(b, len(b))
        dm[i] = ra.mean()-rb.mean(); dmed[i] = np.median(ra)-np.median(rb)
    return dict(dmean=dict(val=float(a.mean()-b.mean()), lo=float(np.percentile(dm,2.5)), hi=float(np.percentile(dm,97.5))),
                dmedian=dict(val=float(np.median(a)-np.median(b)), lo=float(np.percentile(dmed,2.5)), hi=float(np.percentile(dmed,97.5))))

def monte_carlo(dB, dBe, n=2000):
    """Perturb each star by its asymmetric GSP-Phot uncertainty (lower/upper = 16/84 pct),
    redo KS + median diff each realization."""
    mB, loB, hiB = dB['mh_gspphot'].values, dB['sig_lo'].values, dB['sig_hi'].values
    mE, loE, hiE = dBe['mh_gspphot'].values, dBe['sig_lo'].values, dBe['sig_hi'].values
    ks_p, dmed = np.empty(n), np.empty(n)
    for i in range(n):
        zB = rng.standard_normal(len(mB)); zE = rng.standard_normal(len(mE))
        xB = mB + np.where(zB>=0, zB*hiB, zB*loB)
        xE = mE + np.where(zE>=0, zE*hiE, zE*loE)
        ks_p[i] = stats.ks_2samp(xB, xE).pvalue
        dmed[i] = np.median(xB)-np.median(xE)
    return dict(ks_p_median=float(np.median(ks_p)), ks_p_frac_sig=float((ks_p<0.05).mean()),
                dmed_mean=float(dmed.mean()), dmed_lo=float(np.percentile(dmed,2.5)), dmed_hi=float(np.percentile(dmed,97.5)))

results = {}
for label, (dB, dBe) in {'full': (Bv, Bev), 'clean': (Bc, Bec)}.items():
    a, b = dB['mh_gspphot'].values, dBe['mh_gspphot'].values
    results[label] = dict(
        B=describe(a), Be=describe(b),
        tests=tests(a,b), bootstrap=bootstrap_diffs(a,b),
        mc=monte_carlo(dB, dBe))

results['edge'] = dict(B=edge_frac(Bv), Be=edge_frac(Bev),
                       B_n_full=len(Bv), Be_n_full=len(Bev), B_n_clean=len(Bc), Be_n_clean=len(Bec),
                       B_total=len(B), Be_total=len(Be))
# median measurement uncertainty
results['med_sigma'] = dict(B=float(Bv['sig'].median()), Be=float(Bev['sig'].median()))
# Teff/logg medians for caveat section
results['teff_logg'] = dict(B_teff=float(Bv['teff_gspphot'].median()), Be_teff=float(Bev['teff_gspphot'].median()),
                            B_logg=float(Bv['logg_gspphot'].median()), Be_logg=float(Bev['logg_gspphot'].median()))

with open(args.output_dir / 'results_mh.json','w') as f: json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))
