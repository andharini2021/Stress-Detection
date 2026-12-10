"""Table 4: psycholinguistic markers on keyword-masked text.

usage: python src/marker_analysis.py data/dataset.csv
Writes outputs/table4_markers.csv with, for each of the 31 features, the share of tweets containing the
marker (stress / non-stress), Cohen's d, Mann-Whitney p and Benjamini-Hochberg q (across all features).
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from psy import *
from scipy.stats import mannwhitneyu

df = pd.read_csv(sys.argv[1])[['full_text', 'label']].drop_duplicates('full_text').reset_index(drop=True)
y = (df.label == 'stres').values
M = np.array([psy(mask(t)) for t in df.full_text])   # keyword-masked text
rows = []
for i, f in enumerate(FEATS):
    a, b = M[y, i], M[~y, i]
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    d = (a.mean() - b.mean()) / sd if sd > 0 else 0.0
    p = mannwhitneyu(a, b).pvalue if sd > 0 else np.nan
    rows.append(dict(feature=f, pct_stress=100 * (a > 0).mean(), pct_nonstress=100 * (b > 0).mean(),
                     mean_stress=a.mean(), mean_nonstress=b.mean(), cohens_d=d, p=p))
R = pd.DataFrame(rows)
ok = R.p.notna()
r = R[ok].sort_values('p'); m = len(r)
q = np.minimum.accumulate((r.p * m / np.arange(1, m + 1))[::-1])[::-1]
R.loc[r.index, 'q_BH'] = q.values
R['shown_in_table4'] = (R.q_BH < 0.05) & (R.cohens_d.abs() >= 0.08)
OUT = os.path.join(ROOT, 'outputs'); os.makedirs(OUT, exist_ok=True)
R.sort_values('cohens_d', ascending=False).round(4).to_csv(os.path.join(OUT, 'table4_markers.csv'), index=False)
print(R.sort_values('cohens_d', ascending=False).round(3).to_string(index=False))
