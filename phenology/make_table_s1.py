"""Create Table S1 from Stage 17 outputs. Run: python phenology/make_table_s1.py"""
# Resolve shared workspace paths independently of the working directory.
import sys
from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from src.release_paths import WORKSPACE
import pandas as pd

HERE = WORKSPACE / 'analysis' / 'outputs' / 'phenology_robustness' / 'four_quarter_comparison'
source = HERE / '17_convergence_disagreement_all_quarters.csv'
df = pd.read_csv(source)
labels = {
    'Convergent degradation': 'Convergent degradation',
    'Convergent historical recovery': 'Historical recovery',
    'Either convergence (binary union)': 'Combined convergence',
}
df = df[df['diagnosis'].isin(labels)].copy()
df['Diagnosis'] = df['diagnosis'].map(labels)
df['Quarter'] = df['tested_quarter']
df['Matched quarter'] = df['matched_quarter']
df['Annual retention (%)'] = df['retained_pct_of_annual'].round(2)
df['Landscape disagreement (%)'] = df['status_disagreement_pct'].round(2)
df['Phenology matched'] = df['is_phenologically_matched'].map({True: 'Yes', False: 'No'})
order = ['Senegal', 'Burkina Faso', 'Mali', 'Ethiopia']
classes = ['Convergent degradation', 'Historical recovery', 'Combined convergence']
df['Country'] = pd.Categorical(df['country'], order, ordered=True)
df['Diagnosis'] = pd.Categorical(df['Diagnosis'], classes, ordered=True)
df['Quarter'] = pd.Categorical(df['Quarter'], ['Q1', 'Q2', 'Q3', 'Q4'], ordered=True)
cols = ['Country', 'Diagnosis', 'Quarter', 'Phenology matched',
        'Annual retention (%)', 'Landscape disagreement (%)']
table = df.sort_values(['Country', 'Diagnosis', 'Quarter'])[cols]
table.to_csv(HERE / 'Table_S1_phenology_robustness.csv', index=False)

# Compact manuscript-ready table: each cell is retention / disagreement (%).
compact = table.copy()
compact['Value'] = compact.apply(lambda r: (
    f"{r['Annual retention (%)']:.2f} / {r['Landscape disagreement (%)']:.2f}"
    if r['Phenology matched'] == 'No' else
    f"**{r['Annual retention (%)']:.2f} / {r['Landscape disagreement (%)']:.2f}**"), axis=1)
wide = compact.pivot(index=['Country', 'Diagnosis'], columns='Quarter', values='Value').reset_index()
wide.columns.name = None
caption = ('Table S1. Annual convergence-diagnosis retention and landscape disagreement '
           'across quarters within phenology-aligned domains. Cells report '
           'retention / disagreement (%); bold indicates the independently '
           'phenology-matched quarter. Annual is a comparison reference, not ground truth.\n\n')
(HERE / 'Table_S1_phenology_robustness.md').write_text(caption + wide.to_markdown(index=False) + '\n', encoding='utf-8')
print('Saved Table_S1_phenology_robustness.csv and .md')
