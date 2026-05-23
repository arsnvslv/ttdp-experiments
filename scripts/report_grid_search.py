"""Print summary table of PPR grid search results on val (4 cities)."""
import pandas as pd

df = pd.read_parquet('results/ppr_grid_val.parquet')

# Find PPR columns
ppr_cols = [c for c in df.columns if c.startswith('ppr_t') and '_r@' in c]
configs = set()
for c in ppr_cols:
    # ppr_t0.1_a0.3_l1.0_r@50 → (0.1, 0.3, 1.0)
    parts = c.replace('ppr_t', '').split('_')
    temp = float(parts[0])
    alpha = float(parts[1].replace('a', ''))
    lam = float(parts[2].replace('l', ''))
    configs.add((temp, alpha, lam))

Ks = [10, 20, 50, 100]

rows = []
for (temp, alpha, lam) in sorted(configs):
    tag = f'ppr_t{temp}_a{alpha}_l{lam}'
    row = {'temperature': temp, 'alpha': alpha, 'lambda': lam}
    for K in Ks:
        col = f'{tag}_r@{K}'
        if col in df.columns:
            row[f'r@{K}'] = df[col].mean()
    rows.append(row)

summary = pd.DataFrame(rows).sort_values('r@50', ascending=False)

print('=== PPR GRID SEARCH (val, 4 cities, 1861 queries) ===\n')
print(f'Total configs evaluated: {len(summary)}\n')

print('Top 15 by recall@50:')
print(summary.head(15).to_string(index=False, float_format='%.4f'))

print()
print('Bottom 5:')
print(summary.tail(5).to_string(index=False, float_format='%.4f'))

print()
print('=== BEST CONFIG ===')
best = summary.iloc[0]
print(f"  temperature = {best['temperature']}")
print(f"  alpha       = {best['alpha']}")
print(f"  lambda_dist = {best['lambda']}")
print(f"  recall@10   = {best['r@10']:.4f}")
print(f"  recall@20   = {best['r@20']:.4f}")
print(f"  recall@50   = {best['r@50']:.4f}")
print(f"  recall@100  = {best['r@100']:.4f}")

# Marginal analysis
print()
print('=== MARGINAL ANALYSIS (avg recall@50 over other params) ===')
print()
print('By temperature:')
print(summary.groupby('temperature')['r@50'].mean().round(4).to_string())
print()
print('By alpha:')
print(summary.groupby('alpha')['r@50'].mean().round(4).to_string())
print()
print('By lambda:')
print(summary.groupby('lambda')['r@50'].mean().round(4).to_string())