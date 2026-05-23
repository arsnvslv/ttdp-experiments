"""Print PPR best vs ITINERA on full test, with per-city stratification."""
import pandas as pd
import json

df = pd.read_parquet('results/retrieval_final_test.parquet')

# Load city names
city_names = {}
with open('data/city_bboxes.jsonl') as f:
    for line in f:
        line = line.strip()
        if line:
            c = json.loads(line)
            city_names[c['city_id']] = c.get('city_name', f'city_{c["city_id"]}')

# Load POI counts per city
pois = pd.read_csv('data/pois.csv')
city_npois = pois.groupby('city_id').size().to_dict()

Ks = [10, 20, 50, 100]

print('=== RETRIEVAL COMPARISON ON FULL TEST (3321 queries) ===\n')
print('PPR config: temperature=0.1, alpha=0.3, lambda_dist=1.0\n')

print(f'{"K":>4}  {"ITINERA":>9}  {"PPR best":>9}  {"Δ":>8}  {"Δ%":>8}')
print('-' * 50)
for K in Ks:
    it = df[f'itinera_r@{K}'].mean()
    pp = df[f'ppr_r@{K}'].mean()
    d = pp - it
    dp = d / it * 100 if it > 0 else float('nan')
    print(f'{K:>4}  {it:>9.4f}  {pp:>9.4f}  {d:>+8.4f}  {dp:>+7.1f}%')

print()
print('=== STRATIFIED BY CITY SIZE (recall@50) ===\n')

def stratum(n):
    if n is None or pd.isna(n): return 'unknown'
    if n >= 2000: return 'dense (>=2000 POI)'
    if n >= 200: return 'medium (200-2000)'
    return 'sparse (<200)'

df['city_n_pois'] = df['city_id'].map(city_npois)
df['stratum'] = df['city_n_pois'].map(stratum)

print(f'{"Stratum":<22} {"n":>6} {"ITINERA":>9} {"PPR":>9} {"Δ":>8} {"Δ%":>8}')
print('-' * 65)
for stratum in ['dense (>=2000 POI)', 'medium (200-2000)', 'sparse (<200)']:
    sub = df[df['stratum'] == stratum]
    if len(sub) == 0: continue
    it = sub['itinera_r@50'].mean()
    pp = sub['ppr_r@50'].mean()
    d = pp - it
    dp = d / it * 100 if it > 0 else float('nan')
    print(f'{stratum:<22} {len(sub):>6} {it:>9.4f} {pp:>9.4f} {d:>+8.4f} {dp:>+7.1f}%')

print()
print('=== TOP 10 CITIES BY QUERY COUNT (recall@50) ===\n')

city_counts = df['city_id'].value_counts()
top_cities = city_counts.head(10).index

print(f'{"City":<22} {"n":>5} {"n_POI":>7} {"ITINERA":>9} {"PPR":>9} {"Δ":>8} {"Δ%":>8}')
print('-' * 75)
for cid in top_cities:
    sub = df[df['city_id'] == cid]
    name = city_names.get(cid, f'city_{cid}')[:20]
    n_pois = city_npois.get(cid, 0)
    it = sub['itinera_r@50'].mean()
    pp = sub['ppr_r@50'].mean()
    d = pp - it
    dp = d / it * 100 if it > 0 else float('nan')
    print(f'{name:<22} {len(sub):>5} {n_pois:>7} {it:>9.4f} {pp:>9.4f} {d:>+8.4f} {dp:>+7.1f}%')