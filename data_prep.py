import os, warnings
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_kddcup99
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings('ignore')
os.makedirs("data", exist_ok=True)

print("Fetching KDDCup99 dataset (10% subset)...")
data = fetch_kddcup99(as_frame=True, percent10=True, download_if_missing=True)
df = data.frame.copy()

# Decode bytes columns (KDDCup99 returns byte strings)
for col in df.columns:
    if df[col].dtype == object:
        df[col] = df[col].apply(lambda x: x.decode('utf-8', errors='ignore') if isinstance(x, bytes) else str(x))

df['attack_type'] = df['labels'].str.strip('.')
df.drop('labels', axis=1, inplace=True)
df['label'] = (df['attack_type'] != 'normal').astype(int)

# Encode remaining categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    if col != 'attack_type':
        df[col] = le.fit_transform(df[col].astype(str))

feature_cols = [c for c in df.columns if c not in ['attack_type', 'label']]
rng = dict(random_state=42)

# Non-IID splits: each station sees different attack distributions
neptune  = df[df['attack_type'] == 'neptune']
portsweep = df[df['attack_type'] == 'portsweep']
ipsweep  = df[df['attack_type'] == 'ipsweep']
satan    = df[df['attack_type'] == 'satan']
smurf    = df[df['attack_type'] == 'smurf']
normal   = df[df['attack_type'] == 'normal'].sample(frac=1, **rng)
n = len(normal) // 3

def safe_sample(frame, n):
    return frame.sample(min(n, len(frame)), **rng)

station_a = pd.concat([normal.iloc[:n],          safe_sample(neptune, 800)])
station_b = pd.concat([normal.iloc[n:2*n],        safe_sample(portsweep, 400), safe_sample(ipsweep, 400)])
station_c = pd.concat([normal.iloc[2*n:],         safe_sample(satan, 400),     safe_sample(smurf, 400)])

save_cols = feature_cols + ['label']
for name, sdf in [('a', station_a), ('b', station_b), ('c', station_c)]:
    sdf[save_cols].to_csv(f"data/station_{name}.csv", index=False)
    atk = sdf['attack_type'].value_counts()
    atk_str = {k: v for k, v in atk.items() if k != 'normal'}
    print(f"  Station {name}: {len(sdf):5d} samples | attacks: {atk_str}")

print("Data saved to data/")
