import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("Loading station data...")
dfs = [pd.read_csv(f"data/station_{s}.csv") for s in ['a', 'b', 'c']]
df = pd.concat(dfs, ignore_index=True)
print(f"  Total samples: {len(df)} | Attack rate: {df['label'].mean():.2%}")

X = df.drop('label', axis=1).values
y = df['label'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

print("\nTraining centralized RandomForest (100 trees)...")
clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

f1   = f1_score(y_test, y_pred, average='binary')
prec = precision_score(y_test, y_pred, average='binary')
rec  = recall_score(y_test, y_pred, average='binary')

print(f"\n{'='*45}")
print(f"  Centralized RandomForest Baseline")
print(f"{'='*45}")
print(f"  F1:        {f1:.4f}")
print(f"  Precision: {prec:.4f}")
print(f"  Recall:    {rec:.4f}")
print(f"\n{classification_report(y_test, y_pred, target_names=['Normal', 'Attack'])}")

np.save("data/baseline_f1.npy", np.array([f1, prec, rec]))
print("Saved metrics to data/baseline_f1.npy")
