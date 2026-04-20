import argparse
import warnings
import numpy as np
import pandas as pd
import flwr as fl
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

warnings.filterwarnings('ignore')

parser = argparse.ArgumentParser(description="FL IDS Client")
parser.add_argument("--station", required=True, choices=["a", "b", "c"])
args = parser.parse_args()

# Load station data — raw data never leaves this process
df = pd.read_csv(f"data/station_{args.station}.csv")
X_raw = df.drop("label", axis=1).values.astype(np.float64)
y     = df["label"].values

scaler = StandardScaler()
X = scaler.fit_transform(X_raw)
N_FEAT = X.shape[1]


def init_model() -> LogisticRegression:
    """Return LR pre-fitted on dummy data so coef_ exists at correct shape."""
    m = LogisticRegression(max_iter=500, solver='lbfgs', C=1.0, warm_start=True)
    m.fit(np.zeros((2, N_FEAT)), [0, 1])
    return m


class IDSClient(fl.client.NumPyClient):
    def __init__(self):
        self.model = init_model()

    def get_parameters(self, config):
        return [self.model.coef_.flatten(), self.model.intercept_]

    def set_parameters(self, params):
        self.model.coef_      = np.array(params[0]).reshape(1, -1)
        self.model.intercept_ = np.array(params[1]).reshape(1)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.fit(X, y)
        f1 = f1_score(y, self.model.predict(X), average='binary', zero_division=0)
        print(f"[Station {args.station.upper()}] local train F1={f1:.4f}  n={len(X)}")
        return self.get_parameters(config), len(X), {"f1": float(f1)}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        y_pred = self.model.predict(X)
        f1     = f1_score(y, y_pred, average='binary', zero_division=0)
        return float(1 - f1), len(X), {"f1": float(f1)}


print(f"[Station {args.station.upper()}] connecting to server...")
fl.client.start_numpy_client(server_address="localhost:8080", client=IDSClient())
