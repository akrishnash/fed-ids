import numpy as np
import flwr as fl
from flwr.common import parameters_to_ndarrays, Parameters
from flwr.server.client_proxy import ClientProxy
from flwr.common import FitRes
from typing import Dict, List, Optional, Tuple, Union

NUM_ROUNDS = 10


class SaveModelStrategy(fl.server.strategy.FedAvg):
    """FedAvg with final-round weight persistence."""

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict]:
        aggregated, metrics = super().aggregate_fit(server_round, results, failures)
        if aggregated is not None:
            weights = parameters_to_ndarrays(aggregated)
            if server_round == NUM_ROUNDS:
                np.savez("data/federated_final.npz",
                         coef=weights[0], intercept=weights[1])
                print(f"\n[Server] Final weights saved after round {server_round}")
        return aggregated, metrics


strategy = SaveModelStrategy(
    min_fit_clients=3,
    min_evaluate_clients=3,
    min_available_clients=3,
    fraction_fit=1.0,
    fraction_evaluate=1.0,
)

print(f"[Server] Starting FL server — {NUM_ROUNDS} rounds, waiting for 3 clients...")
fl.server.start_server(
    server_address="127.0.0.1:8080",
    config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
    strategy=strategy,
)
