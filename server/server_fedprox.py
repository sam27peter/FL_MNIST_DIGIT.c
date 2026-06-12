import flwr as fl
import json
import os
import sys
import numpy as np

# 💡 FIX: Inherit explicitly from FedProx strategy core
class FedProxTelemetryStrategy(fl.server.strategy.FedProx):
    def __init__(self, distribution_type, *args, **kwargs):
        # Set a default proximal penalty parameter (mu)
        if "proximal_mu" not in kwargs:
            kwargs["proximal_mu"] = 1.0
        super().__init__(*args, **kwargs)
        self.distribution_type = distribution_type.lower().replace('-', '_')
        self.run_name = f"fedprox_{self.distribution_type}"
        self.history = []

    def aggregate_fit(self, server_round, results, failures):
        # Let Flower handle FedProx parameter updates
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        if aggregated_parameters is None or not results:
            return aggregated_parameters, aggregated_metrics

        # Compute sample-weighted metrics for telemetry tracking
        sample_counts = [fit_res.num_examples for _, fit_res in results]
        total_samples = sum(sample_counts)

        client_accuracies = [float(fit_res.metrics["accuracy"]) for _, fit_res in results]
        client_losses = [float(fit_res.metrics["loss"]) for _, fit_res in results]
        comm_costs = [float(fit_res.metrics["comm_cost_mb"]) for _, fit_res in results]
        matrices = [np.fromstring(fit_res.metrics["confusion_matrix"], sep=",").reshape(10, 10) for _, fit_res in results]

        weighted_accuracy = sum(acc * samples for acc, samples in zip(client_accuracies, sample_counts)) / total_samples
        weighted_loss = sum(loss * samples for loss, samples in zip(client_losses, sample_counts)) / total_samples
        total_comm_cost = sum(comm_costs)
        consolidated_matrix = sum(matrices)

        self.history.append({
            "round": server_round,
            "accuracy": weighted_accuracy,
            "loss": weighted_loss,
            "comm_cost_mb": total_comm_cost,
            "per_client_accuracy": client_accuracies,
            "per_client_loss": client_losses,
            "confusion_matrix": consolidated_matrix.tolist()
        })

        os.makedirs("telemetry_data", exist_ok=True)
        with open(f"telemetry_data/{self.run_name}.json", "w") as f:
            json.dump(self.history, f, indent=4)

        print(f"\n📡 [FEDPROX SERVER] ROUND {server_round} MERGE COMPLETE | Sample-Weighted Accuracy: {weighted_accuracy:.2f}%")
        return aggregated_parameters, aggregated_metrics

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("❌ Usage: python server_fedprox.py [IID|Non-IID]")
        sys.exit(1)
        
    dist_type = sys.argv[1]
    print(f"🏛️ Launching Explicit FedProx Server Core [{dist_type}]...")
    
    fl.server.start_server(
        server_address="127.0.0.1:8080",
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=FedProxTelemetryStrategy(
            distribution_type=dist_type,
            proximal_mu=1.0,  # Explicit structural regularizer
            fraction_fit=1.0, fraction_evaluate=1.0,
            min_fit_clients=5, min_evaluate_clients=5, min_available_clients=5
        )
    )