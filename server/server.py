import flwr as fl
import numpy as np
import json
import os

def aggregate_fit_metrics(metrics):
    """
    Callback function that intercepts metrics payloads from all clients,
    performs weighted metric evaluation, and saves the historical state to disk.
    """
    if not metrics:
        return {}
    
    # Determine the total images trained across the whole network this round
    total_examples = sum([num_ex for num_ex, _ in metrics])
    
    aggregated_acc = 0.0
    aggregated_loss = 0.0
    total_comm_cost = 0.0
    
    # 10x10 zero matrix to compound the structural confusion states of all nodes
    global_conf_matrix = np.zeros((10, 10), dtype=int)
    
    for num_ex, m in metrics:
        # Calculate client weight proportion relative to the whole network
        weight = num_ex / total_examples
        
        aggregated_acc += m["accuracy"] * weight
        aggregated_loss += m["loss"] * weight
        total_comm_cost += m["comm_cost_mb"]
        
        # Reconstruct the 10x10 matrix from the string transmission format
        matrix_array = np.fromstring(m["confusion_matrix"], sep=',', dtype=int).reshape(10, 10)
        global_conf_matrix += matrix_array

    # Read existing timeline profile database or initialize empty list
    history_file = "telemetry_history.json"
    history_data = []
    if os.path.exists(history_file):
        with open(history_file, "r") as f:
            try:
                history_data = json.load(f)
            except:
                pass
                
    current_round = len(history_data) + 1
    
    # Construct complete structural round snapshot
    round_summary = {
        "round": current_round,
        "accuracy": float(aggregated_acc),
        "loss": float(aggregated_loss),
        "comm_cost_mb": float(total_comm_cost),
        "confusion_matrix": global_conf_matrix.tolist()
    }
    history_data.append(round_summary)
    
    # Write directly to disk file for real-time visualization pickup
    with open(history_file, "w") as f:
        json.dump(history_data, f, indent=4)

    # 🖥️ MASTER SERVER CONTROL DASHBOARD LOGGING
    print(f"\n=========================================================")
    print(f"📡 GLOBAL ROUND {current_round} ORCHESTRATION COMPLETED")
    print(f"=========================================================")
    print(f"📈 Aggregated Accuracy : {aggregated_acc:.2f}%")
    print(f"📉 Aggregated Loss     : {aggregated_loss:.4f}")
    print(f"💾 Total Network Load  : {total_comm_cost:.3f} MB")
    print(f"=========================================================\n")

    return {
        "accuracy": aggregated_acc,
        "loss": aggregated_loss,
        "comm_cost_mb": total_comm_cost
    }

def main():
    # Clean out any old tracking files from previous test attempts
    if os.path.exists("telemetry_history.json"):
        os.remove("telemetry_history.json")
        
    print("🚀 Initializing Federated Core Server Hub...")
    
    # Instantiate standard aggregation strategy with custom hook callbacks
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,           # Force all connected clients to train every round
        fraction_evaluate=1.0,      # Evaluate all clients every round
        min_fit_clients=5,          # Don't start rounds until all 5 clients are active
        min_available_clients=5,    
        fit_metrics_aggregation_fn=aggregate_fit_metrics
    )
    
    # Fire up the runtime engine binding on localhost
    fl.server.start_server(
        server_address="127.0.0.1:8080",
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy
    )

if __name__ == "__main__":
    main()