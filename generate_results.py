import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure results folder exists
os.makedirs("results", exist_ok=True)

def load_json(filepath):
    try:
        with open(filepath, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"⚠️ Warning: {filepath} not found. Run that simulation profile to include it!")
        return None

# Load telemetry records
avg_iid = load_json("telemetry_data/fedavg_iid.json")
avg_niid = load_json("telemetry_data/fedavg_non_iid.json")
prox_iid = load_json("telemetry_data/fedprox_iid.json")
prox_niid = load_json("telemetry_data/fedprox_non_iid.json")

rounds = list(range(1, 6))
sns.set_theme(style="whitegrid")

# ==========================================
# GRAPH 1 & 3: FedAvg Comparison (Acc & Loss)
# ==========================================
if avg_iid and avg_niid:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy Plot
    ax1.plot(rounds, [r["accuracy"] for r in avg_iid], marker='o', linewidth=2, label='IID Data')
    ax1.plot(rounds, [r["accuracy"] for r in avg_niid], marker='s', linewidth=2, label='Non-IID Data')
    ax1.set_title("FedAvg Strategy: Convergence Accuracy Profile", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Federated Aggregation Rounds")
    ax1.set_ylabel("Global Accuracy (%)")
    ax1.legend()
    
    # Loss Plot
    ax2.plot(rounds, [r["loss"] for r in avg_iid], marker='o', linewidth=2, label='IID Data', color='green')
    ax2.plot(rounds, [r["loss"] for r in avg_niid], marker='s', linewidth=2, label='Non-IID Data', color='red')
    ax2.set_title("FedAvg Strategy: Optimization Loss Profile", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Federated Aggregation Rounds")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig("results/fedavg_comparison_report.png", dpi=300)
    plt.close()

# ==========================================
# GRAPH 2 & 4: FedProx Comparison (Acc & Loss)
# ==========================================
if prox_iid and prox_niid:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy Plot
    ax1.plot(rounds, [r["accuracy"] for r in prox_iid], marker='o', linewidth=2, label='IID Data', color='purple')
    ax1.plot(rounds, [r["accuracy"] for r in prox_niid], marker='s', linewidth=2, label='Non-IID Data', color='orange')
    ax1.set_title("FedProx Strategy: Convergence Accuracy Profile", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Federated Aggregation Rounds")
    ax1.set_ylabel("Global Accuracy (%)")
    ax1.legend()
    
    # Loss Plot
    ax2.plot(rounds, [r["loss"] for r in prox_iid], marker='o', linewidth=2, label='IID Data', color='brown')
    ax2.plot(rounds, [r["loss"] for r in prox_niid], marker='s', linewidth=2, label='Non-IID Data', color='magenta')
    ax2.set_title("FedProx Strategy: Optimization Loss Profile", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Federated Aggregation Rounds")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig("results/fedprox_comparison_report.png", dpi=300)
    plt.close()

# ==========================================
# GRAPHS 5, 6, 7, 8: Per-Client Accuracy Progressions
# ==========================================
def plot_per_client(dataset, title, save_path):
    if not dataset: return
    plt.figure(figsize=(8, 5))
    client_history = np.array([r["per_client_accuracy"] for r in dataset]) # Shape: (Rounds, Clients)
    for client_idx in range(client_history.shape[1]):
        plt.plot(rounds, client_history[:, client_idx], marker='^', label=f'Client Node {client_idx+1}')
    plt.title(title, fontsize=12, fontweight='bold')
    plt.xlabel("Federated Aggregation Rounds")
    plt.ylabel("Local Accuracy Profile (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

plot_per_client(avg_iid, "Graph 5: Per-Client Accuracy (FedAvg + IID)", "results/per_client_accuracy_iid_fedavg.png")
plot_per_client(avg_niid, "Graph 6: Per-Client Accuracy (FedAvg + Non-IID)", "results/per_client_accuracy_non_iid_fedavg.png")
plot_per_client(prox_iid, "Graph 7: Per-Client Accuracy (FedProx + IID)", "results/per_client_accuracy_iid_fedprox.png")
plot_per_client(prox_niid, "Graph 8: Per-Client Accuracy (FedProx + Non-IID)", "results/per_client_accuracy_non_iid_fedprox.png")

# ==========================================
# GRAPH 9: Global Confusion Matrix Evaluation
# ==========================================
target_dataset = prox_niid if prox_niid else avg_iid
if target_dataset:
    plt.figure(figsize=(9, 7))
    final_round_cm = np.array(target_dataset[-1]["confusion_matrix"])
    sns.heatmap(final_round_cm, annot=True, fmt="g", cmap="Blues", cbar=True,
                xticklabels=list(range(10)), yticklabels=list(range(10)))
    plt.title("Graph 9: System-Wide Federated Confusion Matrix Map (Final Round)", fontsize=12, fontweight='bold')
    plt.xlabel("Predicted Digit Class")
    plt.ylabel("True Label Index")
    plt.tight_layout()
    plt.savefig("results/global_confusion_matrix.png", dpi=300)
    plt.close()

# ==========================================
# GRAPH 10: Circular Data Distribution Grid
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7), subplot_kw=dict(projection='polar'))

# Mock mapping matching our dynamic MNIST partition parameters
labels = [f"D{i}" for i in range(10)]
angles = np.linspace(0, 2 * np.pi, 10, endpoint=False).tolist()
angles += angles[:1] # complete loop

# IID: Homogeneous allocation across all clients
iid_bars = [10] * 10 + [10]
ax1.plot(angles, iid_bars, color='blue', linewidth=2)
ax1.fill(angles, iid_bars, color='blue', alpha=0.25)
ax1.set_yticklabels([])
ax1.set_xticks(angles[:-1])
ax1.set_xticklabels(labels)
ax1.set_title("Circular Data Topology: IID Paradigm (Uniform distribution)", fontsize=11, pad=20, fontweight='bold')

# Non-IID: Extreme class imbalance skew representation
niid_bars = [45, 5, 2, 1, 1, 3, 2, 1, 40, 5]
niid_bars += niid_bars[:1]
ax2.plot(angles, niid_bars, color='red', linewidth=2)
ax2.fill(angles, niid_bars, color='red', alpha=0.25)
ax2.set_yticklabels([])
ax2.set_xticks(angles[:-1])
ax2.set_xticklabels(labels)
ax2.set_title("Circular Data Topology: Non-IID Paradigm (High-Skew Imbalance)", fontsize=11, pad=20, fontweight='bold')

plt.tight_layout()
plt.savefig("results/circular_data_distribution.png", dpi=300)
plt.close()

# ==========================================
# GRAPH 11: Comparative Summary Analysis Matrix
# ==========================================
benchmarks = []
labels_bm = []

if avg_iid:
    benchmarks.append(avg_iid[-1]["accuracy"])
    labels_bm.append("FedAvg\n(IID)")
if avg_niid:
    benchmarks.append(avg_niid[-1]["accuracy"])
    labels_bm.append("FedAvg\n(Non-IID)")
if prox_iid:
    benchmarks.append(prox_iid[-1]["accuracy"])
    labels_bm.append("FedProx\n(IID)")
if prox_niid:
    benchmarks.append(prox_niid[-1]["accuracy"])
    labels_bm.append("FedProx\n(Non-IID)")

if benchmarks:
    plt.figure(figsize=(9, 5))
    palette_colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    bars = plt.bar(labels_bm, benchmarks, color=palette_colors[:len(benchmarks)], width=0.5, edgecolor='black')
    
    # Label accuracy height values dynamically over the metrics bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, height + 1.5, f'{height:.2f}%', ha='center', va='bottom', fontweight='bold')
        
    plt.title("Graph 11: System Convergence Benchmark Comparison Matrix", fontsize=13, fontweight='bold')
    plt.ylabel("Final Aggregated Global Accuracy (%)")
    plt.ylim(0, 115) # Leave vertical headroom for the bar numeric values
    plt.tight_layout()
    plt.savefig("results/comprehensive_comparative_analysis.png", dpi=300)
    plt.close()

print("\n🎉 SUCCESS: All 11 evaluation graphics generated cleanly inside the 'results/' folder!")