import json
import os
import matplotlib.pyplot as plt

ledger_path = "telemetry_history.json"

if not os.path.exists(ledger_path):
    print("❌ Error: Run a simulation first to generate telemetry_history.json!")
else:
    with open(ledger_path, "r") as f:
        data = json.load(f)

    rounds = [r["round"] for r in data]
    accuracies = [r["accuracy"] for r in data]
    losses = [r["loss"] for r in data]

    # Create a clean dual-plot canvas
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Global Consolidation Accuracy
    ax1.plot(rounds, accuracies, marker='o', color='#2ca02c', linewidth=2, label='Global Accuracy')
    ax1.set_title("Global Federated Accuracy Curve", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Communication Rounds")
    ax1.set_ylabel("Accuracy (%)")
    ax1.grid(True, linestyle='--')

    # Plot 2: Global Evaluation Loss
    ax2.plot(rounds, losses, marker='s', color='#d62728', linewidth=2, label='Global Loss')
    ax2.set_title("Global Federated Loss Trajectory", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Communication Rounds")
    ax2.set_ylabel("Loss Magnitude")
    ax2.grid(True, linestyle='--')

    plt.tight_layout()
    
    # Save a permanent png image for your final report markdown file
    output_image = "federated_performance_report.png"
    plt.savefig(output_image, dpi=300)
    print(f"🎯 Visual charts compiled successfully! Check your project folder for: '{output_image}'")
    
    # Render to screen
    plt.show()