import streamlit as st
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Federated Analytics Core", layout="wide")

st.title("📡 Federated Learning Real-Time Analytics Dashboard")
st.markdown("Analyzing global model consolidation, weight divergence, and telemetry signatures.")

# Check for telemetry history ledger
ledger_path = "telemetry_history.json"

if not os.path.exists(ledger_path):
    st.error(f"❌ Telemetry history ledger not found at '{ledger_path}'. Please run a simulation first!")
else:
    # Read data from file
    with open(ledger_path, "r") as f:
        data = json.load(f)
        
    # Convert data to DataFrame for smooth charting
    rounds = [r["round"] for r in data]
    accuracies = [r["accuracy"] for r in data]
    losses = [r["loss"] for r in data]
    costs = [r["comm_cost_mb"] for r in data]
    
    df = pd.DataFrame({
        "Round": rounds,
        "Accuracy (%)": accuracies,
        "Loss": losses,
        "Bandwidth (MB)": costs
    })
    
    # 📊 TOP ROW: KEY PERFORMANCE INDICATORS (KPIs)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Latest Aggregated Accuracy", value=f"{accuracies[-1]:.2f}%", delta=f"{accuracies[-1] - accuracies[0]:.2f}%")
    with col2:
        st.metric(label="Latest Aggregated Loss", value=f"{losses[-1]:.4f}", delta=f"{losses[-1] - losses[0]:.4f}", delta_color="inverse")
    with col3:
        st.metric(label="Total Network Transmitted", value=f"{sum(costs):.2f} MB")
        
    st.markdown("---")
    
    # 📈 SECOND ROW: HISTORICAL GRAPH SLICES
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("📈 Global Accuracy Convergence Curve")
        st.line_chart(df.set_index("Round")["Accuracy (%)"])
        
    with col_right:
        st.subheader("📉 Global Loss Trajectory Curve")
        st.line_chart(df.set_index("Round")["Loss"])
        
    st.markdown("---")
    
    # 🧮 THIRD ROW: THE SMOKING GUN - CONFUSION MATRIX HEATMAP
    st.subheader("🧱 Global Consolidated Confusion Matrix Matrix (Round-by-Round)")
    st.markdown("Select a training round to visualize exactly where the model is getting confused.")
    
    selected_round = st.slider("Select Communication Round Target", min_value=1, max_value=len(data), value=len(data))
    
    # Extract confusion matrix array for the selected round
    target_round_data = data[selected_round - 1]
    matrix_raw = np.array(target_round_data["confusion_matrix"])
    
    # Render Heatmap with Seaborn/Matplotlib
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix_raw, 
        annot=True, 
        fmt="d", 
        cmap="Blues" if max(accuracies) < 97 or selected_round == 1 else "YlOrRd", 
        xticklabels=list(range(10)), 
        yticklabels=list(range(10)),
        ax=ax
    )
    plt.xlabel("Predicted Digits")
    plt.ylabel("True Digits")
    
    st.pyplot(fig)