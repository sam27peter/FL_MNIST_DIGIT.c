import streamlit as st
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Federated Analytics Core", layout="wide")

st.title("📡 Federated Learning Real-Time Analytics Dashboard")
st.markdown("Analyzing global model consolidation, weight divergence, and telemetry signatures across diverse paradigms.")

# 🧭 SIDEBAR NAVIGATION
st.sidebar.header("🕹️ Experiment Configurations")
strategy_choice = st.sidebar.selectbox("Select Aggregation Strategy", ["FedAvg", "FedProx"])
data_choice = st.sidebar.selectbox("Select Data Distribution", ["IID", "Non-IID"])

# Map UI choices to your clean telemetry files
file_prefix = f"{strategy_choice.lower()}_{data_choice.lower().replace('-', '_')}"
ledger_path = f"telemetry_data/{file_prefix}.json"

if not os.path.exists(ledger_path):
    st.error(f"❌ Telemetry ledger not found at **'{ledger_path}'**. Please execute option ({strategy_choice} + {data_choice}) in your simulation engine first!")
else:
    # Read data from file safely
    with open(ledger_path, "r") as f:
        data = json.load(f)
        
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
        st.metric(
            label=f"Latest {strategy_choice} Accuracy", 
            value=f"{accuracies[-1]:.2f}%", 
            delta=f"{accuracies[-1] - accuracies[0]:.2f}%"
        )
    with col2:
        st.metric(
            label=f"Latest {strategy_choice} Loss", 
            value=f"{losses[-1]:.4f}", 
            delta=f"{losses[-1] - losses[0]:.4f}", 
            delta_color="inverse"
        )
    with col3:
        st.metric(label="Total Network Traffic Profile", value=f"{sum(costs):.2f} MB")
        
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
    
    # 🧮 THIRD ROW: LIVE CONFUSION MATRIX TRAJECTORY
    st.subheader("🧱 System-Wide Federated Confusion Matrix Map")
    st.markdown("Move the slider to see exactly how individual digit classifications stabilized over communication rounds.")
    
    selected_round = st.slider("Select Communication Round Target", min_value=1, max_value=len(data), value=len(data))
    
    target_round_data = data[selected_round - 1]
    matrix_raw = np.array(target_round_data["confusion_matrix"])
    
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        matrix_raw, 
        annot=True, 
        fmt="g", 
        cmap="Blues" if strategy_choice == "FedAvg" else "Purples", 
        xticklabels=list(range(10)), 
        yticklabels=list(range(10)),
        ax=ax
    )
    plt.xlabel("Predicted Digits")
    plt.ylabel("True Digits")
    st.pyplot(fig)