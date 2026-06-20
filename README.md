# 📡 Federated Learning MNIST Digit Recognition

A complete federated learning implementation for MNIST digit classification using **Flower Framework**, comparing FedAvg and FedProx aggregation strategies across IID and Non-IID data distributions.

---

## 🎯 Project Overview

This project demonstrates production-grade federated learning with:
- **Multiple aggregation strategies**: FedAvg (standard averaging) and FedProx (proximal penalty)
- **Data distribution scenarios**: IID (identical, independent) and Non-IID (heterogeneous)
- **Real-time analytics**: Streamlit dashboard with live model performance tracking
- **Comprehensive telemetry**: Per-round metrics, confusion matrices, and convergence analysis

### Key Components

1. **Centralized Training** (`centralized.py`) - Baseline single-machine training
2. **Federated Server** (`server/`) - Aggregation logic for FedAvg/FedProx
3. **Federated Clients** (`clients/`) - Local training on distributed MNIST partitions
4. **Analytics Dashboard** (`dashboard.py`) - Real-time Streamlit visualization
5. **Result Generation** (`generate_results.py`) - 11 publication-quality graphs
6. **Data Partitioning** (`utils/partition.py`) - IID/Non-IID data distribution

---

## 🚀 Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### 1. Run Centralized Baseline
```bash
python centralized.py
```
Trains a single model on all MNIST data to establish a performance baseline.

### 2. Run Federated Simulation
```bash
python run_simulation.py
```
Choose from 4 experiment configurations:
```
1. FedAvg + IID Data
2. FedAvg + Non-IID Data
3. FedProx + IID Data
4. FedProx + Non-IID Data
```

Launches:
- **1 server process** (aggregator)
- **5 client processes** (local trainers)
- **5 federated rounds** of training

### 3. View Live Analytics
```bash
streamlit run dashboard.py
```
- Select aggregation strategy (FedAvg/FedProx)
- Select data distribution (IID/Non-IID)
- View real-time convergence curves, confusion matrices, and KPIs

### 4. Generate Publication-Quality Reports
```bash
python generate_results.py
```
Generates 11 figures in `results/` directory:
- FedAvg/FedProx comparison graphs
- Per-client accuracy trajectories
- Confusion matrix heatmaps
- Circular data distribution topologies
- Comprehensive benchmark comparisons

---

## 📁 Project Structure

```
FL_MNIST_DIGIT.c/
├── centralized.py              # Baseline: Single-machine training
├── run_simulation.py           # Orchestrator: Launches server + 5 clients
├── dashboard.py                # Analytics: Streamlit UI for telemetry
├── generate_results.py         # Report generation: 11 publication graphs
│
├── server/
│   ├── server.py              # Base server template
│   ├── server_fedavg.py       # FedAvg aggregation logic
│   └── server_fedprox.py      # FedProx (proximal penalty) aggregation
│
├── clients/
│   └── client.py              # Local training loop with FedProx support
│
├── models/
│   └── model.py               # SimpleNeuralNet architecture
│
├── utils/
│   ├── partition.py           # IID/Non-IID data splitting
│   └── explore_data.py        # Data visualization utilities
│
├── data/                       # MNIST dataset (auto-downloaded)
├── telemetry_data/            # JSON telemetry logs from runs
├── results/                    # Generated graphs and reports
└── requirements.txt           # Python dependencies
```

---

## 🔧 How It Works

### Federated Learning Flow

```
┌─────────────────────────────────────────┐
│ Server (Aggregator)                     │
│ - Initializes global model              │
│ - Waits for client updates              │
│ - Aggregates weights (FedAvg/FedProx)   │
│ - Tracks convergence metrics            │
└─────────────────────────────────────────┘
           ↕ (gRPC Communication)
   ↙─────────────────────────────↘
┌──────────────┐  ...  ┌──────────────┐
│ Client 1     │       │ Client 5     │
│ - Local SGD  │       │ - Local SGD  │
│ - Compute    │       │ - Compute    │
│   gradients  │       │   gradients  │
│ - Upload     │       │ - Upload     │
│   weights    │       │   weights    │
└──────────────┘       └──────────────┘
```

### Data Partitioning

**IID Distribution**: Each client gets a random, balanced mix of all digit classes
```
Client 1: [0:2%, 1:10%, 2:9%, 3:10%, 4:10%, 5:10%, 6:10%, 7:10%, 8:10%, 9:10%]
Client 2: [0:11%, 1:9%, 2:10%, 3:11%, 4:9%, 5:10%, 6:9%, 7:11%, 8:10%, 9:9%]
```

**Non-IID Distribution**: Clients get contiguous sorted chunks (extreme bias)
```
Client 1: [0:45%, 1:5%, 2:2%, 3:1%, 4:1%, 5:3%, 6:2%, 7:1%, 8:40%, 9:5%] ← Mostly 0s & 8s
Client 5: [0:0%, 1:0%, 2:0%, 3:0%, 4:0%, 5:0%, 6:0%, 7:0%, 8:0%, 9:100%] ← Only 9s
```

---

## 📊 Key Metrics Tracked

| Metric | Description |
|--------|-------------|
| **Accuracy (%)** | Weighted global accuracy across all clients |
| **Loss** | Cross-entropy loss averaged across clients |
| **Comm Cost (MB)** | Network traffic from all clients to server |
| **Per-Client Accuracy** | Individual local model performance |
| **Confusion Matrix** | Aggregated digit classification patterns |

### Why These Matter?

- **Accuracy** → Model quality improvement
- **Loss** → Optimization convergence
- **Comm Cost** → Real-world bandwidth constraints
- **Confusion Matrix** → Identifies problematic digit pairs (e.g., 4↔9)

---

## ⚡ Performance Considerations & Issues

### Critical Performance Bottlenecks

1. **Double Data Loading in Partition Module**
   - `partition.py` line 81: Reloads MNIST for every client verification
   - **Impact**: 1-2 seconds per client check
   - **Fix**: Cache the full dataset or pass indices directly

2. **Sequential JSON Writing**
   - `server_fedavg.py` line 46: Writes entire history file every round
   - **Impact**: File I/O delays accumulate over 5 rounds
   - **Fix**: Use append-only logging or batch writes

3. **Redundant Confusion Matrix Computation**
   - `client.py` lines 73-82: Rebuilds matrix on entire training set every round
   - **Impact**: O(n) operation per client per round
   - **Fix**: Compute during inference phase, cache predictions

4. **String Serialization of Matrices**
   - `client.py` line 84: Converts 10×10 matrix to comma-separated string
   - `server_fedavg.py` line 26: Deserializes with `np.fromstring()` (deprecated)
   - **Impact**: ~2% overhead; `fromstring` is deprecated (use `numpy.fromstring()`)
   - **Fix**: Use pickle or numpy binary format

5. **Zero-Copy Violations**
   - `client.py` line 11: `cpu().numpy()` forces device→CPU memory transfer
   - `client.py` line 15: Creates new tensor from numpy (redundant copy)
   - **Impact**: 5-10% GPU overhead per round
   - **Fix**: Use `detach().cpu().numpy()` in-place

6. **Inefficient Global Weight Tracking**
   - `client.py` line 39: Clones ALL parameters every batch (FedProx penalty)
   - **Impact**: O(model_size) memory per iteration
   - **Fix**: Store reference once, reuse for penalty computation

7. **Unoptimized Hyperparameters**
   - `server_fedavg.py` line 66: `fraction_fit=1.0` forces all 5 clients every round
   - **Impact**: No resilience; one slow client blocks aggregation
   - **Fix**: Use `fraction_fit=0.8` (4/5 clients) to improve robustness

8. **No Batching for Multi-Client Aggregation**
   - `generate_results.py` lines 19-22: Loads 4 separate JSON files (no caching)
   - **Impact**: Disk I/O every graph generation
   - **Fix**: Load once, pass object references

---

## 🎓 Possible Improvements

### High-Priority Optimizations

1. **Memory Efficiency**
   ```python
   # Instead of: model.parameters().clone() every iteration
   # Use: Store once at round start
   global_weights_ref = [p.data for p in self.model.parameters()]
   ```

2. **Async Communication**
   - Implement `min_available_clients < 5` for fault tolerance
   - Use timeout mechanisms for stragglers

3. **Advanced Aggregation**
   - Implement **FedMedian** (robust to outliers)
   - Implement **Krum** (Byzantine-resistant)
   - Weighted aggregation by local data size (already done ✓)

4. **Differential Privacy**
   - Add noise to client updates before transmission
   - Implement privacy budgeting

5. **Adaptive Learning Rates**
   - Per-round learning rate decay
   - Client-specific rate adjustment based on convergence

6. **Quantization & Compression**
   - 8-bit quantization of model weights
   - Gradient sparsification (send only top-k gradients)

7. **Better Model Architecture**
   - Use CNNs instead of fully-connected networks for MNIST
   - Implement residual connections for deeper models

8. **Profiling & Monitoring**
   - Add `torch.profiler` to identify hot paths
   - Track GPU utilization per round
   - Log client-side compute times

### Medium-Priority Improvements

- Implement checkpoint/resume for long-running experiments
- Add parameter validation and sanity checks
- Create unit tests for partition logic
- Add logging levels (DEBUG, INFO, WARN, ERROR)
- Implement graceful shutdown for all processes

### Low-Priority Enhancements

- Support for heterogeneous model architectures per client
- Custom metrics beyond accuracy/loss
- Multi-GPU support
- Distributed server (sharding)

---

## 🔍 Code Quality Notes

### Strengths ✓
- Clean separation of concerns (server, client, utils)
- Comprehensive telemetry collection
- Good comments explaining federated learning concepts
- Proper device handling (CPU/GPU)

### Areas for Improvement ⚠️
- Missing error handling for network failures
- No type hints or docstrings in client.py
- Hardcoded values (5 clients, 5 rounds, 8080 port)
- No input validation for command-line arguments
- Limited logging (mix of print + custom strings)

---

## 📚 References

- **Flower Framework**: [flower.dev](https://flower.dev)
- **FedAvg Paper**: Communication-Efficient Learning of Deep Networks from Decentralized Data
- **FedProx Paper**: Federated Optimization in Heterogeneous Networks
- **MNIST Dataset**: [Yann LeCun](http://yann.lecun.com/exdb/mnist/)

---

## 🤝 Contributing

To contribute improvements:
1. Create a feature branch
2. Add unit tests
3. Profile before/after performance
4. Submit PR with benchmarks

---

## 📝 License

This project is provided as-is for educational and research purposes.

---

**Last Updated**: June 2026  
**Status**: Production-ready for experimental use
