# ROSIE: Routine-Oriented Graph and Sequence Inference Engine for Personalized Activity Forecasting in Ambient Assisted Living

## 📋 Overview

**ROSIE** (Routine-Oriented Graph and Sequence Inference Engine) is a novel system for personalized activity forecasting in Ambient Assisted Living (AAL) environments. ROSIE integrates routine-aware knowledge graphs, GNN-enhanced sequence prediction, and hybrid retrieval mechanisms to enable proactive, context-sensitive assistance for elderly individuals living independently in smart home environments.

### Key Features

- 🧠 **Routine-Aware Knowledge Graphs**: Temporal structure encoding through session-based categorization (Morning Weekday, Evening Weekend, etc.)
- 🔮 **GNN-Enhanced Forecasting**: Combines frequency-based graph traversal with learned contextual predictions
- 🔄 **Hybrid Retrieval Architecture**: Fuses graph-based reasoning with semantic search for natural language queries
- 🏠 **End-to-End Task Planning**: Translates predicted activities into executable actions in VirtualHome simulation

---

## 🎥 Demo Video

<!-- Add your video demo here -->
<!-- Option 1: Embedded YouTube video -->

[![ROSIE Demo Video](http://img.youtube.com/vi/0eQCfJ8HMas/0.jpg)](https://www.youtube.com/watch?v=0eQCfJ8HMas "ROSIE Demo Video")

<!-- Option 2: Embedded video file -->
<!-- <video width="640" height="480" controls>
  <source src="./demo.mp4" type="video/mp4">
  Your browser does not support the video tag.
</video> -->

<!-- > **Note**: Replace `YOUR_VIDEO_ID` with your actual YouTube video ID, or uncomment Option 2/3 for local video file or direct link. -->

---

## 🛠️ Installation

### Prerequisites

- Python 3.8+
- PyTorch 1.12+
- CUDA (optional, for GPU acceleration)

### Setup Environment

```bash
# Clone the repository
git clone https://github.com/yourusername/ROSIE.git
cd ROSIE

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 📁 Repository Structure

```
ROSIE/
├── graphRAG/                          # Main ROSIE framework
│   ├── context_builder_3.py          # Knowledge graph construction
│   ├── gnn_builder.py                # GNN model training
│   ├── graphRAG_retriever_2.py       # ROSIE retriever (main system)
│   ├── subGraphRAG_retriever.py      # SubgraphRAG baseline
│   ├── llm_retriever.py              # LLM-only baseline
│   └── ToG_retriever_2.py            # ToG baseline
├── datasetEvaluateGraph/             # Evaluation data generation
│   └── eval_data_generator.py        # Generate test datasets
├── virtualHomeTest/                   # VirtualHome simulation
│   └── virtualhome/simulation/unity_simulator/
│       └── test.py                   # Demonstration script
├── requirements.txt                   # Python dependencies
└── README.md                         # This file
```

---

## 🚀 Reproducing Experimental Results

### Step 1: Build Knowledge Graph and Train GNN Model

Navigate to the `graphRAG` directory and build the knowledge graph:

```bash
cd graphRAG

# Build knowledge graph JSON file
python context_builder_3.py

# Train GNN model (creates gnn_model/ folder)
python gnn_builder.py
```

**Output**:

- Knowledge graph JSON file
- `gnn_model/` folder containing trained GNN weights

---

### Step 2: Generate Evaluation Datasets

Navigate to the evaluation directory and generate test datasets:

```bash
cd ../datasetEvaluateGraph

# Generate Random Frequency Prediction dataset
python eval_data_generator.py

# Generate High Frequency Prediction dataset
python eval_data_generator.py --use_frequency
```

**Output**: `evaluation_dataset.json` for each benchmark

---

### Step 3: Run Experiments

Return to the `graphRAG` directory and run evaluations:

```bash
cd ../graphRAG

# Run ROSIE (proposed method)
python graphRAG_retriever_2.py

# Run baselines
python subGraphRAG_retriever.py    # SubgraphRAG baseline
python llm_retriever.py            # LLM-only baseline
python ToG_retriever_2.py          # ToG baseline
python /SR-GNN/inference.py --model_dir ./SR-GNN/checkpoints/ --eval_data ../datasetEvaluateGraph/evaluation_dataset.json    # SR-GNN

```

---

### 📈 Experimental Results

#### Performance Comparison on Random and High Frequency Prediction

**Random Frequency Prediction**

| Model              | Hits@1     | Hits@3     | Hits@5     | Recall@1   | Recall@3   | Recall@5   |
| ------------------ | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- |
| LLM-only Retriever | 0.0500     | 0.2000     | 0.2000     | 0.0500     | 0.1500     | 0.1917     |
| SubgraphRAG        | 0.0500     | 0.2500     | 0.4000     | 0.0417     | 0.3167     | 0.4500     |
| ToG                | 0.2000     | 0.3000     | 0.3500     | 0.2250     | 0.3333     | 0.3500     |
| SR-GNN             | 0.0333     | 0.0833     | 0.2333     | 0.1500     | 0.2750     | 0.3500     |
| **ROSIE**          | **0.4000** | **0.3500** | **0.5500** | **0.3583** | **0.5250** | **0.5667** |

**High Frequency Prediction**

| Model              | Hits@1     | Hits@3     | Hits@5     | Recall@1   | Recall@3   | Recall@5   |
| ------------------ | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- |
| LLM-only Retriever | 0.0000     | 0.3500     | 0.4000     | 0.0333     | 0.3583     | 0.3583     |
| SubgraphRAG        | **0.4500** | **0.5200** | **0.6000** | 0.4583     | 0.5500     | 0.6000     |
| ToG                | 0.1500     | 0.2500     | 0.2500     | 0.2583     | 0.3000     | 0.3500     |
| SR-GNN             | 0.1500     | 0.4250     | 0.4750     | 0.1417     | 0.3667     | 0.3833     |
| **ROSIE**          | 0.3500     | 0.4500     | 0.5500     | **0.5167** | **0.5833** | **0.6083** |

> **Bold** indicates best performance for each metric. ROSIE achieves the most balanced performance across both benchmarks.

---

## 🏠 VirtualHome Simulation Demo

### Installation

1. **Install VirtualHome**:

   Follow the official VirtualHome installation guide to download and set up the environment:

   📖 [VirtualHome Installation Guide](http://virtual-home.org/documentation/master/get_started/get_started.html#installation)

2. **Add Demonstration Script**:

   After installing VirtualHome, copy our `test.py` script to the VirtualHome simulation directory:

```bash
   # Copy test.py from this repository to your VirtualHome installation
   cp test.py /path/to/virtualhome/virtualhome/simulation/unity_simulator/
```

**Target directory structure**:

```
   virtualhome/
   └── virtualhome/
       └── simulation/
           └── unity_simulator/
               └── test.py  # Place our test.py here
```

### Running the Demo

1. **Launch VirtualHome Executable**:

```bash
   # Navigate to VirtualHome installation directory
   ./VirtualHome.exe  # On Windows
   # ./VirtualHome.x86_64  # On Linux
```

2. **Run Demonstration Script**:

```bash
   cd /path/to/virtualhome/virtualhome/simulation/unity_simulator/
   python test.py
```

**Expected Output**:

- VirtualHome simulation showing the agent executing forecasted tasks (prepare clothes → tidy house → prepare breakfast) while the user performs personal hygiene

> **Note**: The VirtualHome repository is not included in this repo due to size constraints. Please download VirtualHome separately and place our `test.py` script in the appropriate directory as instructed above.

---

## 📦 Dataset

This work uses the **CASAS Smart Home Dataset**:

- 📄 [CASAS Dataset Information](http://casas.wsu.edu/)
- Contains longitudinal sensor data from real smart homes
- Our experiments use data from 12 households over 3 months

---

## 🔧 Hyperparameter Configuration

Key hyperparameters (see paper Section 4.3 for details):

| Parameter          | Value     | Description                                             |
| ------------------ | --------- | ------------------------------------------------------- |
| Beam Width         | 13-15     | Number of candidate sequences maintained during search  |
| GNN Influence (γ)  | 0.3-0.5   | Weight of GNN predictions in hybrid scoring             |
| Routine Multiplier | 1.2×/0.8× | Asymmetric weighting for routine vs. global transitions |
| Search Depth       | 3-5       | Number of future actions to predict                     |

---

## 🙏 Acknowledgments

- **CASAS Dataset**: Washington State University Center for Advanced Studies in Adaptive Systems
- **VirtualHome**: [VirtualHome Team](http://virtual-home.org/)
- Baselines: SubgraphRAG, ToG, SR-GNN original implementations
