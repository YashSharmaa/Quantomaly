# Quantomaly

<p align="center">
  <img src="assets/banner.svg" alt="Quantomaly - Partitioned Quantum Neural Network for Smart Grid Anomaly Detection" width="100%">
</p>

<p align="center">
  <a href="#installation"><img src="https://img.shields.io/badge/python-3.9+-blue.svg" alt="Python 3.9+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/PennyLane-0.38+-purple.svg" alt="PennyLane"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/PyTorch-2.0+-red.svg" alt="PyTorch"></a>
</p>

**Partitioned quantum neural network for smart grid anomaly detection with certified adversarial robustness via quantum noise privacy amplification. Handles complex-valued phasor data, scales efficiently through circuit partitioning.**

## Quick Start

```python
import torch
from src.models.qupid import QUPIDLite
from src.data.phasor import create_synthetic_phasor_data
from src.training.trainer import QUPIDTrainer

# Generate synthetic PMU phasor data
complex_data, labels = create_synthetic_phasor_data(
    n_samples=1000,
    n_pmus=4,
    anomaly_ratio=0.2,
)

# Create QUPID model
model = QUPIDLite(
    n_features=48,  # 4 PMUs x 12 features
    n_qubits=4,
    n_classes=6,
)

# Train
trainer = QUPIDTrainer(model, lr=0.01)
trainer.train(train_loader, val_loader, n_epochs=100)

# Evaluate
metrics = trainer.evaluate(test_loader)
print(f"Accuracy: {metrics.accuracy:.4f}")
```

## How It Works

Quantomaly implements QUPID (Quantum Partitioned neural network for anomaly Detection), a hybrid quantum-classical architecture designed for smart grid security.

### Architecture Overview

1. **Complex Phasor Encoding**: PMU measurements (voltage/current magnitudes and phase angles) are represented as complex phasors `V·e^(jα)`, preserving the natural mathematical structure of AC power systems.

2. **Partitioned Processing**: Input data is divided into K partitions based on neighboring PMUs. Each partition is processed by a separate quantum circuit, enabling:
   - Scalability through reduced qubit requirements: O(K·log₂(features)) vs O(log₂(total))
   - Localized sensitivity to regional anomalies
   - Parallel circuit execution

3. **Quantum Feature Extraction**: Each partition circuit uses:
   - Amplitude encoding for complex data
   - Parameterized ansatz with RY/RZ rotations and CNOT entanglement
   - Measurement-based feature extraction

4. **Classical Classification**: Concatenated quantum features pass through fully-connected layers with ReLU activations for final classification.

### R-QUPID: Certified Robustness

The robust variant R-QUPID provides certified adversarial robustness through:

- **Classical Gaussian Noise**: Differential privacy mechanism on input
- **Quantum Depolarizing Noise**: Privacy amplification via quantum channels
- **Combined Guarantee**: (Kε, K(1-p)√(1-φ)δ)-DP with certified robustness radius

## Installation

```bash
# Clone repository
git clone https://github.com/yashsharma/Quantomaly.git
cd Quantomaly

# Install dependencies
pip install -r requirements.txt
```

### Requirements

- Python 3.9+
- PennyLane 0.38+
- PyTorch 2.0+
- NumPy, Pandas, scikit-learn

## Usage Examples

### Training QUPID

```python
from src.models.qupid import QUPID
from src.data.ics_dataset import ICSDataset, create_dataloaders
from src.training.trainer import QUPIDTrainer

# Load and preprocess data
train_loader, test_loader = create_dataloaders(
    train_data, train_labels,
    test_data, test_labels,
    batch_size=128,
)

# Initialize model
model = QUPID(
    n_features=48,
    n_partitions=4,
    n_qubits_per_partition=5,
    n_layers=3,
    n_classes=6,
)

# Train with early stopping
trainer = QUPIDTrainer(model, lr=0.01, device='cuda')
tracker = trainer.train(
    train_loader,
    val_loader=test_loader,
    n_epochs=200,
    early_stopping=20,
)

print(tracker.summary())
```

### Evaluating Adversarial Robustness

```python
from src.models.r_qupid import RQUPID
from src.attacks import FGSM, PGD

# Create robust model
model = RQUPID(
    n_features=48,
    n_partitions=4,
    classical_noise_sigma=0.1,
    quantum_noise_strength=0.01,
)

# Evaluate under attacks
fgsm = FGSM(model, epsilon=0.1)
clean_acc, adv_acc = fgsm.evaluate(test_loader)

pgd = PGD(model, epsilon=0.1, n_steps=10)
clean_acc, pgd_acc = pgd.evaluate(test_loader)

print(f"Clean Accuracy: {clean_acc:.4f}")
print(f"FGSM Accuracy:  {adv_acc:.4f}")
print(f"PGD Accuracy:   {pgd_acc:.4f}")
```

### Working with Complex Phasor Data

```python
from src.data.phasor import PhasorData, ComplexPhasor

# Create phasor from magnitude and angle
phasor = ComplexPhasor(magnitude=1.0, angle=0.5)
z = phasor.to_complex()  # 1.0 * e^(0.5j)

# Prepare PMU data for QUPID
phasor_handler = PhasorData(n_pmus=4, features_per_pmu=12)
partitions = phasor_handler.partition_by_pmu(complex_data)
encoded = phasor_handler.to_amplitude_encoding(partitions[0])
```

## Baseline Models

Quantomaly includes several baseline models for comparison:

| Model | Description |
|-------|-------------|
| `MLP` | Multi-layer perceptron |
| `InceptionNet` | 1D Inception modules for tabular data |
| `MTLLSTM` | Multi-task learning LSTM |
| `HQDNN` | Hybrid quantum-classical DNN |
| `FTTransformer` | Feature Tokenizer + Transformer |

```python
from src.models.baselines import MLP, FTTransformer

mlp = MLP(n_features=96, n_classes=6)
transformer = FTTransformer(n_features=96, n_classes=6)
```

## Project Structure

```
Quantomaly/
├── src/
│   ├── data/           # Phasor data handling, dataset loaders
│   ├── models/         # QUPID, R-QUPID, baselines
│   ├── attacks/        # FGSM, PGD adversarial attacks
│   ├── training/       # Trainer, metrics
│   └── utils/          # Configuration
├── tests/              # Comprehensive test suite
├── examples/           # Usage examples
└── assets/             # SVG banner
```

## Industry Applications

| Industry | Use Case |
|----------|----------|
| **Energy & Utilities** | Real-time anomaly detection in transmission networks, identifying cyber attacks on SCADA systems, predictive maintenance for grid equipment |
| **Manufacturing** | Detecting equipment faults in industrial control systems, identifying anomalous patterns in factory sensor networks |
| **Finance** | Fraud detection in high-frequency trading systems where signal integrity is critical, anomaly detection in time-series financial data |
| **Telecommunications** | Identifying network intrusions through signal anomaly detection, monitoring power systems in data centers |
| **Transportation** | Railway power system monitoring, electric vehicle charging infrastructure security |
| **Defense** | Critical infrastructure protection, secure communications monitoring |

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_qupid.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## Citation

If you use Quantomaly in your research, please cite:

```bibtex
@article{qupid2026,
  title={QUPID: A Partitioned Quantum Neural Network for Anomaly Detection in Smart Grid},
  author={Ngo, Hoang M. and Jeter, Tre' R. and Seo, Jung Taek and Thai, My T.},
  journal={arXiv preprint arXiv:2601.11500},
  year={2026}
}
```

## Contributing

Contributions are welcome. Please open an issue first to discuss proposed changes.

1. Fork the repository
2. Create a feature branch
3. Make changes with tests
4. Submit a pull request

## License

MIT License - see [LICENSE](LICENSE) for details.

---

<p align="center">
  <strong>Author:</strong> <a href="https://yashsharma.ai">Yash Sharma</a><br>
  <a href="https://www.linkedin.com/in/yashsharmaa/">LinkedIn</a> |
  <a href="mailto:connect@yashsharma.ai">Email</a>
</p>
