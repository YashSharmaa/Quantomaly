"""
Full QUPID training example with comparison to baselines.

This example demonstrates:
1. Training QUPID model
2. Training baseline models for comparison
3. Comparing performance metrics

Author: Yash Sharma
Email: connect@yashsharma.ai
"""

import torch
import numpy as np
from torch.utils.data import DataLoader

from src.data.phasor import create_synthetic_phasor_data
from src.data.preprocessing import DataPreprocessor, train_test_split
from src.data.ics_dataset import ICSDataset
from src.models.qupid import QUPID, QUPIDLite
from src.models.baselines.mlp import MLP
from src.models.baselines.ft_transformer import FTTransformer
from src.training.trainer import QUPIDTrainer
from src.training.metrics import MetricsResult


def train_and_evaluate(
    model,
    model_name: str,
    train_loader: DataLoader,
    test_loader: DataLoader,
    n_epochs: int = 100,
    device: torch.device = None,
) -> MetricsResult:
    """Train a model and return test metrics."""
    print(f"\n{'='*50}")
    print(f"Training {model_name}")
    print(f"{'='*50}")

    trainer = QUPIDTrainer(
        model=model,
        optimizer="adam",
        lr=0.01,
        device=device,
    )

    trainer.train(
        train_loader=train_loader,
        val_loader=test_loader,
        n_epochs=n_epochs,
        early_stopping=15,
        verbose=True,
    )

    metrics = trainer.evaluate(test_loader)
    print(f"\n{model_name} Results:")
    print(metrics)

    return metrics


def main():
    """Run QUPID training with baseline comparison."""
    print("=" * 60)
    print("Quantomaly: QUPID Training Example")
    print("=" * 60)

    # Configuration
    n_samples = 1000
    n_features = 48  # 4 PMUs * 12 features
    n_classes = 6
    batch_size = 64
    n_epochs = 100

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    # Set random seed
    torch.manual_seed(42)
    np.random.seed(42)

    # Generate data
    print("\nGenerating synthetic smart grid data...")
    complex_data, labels = create_synthetic_phasor_data(
        n_samples=n_samples,
        n_pmus=4,
        noise_level=0.1,
        anomaly_ratio=0.3,
        random_state=42,
    )

    # Preprocess
    preprocessor = DataPreprocessor(scaling='minmax', handle_complex='separate')
    complex_data = preprocessor.fit_transform(complex_data)

    # Split
    train_data, test_data, train_labels, test_labels = train_test_split(
        complex_data, labels, test_size=0.3, random_state=42, stratify=True
    )

    # Create data loaders (real-valued for baselines)
    real_train_data = np.concatenate([train_data.real, train_data.imag], axis=-1)
    real_test_data = np.concatenate([test_data.real, test_data.imag], axis=-1)
    real_n_features = n_features * 2

    # Complex data loaders for QUPID
    complex_train_dataset = ICSDataset(train_data, train_labels, use_complex=True)
    complex_test_dataset = ICSDataset(test_data, test_labels, use_complex=True)
    complex_train_loader = DataLoader(complex_train_dataset, batch_size=batch_size, shuffle=True)
    complex_test_loader = DataLoader(complex_test_dataset, batch_size=batch_size, shuffle=False)

    # Real data loaders for baselines
    real_train_dataset = ICSDataset(real_train_data, train_labels, use_complex=False)
    real_test_dataset = ICSDataset(real_test_data, test_labels, use_complex=False)
    real_train_loader = DataLoader(real_train_dataset, batch_size=batch_size, shuffle=True)
    real_test_loader = DataLoader(real_test_dataset, batch_size=batch_size, shuffle=False)

    print(f"\nData shapes:")
    print(f"  - Complex train: {train_data.shape}")
    print(f"  - Real train: {real_train_data.shape}")
    print(f"  - Classes: {n_classes}")
    print(f"  - Train samples: {len(train_labels)}")
    print(f"  - Test samples: {len(test_labels)}")

    # Store results
    results = {}

    # 1. Train QUPIDLite (faster for demo)
    qupid_lite = QUPIDLite(
        n_features=n_features,
        n_qubits=4,
        n_layers=2,
        n_classes=n_classes,
        hidden_dim=32,
    )
    results['QUPIDLite'] = train_and_evaluate(
        qupid_lite, "QUPIDLite",
        complex_train_loader, complex_test_loader,
        n_epochs=n_epochs, device=device
    )

    # 2. Train MLP baseline
    mlp = MLP(
        n_features=real_n_features,
        n_classes=n_classes,
        hidden_dims=[100],
        dropout=0.1,
    )
    results['MLP'] = train_and_evaluate(
        mlp, "MLP",
        real_train_loader, real_test_loader,
        n_epochs=n_epochs, device=device
    )

    # 3. Train FTTransformer baseline
    ft_transformer = FTTransformer(
        n_features=real_n_features,
        n_classes=n_classes,
        d_token=32,
        n_blocks=2,
        n_heads=2,
        dropout=0.1,
    )
    results['FTTransformer'] = train_and_evaluate(
        ft_transformer, "FTTransformer",
        real_train_loader, real_test_loader,
        n_epochs=n_epochs, device=device
    )

    # Summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"\n{'Model':<20} {'Accuracy':<10} {'F1-Score':<10} {'ROC-AUC':<10} {'MCC':<10}")
    print("-" * 60)

    for name, metrics in results.items():
        print(f"{name:<20} {metrics.accuracy:.4f}     {metrics.f1_score:.4f}     "
              f"{metrics.roc_auc:.4f}     {metrics.mcc:.4f}")

    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
