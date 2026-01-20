"""
Basic usage example for Quantomaly.

This example demonstrates:
1. Creating synthetic smart grid phasor data
2. Training a QUPID model
3. Evaluating performance

Author: Yash Sharma
Email: connect@yashsharma.ai
"""

import torch
import numpy as np

from src.data.phasor import create_synthetic_phasor_data
from src.data.preprocessing import DataPreprocessor, train_test_split
from src.models.qupid import QUPID, QUPIDLite
from src.training.trainer import QUPIDTrainer
from src.training.metrics import compute_metrics
from src.data.ics_dataset import ICSDataset

from torch.utils.data import DataLoader


def main():
    """Run basic QUPID example."""
    print("=" * 60)
    print("Quantomaly: Basic Usage Example")
    print("=" * 60)

    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    # Generate synthetic smart grid data
    print("\n1. Generating synthetic phasor data...")
    n_samples = 500
    complex_data, labels = create_synthetic_phasor_data(
        n_samples=n_samples,
        n_pmus=4,
        noise_level=0.1,
        anomaly_ratio=0.2,
        random_state=42,
    )

    print(f"   - Data shape: {complex_data.shape}")
    print(f"   - Labels shape: {labels.shape}")
    print(f"   - Label distribution: {np.bincount(labels)}")

    # Preprocess data
    print("\n2. Preprocessing data...")
    preprocessor = DataPreprocessor(scaling='minmax', handle_complex='separate')
    complex_data = preprocessor.fit_transform(complex_data)

    # Split data
    train_data, test_data, train_labels, test_labels = train_test_split(
        complex_data,
        labels,
        test_size=0.3,
        random_state=42,
        stratify=True,
    )

    print(f"   - Train samples: {len(train_labels)}")
    print(f"   - Test samples: {len(test_labels)}")

    # Create data loaders
    train_dataset = ICSDataset(train_data, train_labels, use_complex=True)
    test_dataset = ICSDataset(test_data, test_labels, use_complex=True)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # Create QUPID model
    print("\n3. Creating QUPIDLite model...")
    model = QUPIDLite(
        n_features=48,  # 4 PMUs * 12 features
        n_qubits=4,
        n_layers=2,
        n_classes=6,
        hidden_dim=32,
    )
    print(f"   - Model parameters: {sum(p.numel() for p in model.parameters())}")

    # Train model
    print("\n4. Training model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"   - Device: {device}")

    trainer = QUPIDTrainer(
        model=model,
        optimizer="adam",
        lr=0.01,
        device=device,
    )

    tracker = trainer.train(
        train_loader=train_loader,
        val_loader=test_loader,
        n_epochs=50,
        early_stopping=10,
        verbose=True,
    )

    # Evaluate model
    print("\n5. Evaluating model...")
    metrics = trainer.evaluate(test_loader)

    print("\nTest Results:")
    print("-" * 40)
    print(metrics)

    # Make predictions on sample
    print("\n6. Sample predictions...")
    sample_batch, sample_labels = next(iter(test_loader))
    sample_batch = sample_batch.to(device)

    preds, proba = trainer.predict(sample_batch)

    print(f"   - Actual labels:    {sample_labels[:5].tolist()}")
    print(f"   - Predicted labels: {preds[:5].cpu().tolist()}")
    print(f"   - Max probability:  {proba.max(dim=-1).values[:5].cpu().tolist()}")

    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
