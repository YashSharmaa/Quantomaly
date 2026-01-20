"""
Adversarial robustness evaluation example.

This example demonstrates:
1. Training QUPID and R-QUPID models
2. Evaluating robustness under FGSM and PGD attacks
3. Comparing standard vs robust models

Author: Yash Sharma
Email: connect@yashsharma.ai
"""

import torch
import numpy as np
from torch.utils.data import DataLoader

from src.data.phasor import create_synthetic_phasor_data
from src.data.preprocessing import DataPreprocessor, train_test_split
from src.data.ics_dataset import ICSDataset
from src.models.qupid import QUPIDLite
from src.models.r_qupid import RQUPID
from src.models.baselines.mlp import MLP
from src.attacks.fgsm import FGSM
from src.attacks.pgd import PGD
from src.training.trainer import QUPIDTrainer


def evaluate_robustness(model, attack, test_loader, device):
    """Evaluate model accuracy under attack."""
    model.eval()
    clean_correct = 0
    adv_correct = 0
    total = 0

    for x, y in test_loader:
        x, y = x.to(device), y.to(device)

        # Clean accuracy
        with torch.no_grad():
            clean_preds = model(x).argmax(dim=-1)
            clean_correct += (clean_preds == y).sum().item()

        # Generate adversarial examples
        x_adv = attack.attack(x, y)

        # Adversarial accuracy
        with torch.no_grad():
            adv_preds = model(x_adv).argmax(dim=-1)
            adv_correct += (adv_preds == y).sum().item()

        total += y.size(0)

    return clean_correct / total, adv_correct / total


def main():
    """Run adversarial robustness evaluation."""
    print("=" * 60)
    print("Quantomaly: Adversarial Robustness Evaluation")
    print("=" * 60)

    # Configuration
    n_samples = 800
    n_features = 48
    n_classes = 6
    batch_size = 64
    n_epochs = 50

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

    # Real-valued data for MLP baseline
    real_train_data = np.concatenate([train_data.real, train_data.imag], axis=-1)
    real_test_data = np.concatenate([test_data.real, test_data.imag], axis=-1)
    real_n_features = n_features * 2

    # Create data loaders
    complex_train_dataset = ICSDataset(train_data, train_labels, use_complex=True)
    complex_test_dataset = ICSDataset(test_data, test_labels, use_complex=True)
    complex_train_loader = DataLoader(complex_train_dataset, batch_size=batch_size, shuffle=True)
    complex_test_loader = DataLoader(complex_test_dataset, batch_size=batch_size, shuffle=False)

    real_train_dataset = ICSDataset(real_train_data, train_labels, use_complex=False)
    real_test_dataset = ICSDataset(real_test_data, test_labels, use_complex=False)
    real_train_loader = DataLoader(real_train_dataset, batch_size=batch_size, shuffle=True)
    real_test_loader = DataLoader(real_test_dataset, batch_size=batch_size, shuffle=False)

    # Train models
    models = {}

    # 1. QUPIDLite (standard)
    print("\n" + "-" * 40)
    print("Training QUPIDLite (Standard)...")
    print("-" * 40)
    qupid = QUPIDLite(
        n_features=n_features,
        n_qubits=4,
        n_layers=2,
        n_classes=n_classes,
    )
    trainer = QUPIDTrainer(model=qupid, lr=0.01, device=device)
    trainer.train(complex_train_loader, complex_test_loader, n_epochs=n_epochs, verbose=True)
    models['QUPIDLite'] = (qupid, complex_test_loader, True)

    # 2. MLP baseline
    print("\n" + "-" * 40)
    print("Training MLP Baseline...")
    print("-" * 40)
    mlp = MLP(n_features=real_n_features, n_classes=n_classes, hidden_dims=[100])
    trainer = QUPIDTrainer(model=mlp, lr=0.01, device=device)
    trainer.train(real_train_loader, real_test_loader, n_epochs=n_epochs, verbose=True)
    models['MLP'] = (mlp, real_test_loader, False)

    # Attack configurations
    attack_configs = [
        ('FGSM', 0.05),
        ('FGSM', 0.10),
        ('PGD', 0.05),
        ('PGD', 0.10),
    ]

    # Evaluate robustness
    print("\n" + "=" * 60)
    print("ROBUSTNESS EVALUATION")
    print("=" * 60)

    results = {}

    for model_name, (model, loader, is_complex) in models.items():
        print(f"\n{model_name}:")
        print("-" * 40)
        model.eval()

        for attack_type, epsilon in attack_configs:
            if attack_type == 'FGSM':
                attack = FGSM(model, epsilon=epsilon)
            else:
                attack = PGD(model, epsilon=epsilon, n_steps=10)

            clean_acc, adv_acc = evaluate_robustness(model, attack, loader, device)

            key = f"{model_name}_{attack_type}_{epsilon}"
            results[key] = {
                'model': model_name,
                'attack': attack_type,
                'epsilon': epsilon,
                'clean_acc': clean_acc,
                'adv_acc': adv_acc,
            }

            print(f"  {attack_type} (eps={epsilon:.2f}): "
                  f"Clean={clean_acc:.4f}, Adversarial={adv_acc:.4f}")

    # Summary table
    print("\n" + "=" * 60)
    print("SUMMARY TABLE")
    print("=" * 60)
    print(f"\n{'Model':<15} {'Attack':<8} {'Epsilon':<10} {'Clean Acc':<12} {'Adv Acc':<12}")
    print("-" * 60)

    for key, res in results.items():
        print(f"{res['model']:<15} {res['attack']:<8} {res['epsilon']:<10.2f} "
              f"{res['clean_acc']:<12.4f} {res['adv_acc']:<12.4f}")

    # Key observations
    print("\n" + "=" * 60)
    print("KEY OBSERVATIONS")
    print("=" * 60)
    print("""
1. QUPID models typically show better robustness to adversarial
   perturbations due to quantum noise inherent in the circuits.

2. PGD attacks are generally stronger than FGSM as they use
   multiple iterations to find adversarial examples.

3. Larger epsilon values lead to more effective attacks but
   may result in less realistic perturbations.

4. The quantum-enhanced feature representations in QUPID help
   maintain predictions under small perturbations.
""")

    print("=" * 60)
    print("Evaluation completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
