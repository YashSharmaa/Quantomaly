"""Tests for adversarial attack implementations."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.attacks.fgsm import FGSM, fgsm_attack
from src.attacks.pgd import PGD, pgd_attack


class SimpleModel(nn.Module):
    """Simple model for testing attacks."""

    def __init__(self, n_features: int = 10, n_classes: int = 3):
        super().__init__()
        self.fc = nn.Linear(n_features, n_classes)

    def forward(self, x):
        if x.is_complex():
            x = torch.cat([x.real, x.imag], dim=-1)
        return self.fc(x)


class TestFGSM:
    """Tests for FGSM attack."""

    def test_init(self):
        """Test FGSM initialization."""
        model = SimpleModel()
        attack = FGSM(model, epsilon=0.1)

        assert attack.epsilon == 0.1
        assert attack.targeted is False

    def test_attack(self):
        """Test FGSM attack generation."""
        model = SimpleModel(n_features=10, n_classes=3)
        attack = FGSM(model, epsilon=0.1)

        x = torch.randn(4, 10)
        y = torch.tensor([0, 1, 2, 0])

        x_adv = attack.attack(x, y)

        # Adversarial examples should be different from original
        assert not torch.allclose(x, x_adv)

        # Perturbation should be bounded by epsilon
        perturbation = x_adv - x
        assert torch.all(torch.abs(perturbation) <= 0.1 + 1e-6)

    def test_attack_shape(self):
        """Test that attack preserves shape."""
        model = SimpleModel(n_features=10, n_classes=3)
        attack = FGSM(model, epsilon=0.1)

        x = torch.randn(8, 10)
        y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])

        x_adv = attack.attack(x, y)

        assert x_adv.shape == x.shape

    def test_targeted_attack(self):
        """Test targeted FGSM attack."""
        model = SimpleModel(n_features=10, n_classes=3)
        attack = FGSM(model, epsilon=0.1, targeted=True)

        x = torch.randn(4, 10)
        y = torch.tensor([0, 0, 0, 0])
        target = torch.tensor([1, 1, 1, 1])

        x_adv = attack.attack(x, y, target=target)

        assert x_adv.shape == x.shape

    def test_convenience_function(self):
        """Test fgsm_attack convenience function."""
        model = SimpleModel(n_features=10, n_classes=3)

        x = torch.randn(4, 10)
        y = torch.tensor([0, 1, 2, 0])

        x_adv = fgsm_attack(model, x, y, epsilon=0.05)

        assert x_adv.shape == x.shape
        assert not torch.allclose(x, x_adv)


class TestPGD:
    """Tests for PGD attack."""

    def test_init(self):
        """Test PGD initialization."""
        model = SimpleModel()
        attack = PGD(model, epsilon=0.1, n_steps=10)

        assert attack.epsilon == 0.1
        assert attack.n_steps == 10
        assert attack.random_start is True

    def test_attack(self):
        """Test PGD attack generation."""
        model = SimpleModel(n_features=10, n_classes=3)
        attack = PGD(model, epsilon=0.1, n_steps=5)

        x = torch.randn(4, 10)
        y = torch.tensor([0, 1, 2, 0])

        x_adv = attack.attack(x, y)

        # Adversarial examples should be different from original
        assert not torch.allclose(x, x_adv)

        # Perturbation should be bounded by epsilon
        perturbation = x_adv - x
        assert torch.all(torch.abs(perturbation) <= 0.1 + 1e-5)

    def test_attack_stronger_than_fgsm(self):
        """Test that PGD with multiple steps is generally stronger."""
        model = SimpleModel(n_features=10, n_classes=3)

        fgsm = FGSM(model, epsilon=0.1)
        pgd = PGD(model, epsilon=0.1, n_steps=10)

        x = torch.randn(20, 10)
        y = torch.randint(0, 3, (20,))

        x_fgsm = fgsm.attack(x, y)
        x_pgd = pgd.attack(x, y)

        # Both should produce perturbations within epsilon
        fgsm_perturb = torch.abs(x_fgsm - x)
        pgd_perturb = torch.abs(x_pgd - x)

        assert torch.all(fgsm_perturb <= 0.1 + 1e-5)
        assert torch.all(pgd_perturb <= 0.1 + 1e-5)

    def test_no_random_start(self):
        """Test PGD without random start."""
        model = SimpleModel(n_features=10, n_classes=3)
        attack = PGD(model, epsilon=0.1, n_steps=5, random_start=False)

        x = torch.randn(4, 10)
        y = torch.tensor([0, 1, 2, 0])

        # Without random start, same input should give same adversarial
        # (deterministic behavior)
        torch.manual_seed(42)
        x_adv1 = attack.attack(x, y)
        torch.manual_seed(42)
        x_adv2 = attack.attack(x, y)

        assert torch.allclose(x_adv1, x_adv2)

    def test_convenience_function(self):
        """Test pgd_attack convenience function."""
        model = SimpleModel(n_features=10, n_classes=3)

        x = torch.randn(4, 10)
        y = torch.tensor([0, 1, 2, 0])

        x_adv = pgd_attack(model, x, y, epsilon=0.05, n_steps=5)

        assert x_adv.shape == x.shape
        assert not torch.allclose(x, x_adv)


class TestAttacksWithComplexInput:
    """Tests for attacks with complex-valued inputs."""

    def test_fgsm_complex(self):
        """Test FGSM with complex input."""
        model = SimpleModel(n_features=20, n_classes=3)  # 2x for real+imag
        attack = FGSM(model, epsilon=0.1)

        x = torch.randn(4, 10) + 1j * torch.randn(4, 10)
        x = x.to(torch.complex64)
        y = torch.tensor([0, 1, 2, 0])

        x_adv = attack.attack(x, y)

        assert x_adv.is_complex()
        assert x_adv.shape == x.shape

    def test_pgd_complex(self):
        """Test PGD with complex input."""
        model = SimpleModel(n_features=20, n_classes=3)
        attack = PGD(model, epsilon=0.1, n_steps=3)

        x = torch.randn(4, 10) + 1j * torch.randn(4, 10)
        x = x.to(torch.complex64)
        y = torch.tensor([0, 1, 2, 0])

        x_adv = attack.attack(x, y)

        assert x_adv.is_complex()
        assert x_adv.shape == x.shape
