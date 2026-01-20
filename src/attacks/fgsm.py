"""
Fast Gradient Sign Method (FGSM) adversarial attack.

Generates adversarial examples by adding perturbations based on
the sign of the gradient of the loss with respect to the input.

Reference: Goodfellow et al., "Explaining and Harnessing Adversarial Examples" (2015)

Author: Yash Sharma
Email: connect@yashsharma.ai
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn


class FGSM:
    """Fast Gradient Sign Method adversarial attack.

    Generates adversarial examples using:
        x_adv = x + epsilon * sign(grad_x(L(x, y)))

    where L is the loss function and epsilon is the perturbation bound.
    """

    def __init__(
        self,
        model: nn.Module,
        epsilon: float = 0.1,
        loss_fn: Optional[nn.Module] = None,
        targeted: bool = False,
    ):
        """Initialize FGSM attack.

        Args:
            model: Target model to attack
            epsilon: Maximum perturbation magnitude (L-infinity bound)
            loss_fn: Loss function (default: CrossEntropyLoss)
            targeted: If True, minimize loss for target class
        """
        self.model = model
        self.epsilon = epsilon
        self.loss_fn = loss_fn or nn.CrossEntropyLoss()
        self.targeted = targeted

    def attack(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Generate adversarial examples.

        Args:
            x: Input tensor of shape (batch_size, n_features)
            y: True labels of shape (batch_size,)
            target: Target labels for targeted attack (optional)

        Returns:
            Adversarial examples of shape (batch_size, n_features)
        """
        self.model.eval()

        # Clone and enable gradient
        x_adv = x.clone().detach().requires_grad_(True)

        # Handle complex inputs
        is_complex = x_adv.is_complex()
        if is_complex:
            # Convert to real for gradient computation
            x_real = torch.cat([x_adv.real, x_adv.imag], dim=-1)
            x_real = x_real.clone().detach().requires_grad_(True)

            # Forward pass
            outputs = self.model(x_real)
        else:
            # Forward pass
            outputs = self.model(x_adv)

        # Compute loss
        if self.targeted and target is not None:
            loss = self.loss_fn(outputs, target)
        else:
            loss = self.loss_fn(outputs, y)

        # Backward pass
        loss.backward()

        # Get gradient
        if is_complex:
            grad = x_real.grad.data
            # Split gradient back to complex
            n_features = x.shape[-1]
            grad_real = grad[:, :n_features]
            grad_imag = grad[:, n_features:]
            grad_complex = grad_real + 1j * grad_imag

            # FGSM perturbation for complex values
            # Use magnitude of gradient
            perturbation = self.epsilon * torch.sgn(grad_complex.real) + \
                          1j * self.epsilon * torch.sgn(grad_complex.imag)

            if self.targeted:
                x_adv = x - perturbation
            else:
                x_adv = x + perturbation
        else:
            # FGSM perturbation
            perturbation = self.epsilon * x_adv.grad.data.sign()

            if self.targeted:
                x_adv = x_adv - perturbation
            else:
                x_adv = x_adv + perturbation

        return x_adv.detach()

    def evaluate(
        self,
        dataloader: torch.utils.data.DataLoader,
        device: torch.device = None,
    ) -> Tuple[float, float]:
        """Evaluate model accuracy under FGSM attack.

        Args:
            dataloader: DataLoader with test data
            device: Device to run on

        Returns:
            Tuple of (clean_accuracy, adversarial_accuracy)
        """
        if device is None:
            device = next(self.model.parameters()).device

        self.model.eval()

        clean_correct = 0
        adv_correct = 0
        total = 0

        for x, y in dataloader:
            x, y = x.to(device), y.to(device)

            # Clean predictions
            with torch.no_grad():
                clean_preds = self.model(x).argmax(dim=-1)
                clean_correct += (clean_preds == y).sum().item()

            # Generate adversarial examples
            x_adv = self.attack(x, y)

            # Adversarial predictions
            with torch.no_grad():
                adv_preds = self.model(x_adv).argmax(dim=-1)
                adv_correct += (adv_preds == y).sum().item()

            total += y.size(0)

        clean_acc = clean_correct / total
        adv_acc = adv_correct / total

        return clean_acc, adv_acc


def fgsm_attack(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float = 0.1,
) -> torch.Tensor:
    """Convenience function for single FGSM attack.

    Args:
        model: Target model
        x: Input tensor
        y: True labels
        epsilon: Perturbation bound

    Returns:
        Adversarial examples
    """
    attack = FGSM(model, epsilon)
    return attack.attack(x, y)
