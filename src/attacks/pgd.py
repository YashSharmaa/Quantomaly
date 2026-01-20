"""
Projected Gradient Descent (PGD) adversarial attack.

An iterative adversarial attack that applies multiple gradient steps
and projects the perturbation back to the allowed epsilon-ball.

Reference: Madry et al., "Towards Deep Learning Models Resistant to
            Adversarial Attacks" (2018)

Author: Yash Sharma
Email: connect@yashsharma.ai
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class PGD:
    """Projected Gradient Descent adversarial attack.

    Iteratively applies gradient-based perturbations:
        x_t+1 = Proj(x_t + alpha * sign(grad_x(L(x_t, y))))

    where Proj projects back to the epsilon-ball around the original input.
    """

    def __init__(
        self,
        model: nn.Module,
        epsilon: float = 0.1,
        alpha: float = None,
        n_steps: int = 10,
        loss_fn: Optional[nn.Module] = None,
        targeted: bool = False,
        random_start: bool = True,
    ):
        """Initialize PGD attack.

        Args:
            model: Target model to attack
            epsilon: Maximum perturbation magnitude (L-infinity bound)
            alpha: Step size (default: epsilon / n_steps * 2)
            n_steps: Number of attack iterations
            loss_fn: Loss function (default: CrossEntropyLoss)
            targeted: If True, minimize loss for target class
            random_start: If True, start from random point in epsilon-ball
        """
        self.model = model
        self.epsilon = epsilon
        self.alpha = alpha if alpha is not None else epsilon / n_steps * 2
        self.n_steps = n_steps
        self.loss_fn = loss_fn or nn.CrossEntropyLoss()
        self.targeted = targeted
        self.random_start = random_start

    def attack(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Generate adversarial examples using PGD.

        Args:
            x: Input tensor of shape (batch_size, n_features)
            y: True labels of shape (batch_size,)
            target: Target labels for targeted attack (optional)

        Returns:
            Adversarial examples of shape (batch_size, n_features)
        """
        self.model.eval()

        # Handle complex inputs
        is_complex = x.is_complex()

        # Initialize adversarial example
        if self.random_start:
            if is_complex:
                # Random start for complex values
                delta_real = torch.empty_like(x.real).uniform_(-self.epsilon, self.epsilon)
                delta_imag = torch.empty_like(x.imag).uniform_(-self.epsilon, self.epsilon)
                x_adv = x + delta_real + 1j * delta_imag
            else:
                delta = torch.empty_like(x).uniform_(-self.epsilon, self.epsilon)
                x_adv = x + delta
        else:
            x_adv = x.clone()

        # Iterative attack
        for step in range(self.n_steps):
            x_adv = x_adv.clone().detach().requires_grad_(True)

            if is_complex:
                # Convert to real for gradient computation
                x_real = torch.cat([x_adv.real, x_adv.imag], dim=-1)
                x_real = x_real.clone().detach().requires_grad_(True)
                outputs = self.model(x_real)
            else:
                outputs = self.model(x_adv)

            # Compute loss
            if self.targeted and target is not None:
                loss = -self.loss_fn(outputs, target)  # Minimize for targeted
            else:
                loss = self.loss_fn(outputs, y)

            # Backward pass
            loss.backward()

            # Get gradient and update
            if is_complex:
                grad = x_real.grad.data
                n_features = x.shape[-1]
                grad_real = grad[:, :n_features]
                grad_imag = grad[:, n_features:]

                # Gradient step for complex values
                x_adv_real = x_adv.real + self.alpha * grad_real.sign()
                x_adv_imag = x_adv.imag + self.alpha * grad_imag.sign()

                # Project back to epsilon-ball
                delta_real = torch.clamp(x_adv_real - x.real, -self.epsilon, self.epsilon)
                delta_imag = torch.clamp(x_adv_imag - x.imag, -self.epsilon, self.epsilon)

                x_adv = (x.real + delta_real) + 1j * (x.imag + delta_imag)
            else:
                # Gradient step
                x_adv = x_adv + self.alpha * x_adv.grad.data.sign()

                # Project back to epsilon-ball
                delta = torch.clamp(x_adv - x, -self.epsilon, self.epsilon)
                x_adv = x + delta

        return x_adv.detach()

    def evaluate(
        self,
        dataloader: torch.utils.data.DataLoader,
        device: torch.device = None,
    ) -> Tuple[float, float]:
        """Evaluate model accuracy under PGD attack.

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


def pgd_attack(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float = 0.1,
    n_steps: int = 10,
) -> torch.Tensor:
    """Convenience function for single PGD attack.

    Args:
        model: Target model
        x: Input tensor
        y: True labels
        epsilon: Perturbation bound
        n_steps: Number of iterations

    Returns:
        Adversarial examples
    """
    attack = PGD(model, epsilon, n_steps=n_steps)
    return attack.attack(x, y)
