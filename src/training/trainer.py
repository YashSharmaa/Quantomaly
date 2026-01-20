"""
Training pipeline for QUPID and baseline models.

Author: Yash Sharma
Email: connect@yashsharma.ai
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.training.metrics import compute_metrics, MetricsResult, MetricsTracker


class QUPIDTrainer:
    """Trainer for QUPID and other models.

    Supports:
    - Standard training with validation
    - Early stopping
    - Learning rate scheduling
    - Model checkpointing
    - Progress tracking
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: str = "adam",
        lr: float = 1e-2,
        weight_decay: float = 0.0,
        scheduler: Optional[str] = None,
        device: Optional[torch.device] = None,
    ):
        """Initialize trainer.

        Args:
            model: Model to train
            optimizer: Optimizer type ('adam', 'sgd')
            lr: Learning rate
            weight_decay: Weight decay for regularization
            scheduler: LR scheduler type ('cosine', 'step', None)
            device: Device to train on
        """
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay

        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        self.model.to(self.device)

        # Initialize optimizer
        if optimizer == "adam":
            self.optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer == "sgd":
            self.optimizer = SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer}")

        # Initialize scheduler
        self.scheduler_type = scheduler
        self.scheduler = None  # Will be set in train()

        # Loss function
        self.criterion = nn.CrossEntropyLoss()

        # Tracking
        self.tracker = MetricsTracker()

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        n_epochs: int = 200,
        early_stopping: int = 0,
        verbose: bool = True,
        checkpoint_path: Optional[Union[str, Path]] = None,
    ) -> MetricsTracker:
        """Train the model.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            n_epochs: Number of training epochs
            early_stopping: Patience for early stopping (0 to disable)
            verbose: Whether to show progress
            checkpoint_path: Path to save best model

        Returns:
            MetricsTracker with training history
        """
        # Initialize scheduler
        if self.scheduler_type == "cosine":
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=n_epochs)
        elif self.scheduler_type == "step":
            self.scheduler = StepLR(self.optimizer, step_size=50, gamma=0.5)

        # Training loop
        best_model_state = None
        patience_counter = 0

        epoch_iter = tqdm(range(n_epochs), desc="Training") if verbose else range(n_epochs)

        for epoch in epoch_iter:
            # Training phase
            train_loss = self._train_epoch(train_loader)

            # Validation phase
            val_loss = None
            val_metrics = None

            if val_loader is not None:
                val_loss, val_metrics = self._validate(val_loader)

            # Update tracker
            is_best = self.tracker.update(
                train_loss=train_loss,
                val_loss=val_loss,
                val_metrics=val_metrics,
            )

            # Save best model
            if is_best:
                best_model_state = {
                    k: v.cpu().clone() for k, v in self.model.state_dict().items()
                }
                patience_counter = 0
            else:
                patience_counter += 1

            # Update scheduler
            if self.scheduler is not None:
                self.scheduler.step()

            # Progress bar update
            if verbose:
                desc = f"Epoch {epoch+1}/{n_epochs} | Loss: {train_loss:.4f}"
                if val_metrics is not None:
                    desc += f" | Val Acc: {val_metrics.accuracy:.4f}"
                epoch_iter.set_description(desc)

            # Early stopping
            if early_stopping > 0 and patience_counter >= early_stopping:
                if verbose:
                    print(f"\nEarly stopping at epoch {epoch+1}")
                break

        # Restore best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        # Save checkpoint
        if checkpoint_path is not None and best_model_state is not None:
            torch.save({
                'model_state_dict': best_model_state,
                'optimizer_state_dict': self.optimizer.state_dict(),
                'best_epoch': self.tracker.best_epoch,
                'best_metric': self.tracker.best_val_metric,
            }, checkpoint_path)

        return self.tracker

    def _train_epoch(self, train_loader: DataLoader) -> float:
        """Run one training epoch.

        Args:
            train_loader: Training data loader

        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for x, y in train_loader:
            x, y = x.to(self.device), y.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(x)
            loss = self.criterion(outputs, y)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / n_batches

    def _validate(
        self,
        val_loader: DataLoader,
    ) -> Tuple[float, MetricsResult]:
        """Run validation.

        Args:
            val_loader: Validation data loader

        Returns:
            Tuple of (loss, metrics)
        """
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        all_preds = []
        all_labels = []
        all_proba = []

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(self.device), y.to(self.device)

                outputs = self.model(x)
                loss = self.criterion(outputs, y)

                total_loss += loss.item()
                n_batches += 1

                # Collect predictions
                proba = torch.softmax(outputs, dim=-1)
                preds = torch.argmax(outputs, dim=-1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
                all_proba.extend(proba.cpu().numpy())

        avg_loss = total_loss / n_batches
        metrics = compute_metrics(
            y_true=np.array(all_labels),
            y_pred=np.array(all_preds),
            y_proba=np.array(all_proba),
        )

        return avg_loss, metrics

    def evaluate(
        self,
        test_loader: DataLoader,
    ) -> MetricsResult:
        """Evaluate model on test data.

        Args:
            test_loader: Test data loader

        Returns:
            MetricsResult with evaluation metrics
        """
        _, metrics = self._validate(test_loader)
        return metrics

    def predict(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get predictions for input data.

        Args:
            x: Input tensor

        Returns:
            Tuple of (predicted_labels, probabilities)
        """
        self.model.eval()
        x = x.to(self.device)

        with torch.no_grad():
            outputs = self.model(x)
            proba = torch.softmax(outputs, dim=-1)
            preds = torch.argmax(outputs, dim=-1)

        return preds, proba


def train_model(
    model: nn.Module,
    train_data: torch.Tensor,
    train_labels: torch.Tensor,
    test_data: Optional[torch.Tensor] = None,
    test_labels: Optional[torch.Tensor] = None,
    batch_size: int = 128,
    n_epochs: int = 200,
    lr: float = 1e-2,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Tuple[nn.Module, MetricsResult]:
    """Convenience function to train a model.

    Args:
        model: Model to train
        train_data: Training features
        train_labels: Training labels
        test_data: Test features
        test_labels: Test labels
        batch_size: Batch size
        n_epochs: Number of epochs
        lr: Learning rate
        device: Device to train on
        verbose: Whether to show progress

    Returns:
        Tuple of (trained_model, test_metrics)
    """
    from src.data.ics_dataset import ICSDataset

    # Create datasets
    train_dataset = ICSDataset(train_data, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    test_loader = None
    if test_data is not None and test_labels is not None:
        test_dataset = ICSDataset(test_data, test_labels)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Train
    trainer = QUPIDTrainer(model, lr=lr, device=device)
    trainer.train(
        train_loader=train_loader,
        val_loader=test_loader,
        n_epochs=n_epochs,
        early_stopping=20,
        verbose=verbose,
    )

    # Evaluate
    if test_loader is not None:
        metrics = trainer.evaluate(test_loader)
    else:
        metrics = None

    return model, metrics
