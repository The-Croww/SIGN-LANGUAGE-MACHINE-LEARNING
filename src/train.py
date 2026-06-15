"""Training loop for ASL sign language model."""
import os
import time
import yaml
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .evaluate import evaluate_model


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = "min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        improved = score < (self.best_score - self.min_delta) if self.mode == "min" else score > (self.best_score + self.min_delta)
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        return False


def create_scheduler(optimizer, config: dict):
    name = config.get("name", "step")
    if name == "step":
        return optim.lr_scheduler.StepLR(optimizer, step_size=config.get("step_size", 10), gamma=config.get("gamma", 0.1))
    elif name == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.get("T_max", 50))
    elif name == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=config.get("factor", 0.1), patience=config.get("patience", 5))
    return None


def train_one_epoch(model: nn.Module, train_loader, criterion: nn.Module,
                    optimizer: optim.Optimizer, device: torch.device, epoch: int) -> float:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")
    for batch_idx, (images, labels) in enumerate(pbar):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        pbar.set_postfix({'loss': f"{running_loss / (batch_idx + 1):.4f}", 'acc': f"{100. * correct / total:.2f}%"})

    return running_loss / len(train_loader), 100. * correct / total


def train_model(model: nn.Module, train_loader, val_loader, config: dict,
                device: torch.device, save_dir: str, class_to_idx: dict, log_dir: str = "logs") -> str:

    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'], weight_decay=config.get('weight_decay', 1e-4))
    scheduler = create_scheduler(optimizer, config.get('scheduler', {}))
    early_stopping = EarlyStopping(
        patience=config.get('early_stopping', {}).get('patience', 10),
        min_delta=config.get('early_stopping', {}).get('min_delta', 0.001)
    )

    best_val_loss = float('inf')
    best_model_path = ""

    print(f"\n{'='*60}")
    print(f"Starting training for {config['epochs']} epochs | Device: {device}")
    print(f"{'='*60}\n")

    for epoch in range(1, config['epochs'] + 1):
        epoch_start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        val_loss, val_acc, val_f1, _ = evaluate_model(model, val_loader, criterion, device)

        if scheduler and not isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step()

        epoch_time = time.time() - epoch_start
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('Accuracy/val', val_acc, epoch)
        writer.add_scalar('F1/val', val_f1, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)

        print(f"Epoch {epoch}/{config['epochs']} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
              f"Val F1: {val_f1:.4f} | Time: {epoch_time:.1f}s")

        ckpt_path = os.path.join(save_dir, f"checkpoint_epoch_{epoch}.pt")
        torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss, 'val_loss': val_loss,
                    'val_acc': val_acc, 'class_to_idx': class_to_idx}, ckpt_path)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = os.path.join(save_dir, "best_model.pt")
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_loss': val_loss, 'val_acc': val_acc, 'val_f1': val_f1,
                        'class_to_idx': class_to_idx}, best_model_path)
            print(f"  Best model saved!")

        if early_stopping(val_loss):
            print(f"\nEarly stopping at epoch {epoch}")
            break

    writer.close()
    print(f"\nTraining complete! Best model: {best_model_path}")
    return best_model_path