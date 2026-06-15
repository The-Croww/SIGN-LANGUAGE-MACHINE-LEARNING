"""Evaluation pipeline for ASL sign language model."""
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix


def evaluate_model(model: nn.Module, data_loader, criterion: nn.Module, device: torch.device):
    model.eval()
    all_preds, all_labels, running_loss = [], [], 0.0

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds, all_labels = np.array(all_preds), np.array(all_labels)
    avg_loss = running_loss / len(data_loader)
    accuracy = 100. * accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted', zero_division=0)
    report = classification_report(all_labels, all_preds, zero_division=0)
    return avg_loss, accuracy, f1, report


def plot_confusion_matrix(model: nn.Module, data_loader, device: torch.device,
                          idx_to_class: dict, save_path: str = "confusion_matrix.png"):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            _, predicted = model(images).max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    num_classes = len(idx_to_class)
    class_names = [idx_to_class[i] for i in range(num_classes)]

    plt.figure(figsize=(max(12, num_classes * 0.6), max(10, num_classes * 0.5)))
    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, linewidths=0.5)
    plt.title("Confusion Matrix — ASL Sign Language Recognition", fontsize=14)
    plt.xlabel("Predicted", fontsize=12)
    plt.ylabel("True", fontsize=12)
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Evaluation] Confusion matrix saved to: {save_path}")


def evaluate_and_report(model: nn.Module, test_loader, device: torch.device,
                        idx_to_class: dict, save_dir: str = "."):
    criterion = nn.CrossEntropyLoss()
    loss, accuracy, f1, report = evaluate_model(model, test_loader, criterion, device)

    print("\n" + "=" * 60)
    print("TEST SET RESULTS")
    print("=" * 60)
    print(f"Loss: {loss:.4f} | Accuracy: {accuracy:.2f}% | F1: {f1:.4f}")
    print("\nClassification Report:")
    print(report)

    report_path = os.path.join(save_dir, "classification_report.txt")
    with open(report_path, 'w') as f:
        f.write(f"Test Loss: {loss:.4f}\nTest Accuracy: {accuracy:.2f}%\nTest F1: {f1:.4f}\n\n{report}")

    plot_confusion_matrix(model, test_loader, device, idx_to_class, os.path.join(save_dir, "confusion_matrix.png"))
    return {'test_loss': loss, 'test_accuracy': accuracy, 'test_f1': f1}