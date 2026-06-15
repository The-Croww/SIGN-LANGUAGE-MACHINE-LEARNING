"""Main entry point for ASL Sign Language Recognition Project."""
import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from src.download_dataset import download_dataset
from src.dataset import create_data_loaders
from src.model import build_model
from src.train import train_model
from src.evaluate import evaluate_and_report, evaluate_model


def load_config(path: str) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    import random, numpy as np
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    print(f"[Config] Random seed: {seed}")


def main():
    parser = argparse.ArgumentParser(description="ASL Sign Language Pipeline")
    parser.add_argument("--mode", type=str, required=True,
                        choices=["download", "train", "evaluate", "predict", "full"])
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--dataset", type=str, default="ayuraj/asl-dataset")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--model", type=str)
    parser.add_argument("--image", type=str)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    config = load_config(args.config) if os.path.exists(args.config) else {}
    set_seed(config.get('seed', 42))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"\n[System] Device: {device}\n")

    # === DOWNLOAD ===
    if args.mode == "download":
        download_dataset(args.dataset, args.data_dir)
        return

    # === TRAIN ===
    if args.mode == "train":
        print("=== TRAINING ===")
        train_loader, val_loader, test_loader, class_to_idx = create_data_loaders(
            args.data_dir, config['data']['image_size'], config['train']['batch_size'],
            num_workers=config['data']['num_workers'], pin_memory=config['data']['pin_memory'])

        model = build_model(config['model']['name'], config['model']['num_classes'], config['model']['pretrained'])
        model = model.to(device)
        print(f"[Model] Parameters: {model.get_parameter_count():,}")

        best_path = train_model(model, train_loader, val_loader, config['train'], device,
                                config['paths']['model_save_dir'], class_to_idx, config['paths']['log_dir'])

        criterion = nn.CrossEntropyLoss()
        test_loss, test_acc, test_f1, _ = evaluate_model(model, test_loader, criterion, device)
        print(f"\nTest Accuracy: {test_acc:.2f}% | Test F1: {test_f1:.4f}")
        return

    # === EVALUATE ===
    if args.mode == "evaluate":
        print("=== EVALUATING ===")
        checkpoint = torch.load(args.model, map_location=device, weights_only=False)

        model = build_model(config['model']['name'], config['model']['num_classes'], pretrained=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)

        _, _, test_loader, class_to_idx = create_data_loaders(
            args.data_dir, config['data']['image_size'], config['train']['batch_size'],
            num_workers=config['data']['num_workers'], pin_memory=config['data']['pin_memory'])

        idx_to_class = {v: k for k, v in class_to_idx.items()}
        evaluate_and_report(model, test_loader, device, idx_to_class)
        return

    # === PREDICT ===
    if args.mode == "predict":
        print("=== PREDICTING ===")
        checkpoint = torch.load(args.model, map_location=device, weights_only=False)

        model = build_model(config['model']['name'], config['model']['num_classes'], pretrained=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()

        class_to_idx = checkpoint.get('class_to_idx', {})
        idx_to_class = {v: k for k, v in class_to_idx.items()}

        from src.predict import predict_single_image
        class_name, conf = predict_single_image(model, args.image, device, idx_to_class, config['data']['image_size'])
        print(f"\nPredicted: {class_name} | Confidence: {conf * 100:.1f}%")
        return

    # === FULL ===
    if args.mode == "full":
        print("=== FULL PIPELINE ===")
        print("\n[1/4] Downloading dataset...")
        download_dataset(args.dataset, args.data_dir)
        print("\n[2/4] Training model...")
        train_loader, val_loader, test_loader, class_to_idx = create_data_loaders(
            args.data_dir, config['data']['image_size'], config['train']['batch_size'],
            num_workers=config['data']['num_workers'], pin_memory=config['data']['pin_memory'])
        model = build_model(config['model']['name'], config['model']['num_classes'], config['model']['pretrained']).to(device)
        best_path = train_model(model, train_loader, val_loader, config['train'], device,
                                config['paths']['model_save_dir'], class_to_idx, config['paths']['log_dir'])
        print("\n[3/4] Evaluating...")
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        idx_to_class = {v: k for k, v in class_to_idx.items()}
        results = evaluate_and_report(model, test_loader, device, idx_to_class)
        print(f"\n[4/4] Done! Accuracy: {results['test_accuracy']:.2f}% | F1: {results['test_f1']:.4f}")
        return


if __name__ == "__main__":
    main()