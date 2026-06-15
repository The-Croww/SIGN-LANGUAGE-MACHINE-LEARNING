"""Inference script — predict sign language on new images."""
import os
import argparse
from pathlib import Path

import torch
from PIL import Image
import matplotlib.pyplot as plt

from .dataset import ASLTransforms
from .model import build_model


def load_trained_model(model_path: str, model_name: str, num_classes: int, device: torch.device):
    checkpoint = torch.load(model_path, map_location=device)
    model = build_model(model_name, num_classes, pretrained=False)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    print(f"[Predict] Model loaded from: {model_path}")
    return model, checkpoint.get('class_to_idx', {})


def predict_single_image(model: torch.nn.Module, image_path: str, device: torch.device,
                         idx_to_class: dict, image_size: int = 224):
    transform = ASLTransforms.get_val_transforms(image_size)
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = probabilities.max(1)

    class_name = idx_to_class.get(predicted.item(), str(predicted.item()))
    return class_name, confidence.item()


def batch_predict(model: torch.nn.Module, image_dir: str, device: torch.device,
                  idx_to_class: dict, image_size: int = 224):
    image_dir = Path(image_dir)
    image_paths = [p for p in image_dir.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp')]
    print(f"[Batch] Found {len(image_paths)} images in {image_dir}")
    results = []

    for img_path in image_paths:
        class_name, conf = predict_single_image(model, str(img_path), device, idx_to_class, image_size)
        print(f"  {img_path.name} -> {class_name} ({conf * 100:.1f}%)")
        results.append((str(img_path), class_name, conf))

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict ASL sign language from images")
    parser.add_argument("--model", type=str, required=True, help="Path to trained model (.pt)")
    parser.add_argument("--image", type=str, help="Path to single image")
    parser.add_argument("--folder", type=str, help="Path to folder of images")
    parser.add_argument("--model-name", type=str, default="mobilenet_v2")
    parser.add_argument("--num-classes", type=int, default=36)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, class_to_idx = load_trained_model(args.model, args.model_name, args.num_classes, device)
    idx_to_class = {v: k for k, v in class_to_idx.items()} if class_to_idx else {}

    if args.image:
        class_name, conf = predict_single_image(model, args.image, device, idx_to_class, args.image_size)
        print(f"\nPredicted: {class_name} | Confidence: {conf * 100:.1f}%")
        image = Image.open(args.image).convert('RGB')
        plt.figure(figsize=(6, 6))
        plt.imshow(image)
        plt.title(f"Prediction: {class_name} ({conf * 100:.1f}%)", fontsize=16)
        plt.axis('off')
        plt.show()
    elif args.folder:
        batch_predict(model, args.folder, device, idx_to_class, args.image_size)
    else:
        print("Please provide --image or --folder argument")