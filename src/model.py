"""Model architecture for ASL sign language recognition."""
import torch
import torch.nn as nn
from torchvision import models


class ASLClassifier(nn.Module):
    """ASL Sign Language Classifier using transfer learning."""

    def __init__(self, model_name: str = "mobilenet_v2", num_classes: int = 36, pretrained: bool = True):
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes

        if model_name == "mobilenet_v2":
            self.backbone = models.mobilenet_v2(
                weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None
            )
            in_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(in_features, num_classes)
            )

        elif model_name == "resnet18":
            self.backbone = models.resnet18(
                weights=models.ResNet18_Weights.DEFAULT if pretrained else None
            )
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, num_classes))

        elif model_name == "resnet34":
            self.backbone = models.resnet34(
                weights=models.ResNet34_Weights.DEFAULT if pretrained else None
            )
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, num_classes))

        elif model_name == "efficientnet_b0":
            self.backbone = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            )
            in_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(in_features, num_classes)
            )
        else:
            raise ValueError(f"Unknown model: {model_name}")

        print(f"[Model] {model_name} loaded with {num_classes} output classes")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        if hasattr(self.backbone, 'classifier'):
            for param in self.backbone.classifier.parameters():
                param.requires_grad = True
        print("[Model] Backbone frozen, classifier unfrozen")

    def unfreeze_all(self):
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("[Model] All layers unfrozen")


def build_model(model_name: str, num_classes: int, pretrained: bool) -> ASLClassifier:
    return ASLClassifier(model_name=model_name, num_classes=num_classes, pretrained=pretrained)