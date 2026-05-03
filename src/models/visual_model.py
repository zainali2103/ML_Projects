import torch
import torch.nn as nn
from torchvision import models

def get_visual_model(num_classes=6, pretrained=True):
    """
    ResNet-18 classifier. Default num_classes=6 matches RWS road_condition codes 1–6.
    """
    # 1. Load the pre-trained ResNet-18 model
    # We use 'DEFAULT' weights which are the best available pre-trained weights
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    
    # 2. Freeze the early layers (optional but recommended for small datasets)
    # for param in model.parameters():
    #     param.requires_grad = False
        
    # 3. Replace the final fully connected layer
    # ResNet's original fc layer has 1000 outputs (for ImageNet). 
    # We change it to num_classes (6 = RWS road_condition codes 1–6).
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    
    return model

if __name__ == "__main__":
    model = get_visual_model(num_classes=6)
    print("Model architecture created successfully.")
    print(model)
