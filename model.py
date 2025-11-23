import torch
import torch.nn as nn
from torchvision import models
from segmentation_models_pytorch import Unet

class CropSegmentationModel(nn.Module):
    def __init__(self, num_classes=6):
        super(CropSegmentationModel, self).__init__()

        # Usar U-Net con ResNet34 como encoder
        self.model = Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes
        )

    def forward(self, x):
        return self.model(x)

class BiomassEstimator(nn.Module):
    def __init__(self):
        super(BiomassEstimator, self).__init__()

        # Modelo de regresión para estimar biomasa
        self.features = models.resnet50(pretrained=True)
        self.features.fc = nn.Identity()  # Remover la capa final

        self.regressor = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1)  # Salida: estimación de biomasa
        )

    def forward(self, x):
        features = self.features(x)
        return self.regressor(features)

# Función para crear modelo de segmentación
def create_segmentation_model(num_classes=6):
    model = CropSegmentationModel(num_classes)
    return model

# Función para crear estimador de biomasa
def create_biomass_estimator():
    model = BiomassEstimator()
    return model

# Función para guardar modelo
def save_model(model, path):
    torch.save(model.state_dict(), path)

# Función para cargar modelo
def load_model(model_class, path, **kwargs):
    model = model_class(**kwargs)
    model.load_state_dict(torch.load(path))
    model.eval()
    return model