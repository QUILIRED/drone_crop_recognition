import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from model import create_segmentation_model
from data_preparation import create_dataloaders, create_simulated_dataset

# Configuración
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
num_epochs = 10
batch_size = 8
learning_rate = 1e-4
num_classes = 6

# Función de pérdida para segmentación
def dice_loss(pred, target, smooth=1.):
    pred = torch.sigmoid(pred)
    pred = pred.view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    return 1 - (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)

def combined_loss(pred, target):
    ce_loss = nn.CrossEntropyLoss()(pred, target)
    dice = dice_loss(pred, target)
    return ce_loss + dice

# Función de entrenamiento
def train_model(model, train_loader, val_loader, num_epochs, save_path):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    best_val_loss = float('inf')

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for images, masks in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}'):
            images = images.to(device)
            masks = masks.to(device).long()

            optimizer.zero_grad()
            outputs = model(images)
            loss = combined_loss(outputs, masks)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validación
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device).long()

                outputs = model(images)
                loss = combined_loss(outputs, masks)
                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')

        # Guardar mejor modelo
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            print(f'Modelo guardado en {save_path}')

        scheduler.step()

    return model

# Función para evaluar modelo
def evaluate_model(model, test_loader):
    model.eval()
    model.to(device)

    total_correct = 0
    total_pixels = 0

    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            total_correct += (predictions == masks).sum().item()
            total_pixels += masks.numel()

    accuracy = total_correct / total_pixels
    print(f'Accuracy en test: {accuracy:.4f}')
    return accuracy

if __name__ == "__main__":
    # Crear dataset simulado
    data_dir = "data"
    create_simulated_dataset(data_dir, num_samples=100)

    # Crear DataLoaders
    train_loader, val_loader, test_loader = create_dataloaders(data_dir, batch_size=batch_size)

    # Crear modelo
    model = create_segmentation_model(num_classes=num_classes)

    # Entrenar modelo
    save_path = "best_model.pth"
    trained_model = train_model(model, train_loader, val_loader, num_epochs, save_path)

    # Evaluar modelo
    evaluate_model(trained_model, test_loader)