import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch
from torch.utils.data import Dataset, DataLoader

class DroneCropDataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Cargar imagen
        image = cv2.imread(self.image_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Cargar máscara
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)

        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']

        return image, mask

# Transformaciones de aumento de datos
train_transform = A.Compose([
    A.Resize(256, 256),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Rotate(limit=30, p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])

val_transform = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])

# Función para crear dataset simulado
def create_simulated_dataset(data_dir, num_samples=100):
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(os.path.join(data_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(data_dir, 'masks'), exist_ok=True)

    for i in range(num_samples):
        # Crear imagen simulada (256x256 RGB)
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)

        # Crear máscara simulada con clases aleatorias
        mask = np.random.randint(0, 6, (256, 256), dtype=np.uint8)

        # Guardar imagen y máscara
        image_path = os.path.join(data_dir, 'images', f'image_{i:03d}.png')
        mask_path = os.path.join(data_dir, 'masks', f'mask_{i:03d}.png')

        cv2.imwrite(image_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        cv2.imwrite(mask_path, mask)

    print(f"Dataset simulado creado con {num_samples} muestras en {data_dir}")

# Función para dividir dataset
def split_dataset(data_dir, test_size=0.2, val_size=0.1):
    image_dir = os.path.join(data_dir, 'images')
    mask_dir = os.path.join(data_dir, 'masks')

    image_files = sorted([os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith('.png')])
    mask_files = sorted([os.path.join(mask_dir, f) for f in os.listdir(mask_dir) if f.endswith('.png')])

    # Dividir en train y test
    train_images, test_images, train_masks, test_masks = train_test_split(
        image_files, mask_files, test_size=test_size, random_state=42
    )

    # Dividir train en train y val
    train_images, val_images, train_masks, val_masks = train_test_split(
        train_images, train_masks, test_size=val_size/(1-test_size), random_state=42
    )

    return (train_images, train_masks), (val_images, val_masks), (test_images, test_masks)

# Función para crear DataLoaders
def create_dataloaders(data_dir, batch_size=8):
    (train_images, train_masks), (val_images, val_masks), (test_images, test_masks) = split_dataset(data_dir)

    train_dataset = DroneCropDataset(train_images, train_masks, transform=train_transform)
    val_dataset = DroneCropDataset(val_images, val_masks, transform=val_transform)
    test_dataset = DroneCropDataset(test_images, test_masks, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    # Crear dataset simulado
    data_dir = "data"
    create_simulated_dataset(data_dir, num_samples=50)

    # Crear DataLoaders
    train_loader, val_loader, test_loader = create_dataloaders(data_dir)
    print(f"Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}, Test: {len(test_loader.dataset)}")