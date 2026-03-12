import os
import cv2
import torch
import numpy as np
import random
from torch.utils.data import Dataset
import glob

class CXRDataset(Dataset):
    def __init__(self, root_dir, classes, mode='train', img_size=224):
        """
        root_dir: Path to 'dataset/Train', 'dataset/Test', or 'dataset/Valid'
        classes: List of target classes.
        img_size: Default 224x224 for Xception pretrained model
        """
        self.files = []
        self.labels = []
        self.mode = mode
        self.img_size = img_size
        
        # Mapping classes to indices
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

        for cls_name in classes:
            target_folders = []
            
            # --- LOGIC UPDATE FOR YOUR FOLDER NAMES ---
            # If the class is "Pneumonia" (for 3-class model), we combine Bacterial and Viral.
            # Folder names match your screenshot exactly (Spaces, Case sensitivity).
            if cls_name == 'Pneumonia':
                target_folders.append(os.path.join(root_dir, 'Bacterial Pneumonia'))
                target_folders.append(os.path.join(root_dir, 'Viral Pneumonia'))
            
            # For 2-class model, we use exact names: 'Bacterial Pneumonia', 'Viral Pneumonia'
            elif cls_name == 'Bacterial_Pneumonia': # Code identifier
                target_folders.append(os.path.join(root_dir, 'Bacterial Pneumonia')) # Real Folder
            
            elif cls_name == 'Viral_Pneumonia': # Code identifier
                target_folders.append(os.path.join(root_dir, 'Viral Pneumonia')) # Real Folder
            
            else:
                # Normal, Covid-19
                target_folders.append(os.path.join(root_dir, cls_name))
            
            for folder in target_folders:
                # Find images
                for ext in ['*.png', '*.jpg', '*.jpeg', '*.JPG', '*.png']:
                    found = glob.glob(os.path.join(folder, ext))
                    self.files.extend(found)
                    self.labels.extend([self.class_to_idx[cls_name]] * len(found))

        print(f"[{mode.upper()}] Loaded {len(self.files)} images from {root_dir}")

    def augment(self, img):
        # Augmentation (Zoom, Contrast, Shift)
        # 1. Random Contrast (1.0 - 1.5)
        if random.random() > 0.5:
            alpha = random.uniform(1.0, 1.5)
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=0)

        # 2. Zoom (0.0 - 0.15)
        if random.random() > 0.5:
            h, w = img.shape[:2]
            factor = random.uniform(0.0, 0.15)
            new_h, new_w = int(h*(1+factor)), int(w*(1+factor))
            img = cv2.resize(img, (new_w, new_h))
            # Center Crop
            y = (new_h - h) // 2
            x = (new_w - w) // 2
            img = img[y:y+h, x:x+w]

        # 3. Translation (10%)
        if random.random() > 0.5:
            h, w = img.shape[:2]
            shift_x = int(w * 0.10)
            shift_y = int(h * 0.10)
            tx = random.randint(-shift_x, shift_x)
            ty = random.randint(-shift_y, shift_y)
            M = np.float32([[1, 0, tx], [0, 1, ty]])
            img = cv2.warpAffine(img, M, (w, h))
            
        return img

    def __getitem__(self, idx):
        path = self.files[idx]
        img = cv2.imread(path)
        
        if img is None:
            img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))

        if self.mode == 'train':
            img = self.augment(img)

        # Normalize to [0, 1]
        img = img.astype('float32') / 255.0
        img = np.transpose(img, (2, 0, 1))
        
        # Apply ImageNet normalization (required for pretrained Xception)
        # [cite: Paper requires ImageNet normalization for transfer learning]
        mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
        img = (img - mean) / std
        
        return torch.tensor(img, dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.long)
    
    def __len__(self):
        return len(self.files)