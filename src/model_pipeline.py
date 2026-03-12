"""
Modular training and evaluation pipeline for DiagCovidPNA models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
import os
import csv
import shutil
from tqdm import tqdm

from src.data_loader import CXRDataset
from src.model import DiagCovidPNA
from src.train_utils import train_one_epoch, validate, plot_history
from src.metrics import calculate_metrics, plot_confusion_matrix
from src.gradcam import GradCAM, show_heatmap


def train_model(config, model_name, data_dir, device, results_dir):
    """
    Train a single model based on configuration.
    
    Args:
        config: Dictionary containing model configuration
        model_name: Name identifier for the model
        data_dir: Path to dataset directory
        device: Torch device
        results_dir: Directory to save results
        
    Returns:
        Tuple of (best_accuracy, model_save_path)
    """
    print(f"\n{'='*80}")
    print(f"Training {model_name}: {config['description']}")
    print(f"{'='*80}")
    
    # Create model-specific directory
    model_dir = os.path.join(results_dir, model_name)
    os.makedirs(model_dir, exist_ok=True)
    
    # Load datasets
    train_ds = CXRDataset(os.path.join(data_dir, 'Train'), config['classes'], mode='train')
    train_loader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True, num_workers=0)
    
    val_ds = CXRDataset(os.path.join(data_dir, 'Valid'), config['classes'], mode='val')
    val_loader = DataLoader(val_ds, batch_size=config['batch_size'], shuffle=False, num_workers=0)
    
    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")
    
    # Initialize model
    model = DiagCovidPNA(
        num_classes=config['num_classes'],
        base_model_name=config['base_model']
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10)
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    history = {'train_acc': [], 'val_acc': [], 'train_loss': [], 'val_loss': []}
    best_acc = 0.0
    patience = 10  # Reduced for faster training
    patience_counter = 0
    
    for epoch in range(config['epochs']):
        print(f"\nEpoch [{epoch+1}/{config['epochs']}]")
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        v_loss, v_acc = validate(model, val_loader, criterion, device)
        
        scheduler.step(v_acc)
        
        history['train_acc'].append(t_acc)
        history['val_acc'].append(v_acc)
        history['train_loss'].append(t_loss)
        history['val_loss'].append(v_loss)
        
        status = "NEW BEST!" if v_acc > best_acc else ""
        print(f"   Train → Loss: {t_loss:.4f} | Acc: {t_acc:.2f}%")
        print(f"   Valid → Loss: {v_loss:.4f} | Acc: {v_acc:.2f}% {status}")
        
        # Save best model
        model_path = os.path.join(model_dir, f"{model_name}.pth")
        if v_acc > best_acc:
            best_acc = v_acc
            torch.save(model.state_dict(), model_path)
            print(f"   Model saved to {model_path}")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"   No improvement for {patience_counter}/{patience} epochs")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered!")
            break
    
    # Save training history plot
    history_path = os.path.join(model_dir, f"{model_name}_history.png")
    plot_history(history['train_acc'], history['val_acc'],
                 history['train_loss'], history['val_loss'],
                 filename=history_path)
    
    print(f"\n{model_name} training completed. Best Accuracy: {best_acc:.2f}%")
    print(f"History plot: {history_path}")
    
    return best_acc, model_path


def evaluate_4class_model(model_path, config, data_dir, device):
    """Evaluate a 4-class model on test set."""
    test_ds = CXRDataset(os.path.join(data_dir, 'Test'), 
                         ['Covid-19', 'Normal', 'Bacterial_Pneumonia', 'Viral_Pneumonia'], 
                         mode='test')
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    
    model = DiagCovidPNA(num_classes=4, base_model_name=config['base_model']).to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    y_true, y_pred = [], []
    
    with torch.no_grad():
        for img, label in tqdm(test_loader, desc="Evaluating", leave=False):
            img = img.to(device)
            out = model(img)
            pred = torch.argmax(out, dim=1).item()
            y_true.append(label.item())
            y_pred.append(pred)
    
    # Calculate metrics using macro average
    report_dict = classification_report(
        y_true, y_pred,
        target_names=['Covid', 'Normal', 'Bacterial', 'Viral'],
        digits=4,
        output_dict=True,
        zero_division=0
    )
    
    macro = report_dict.get('macro avg', {})
    accuracy = float(report_dict.get('accuracy', 0.0))
    precision = float(macro.get('precision', 0.0))
    recall = float(macro.get('recall', 0.0))
    f1 = float(macro.get('f1-score', 0.0))
    
    return accuracy, precision, recall, f1


def evaluate_hybrid_system(model3_path, model2_path, config3, config2, data_dir, device, results_dir):
    """Evaluate hybrid system (Model 8, 9, or 10)."""
    test_ds = CXRDataset(os.path.join(data_dir, 'Test'),
                         ['Covid-19', 'Normal', 'Bacterial_Pneumonia', 'Viral_Pneumonia'],
                         mode='test')
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    
    # Load models
    model3 = DiagCovidPNA(num_classes=3, base_model_name=config3['base_model']).to(device)
    model3.load_state_dict(torch.load(model3_path))
    model3.eval()
    
    model2 = DiagCovidPNA(num_classes=2, base_model_name=config2['base_model']).to(device)
    model2.load_state_dict(torch.load(model2_path))
    model2.eval()
    
    y_true, y_pred = [], []
    
    with torch.no_grad():
        for img, label in tqdm(test_loader, desc="Hybrid Testing", leave=False):
            img = img.to(device)
            true_label = label.item()
            
            # Step 1: 3-class prediction
            out3 = model3(img)
            pred3 = torch.argmax(out3, dim=1).item()
            
            if pred3 == 0:  # Covid
                final_pred = 0
            elif pred3 == 1:  # Normal
                final_pred = 1
            else:  # Pneumonia - use 2-class model
                out2 = model2(img)
                pred2 = torch.argmax(out2, dim=1).item()
                final_pred = 2 if pred2 == 0 else 3  # Bacterial or Viral
            
            y_true.append(true_label)
            y_pred.append(final_pred)
    
    # Calculate metrics
    report_dict = classification_report(
        y_true, y_pred,
        target_names=['Covid', 'Normal', 'Bacterial', 'Viral'],
        digits=4,
        output_dict=True,
        zero_division=0
    )
    
    macro = report_dict.get('macro avg', {})
    accuracy = float(report_dict.get('accuracy', 0.0))
    precision = float(macro.get('precision', 0.0))
    recall = float(macro.get('recall', 0.0))
    f1 = float(macro.get('f1-score', 0.0))
    
    return accuracy, precision, recall, f1, y_true, y_pred, model3, model2, test_ds
