

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
import csv
import os
import numpy as np
import shutil
import cv2

# --- CUSTOM MODULES ---
# Ensure all your files (data_loader.py, model.py, etc.) are in the 'src' folder
from src.data_loader import CXRDataset
from src.model import DiagCovidPNA
from src.train_utils import train_one_epoch, validate, plot_history
from src.metrics import calculate_metrics, plot_confusion_matrix
from src.gradcam import GradCAM, show_heatmap

# --- CONFIGURATION ---
DATA_DIR = './dataset'
BATCH_SIZE = 16
LR = 0.00003
EPOCHS = 150
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FIGURE_ALIASES = {
    "3_Class_Model_history.png": "figure11.png",  # Train/Val curves (3-class)
    "2_Class_Model_history.png": "figure13.png",  # Train/Val curves (2-class)
}


def _extract_macro_metrics(report_dict):
    """Pick macro-avg precision/recall/f1 and accuracy from sklearn report."""
    macro = report_dict.get('macro avg', {})
    precision = float(macro.get('precision', 0.0))
    recall = float(macro.get('recall', 0.0))
    f1 = float(macro.get('f1-score', 0.0))
    accuracy = float(report_dict.get('accuracy', 0.0))
    return accuracy, precision, recall, f1

def run_training_phase(phase_name, classes, model_save_path):
    print(f"\n=== Starting Training Phase: {phase_name} ===")
    print(f"Target Classes: {classes}")
    
    # 1. LOAD DATASETS (Using the Folder Logic provided)
    # Train -> dataset/Train
    train_ds = CXRDataset(os.path.join(DATA_DIR, 'Train'), classes, mode='train')
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    
    # Valid -> dataset/Valid
    val_ds = CXRDataset(os.path.join(DATA_DIR, 'Valid'), classes, mode='val')
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    # 2. INITIALIZE MODEL
    print(f"Initializing {phase_name} model...")
    model = DiagCovidPNA(num_classes=len(classes)).to(DEVICE)
    print(f"Model loaded on: {DEVICE}")
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10)
    criterion = nn.CrossEntropyLoss()
    
    # 3. TRAINING LOOP
    print(f"\nStarting training for {EPOCHS} epochs...")
    print("=" * 80)
    history = {'train_acc': [], 'val_acc': [], 'train_loss': [], 'val_loss': []}
    best_acc = 0.0
    patience = 20  # Early stopping: stop if no improvement for 20 epochs
    patience_counter = 0
    
    for epoch in range(EPOCHS):
        print(f"\n Epoch [{epoch+1}/{EPOCHS}]")
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        v_loss, v_acc = validate(model, val_loader, criterion, DEVICE)
        
        # Update learning rate based on validation accuracy
        scheduler.step(v_acc)
        
        history['train_acc'].append(t_acc)
        history['val_acc'].append(v_acc)
        history['train_loss'].append(t_loss)
        history['val_loss'].append(v_loss)
        
        # Print with colors/emojis for better visibility
        status = " NEW BEST!" if v_acc > best_acc else ""
        print(f"   Train → Loss: {t_loss:.4f} | Acc: {t_acc:.2f}%")
        print(f"   Valid → Loss: {v_loss:.4f} | Acc: {v_acc:.2f}% {status}")
        
        # Save Best Model
        if v_acc > best_acc:
            best_acc = v_acc
            torch.save(model.state_dict(), model_save_path)
            print(f"    Model saved to {model_save_path}")
            patience_counter = 0  # Reset counter on improvement
        else:
            patience_counter += 1
            print(f"    No improvement for {patience_counter}/{patience} epochs")
            
        # Early stopping check
        if patience_counter >= patience:
            print(f"\n Early stopping triggered! No improvement for {patience} consecutive epochs.")
            print(f" Training stopped at Epoch {epoch+1}/{EPOCHS}")
            break
            
    print("\n" + "=" * 80)
    # Plot History (Figure 13) [cite: 33]
    history_path = f"models/{phase_name}_history.png"
    plot_history(history['train_acc'], history['val_acc'], 
                 history['train_loss'], history['val_loss'], 
                 filename=history_path)

    # Copy to figure alias if needed (Figures 11,13)
    alias_name = FIGURE_ALIASES.get(os.path.basename(history_path))
    if alias_name:
        try:
            shutil.copyfile(history_path, os.path.join("models", alias_name))
            print(f" Saved alias figure: models/{alias_name}")
        except OSError as err:
            print(f" Warning: could not copy alias figure {alias_name}: {err}")

    print(f" Phase {phase_name} completed. Best Accuracy: {best_acc:.2f}%")
    print(f" Training history plot saved to {history_path}\n")

def generate_figure14_heatmaps(model3, model2, test_ds):
    """
    Generates Grad-CAM heatmaps for one example of each class[cite: 1127].
    Uses Model 3 for Covid/Normal and Model 2 for Pneumonia types.
    """
    print("\n--- Generating Figure 14 Heatmaps (Grad-CAM) ---")
    
    # We want to find one image for each true class: 0:Covid, 1:Normal, 2:Bacterial, 3:Viral
    found_classes = {}
    target_classes = [0, 1, 2, 3]
    class_names = ['Covid-19', 'Normal', 'Bacterial_Pneumonia', 'Viral_Pneumonia']
    
    # Prepare GradCAM for both models
    # Target Layer: Last Convolutional Layer of Xception
    # In timm xception, the last convolutional block is typically 'conv_head'
    # If errors occur, uncomment the model prints below to identify exact layer names
    # print("Model 3 structure:", model3)
    # print("Model 2 structure:", model2)
    
    # Get the last convolutional layer (robust lookup)
    def find_last_conv(module):
        last_conv = None
        for name, m in module.named_modules():
            if isinstance(m, torch.nn.Conv2d):
                last_conv = m
        return last_conv

    target_layer_3 = getattr(model3.base_model, "conv_head", None)
    if target_layer_3 is None:
        target_layer_3 = find_last_conv(model3.base_model)
    target_layer_2 = getattr(model2.base_model, "conv_head", None)
    if target_layer_2 is None:
        target_layer_2 = find_last_conv(model2.base_model)
    if target_layer_3 is None or target_layer_2 is None:
        raise RuntimeError("Could not locate a convolutional layer for Grad-CAM.")
    
    cam3 = GradCAM(model3, target_layer_3)
    cam2 = GradCAM(model2, target_layer_2)
    
    idx = 0
    while len(found_classes) < 4 and idx < len(test_ds):
        img_tensor, label_tensor = test_ds[idx]
        label = label_tensor.item()
        
        if label in target_classes and label not in found_classes:
            found_classes[label] = img_tensor
            
            # Decide which model to use for visualization
            input_tensor = img_tensor.unsqueeze(0).to(DEVICE)
            
            if label == 0 or label == 1:
                # Use 3-Class Model for Covid or Normal
                # Model 3 classes: 0:Covid, 1:Normal, 2:Pneumonia
                # We target the specific class index in Model 3
                target_idx = 0 if label == 0 else 1
                mask = cam3(input_tensor, class_idx=target_idx)
                save_name = f"models/heatmap_{class_names[label]}.png"
                show_heatmap(img_tensor, mask, save_path=save_name)
                
            else:
                # Use 2-Class Model for Bacterial (2) or Viral (3)
                # Model 2 classes: 0:Bacterial, 1:Viral
                # Map global label to model 2 local label
                target_idx = 0 if label == 2 else 1 
                mask = cam2(input_tensor, class_idx=target_idx)
                save_name = f"models/heatmap_{class_names[label]}.png"
                show_heatmap(img_tensor, mask, save_path=save_name)
                
            print(f"Generated heatmap for {class_names[label]}")
            
        idx += 1

def hybrid_evaluation():
    print("\n" + "=" * 80)
    print(" HYBRID SYSTEM EVALUATION (Model 10)")
    print("=" * 80)
    
    # 1. Load Test Data
    all_classes = ['Covid-19', 'Normal', 'Bacterial_Pneumonia', 'Viral_Pneumonia']
    print("\n Loading test dataset...")
    test_ds = CXRDataset(os.path.join(DATA_DIR, 'Test'), all_classes, mode='test')
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)
    
    print(f" Total Test Images: {len(test_ds)}")
    
    # 2. Load Models
    print("\n Loading trained models...")
    model3 = DiagCovidPNA(num_classes=3).to(DEVICE)
    model3.load_state_dict(torch.load("models/model_3class.pth"))
    model3.eval()
    print("  ✓ 3-Class Model loaded (Covid/Normal/Pneumonia)")
    
    model2 = DiagCovidPNA(num_classes=2).to(DEVICE)
    model2.load_state_dict(torch.load("models/model_2class.pth"))
    model2.eval()
    print("  ✓ 2-Class Model loaded (Bacterial/Viral)")
    
    y_true = []
    y_pred = []
    
    print("\n Running hybrid inference on test set...")
    print("=" * 80)
    
    from tqdm import tqdm
    with torch.no_grad():
        for img, label in tqdm(test_loader, desc="Testing", unit="img"):
            img = img.to(DEVICE)
            true_label = label.item() 
            
            # --- STEP 1: Classifier A (3-Class) ---
            out3 = model3(img)
            pred3 = torch.argmax(out3, dim=1).item()
            # Mapping: 0:Covid, 1:Normal, 2:Pneumonia
            
            final_pred = -1
            
            if pred3 == 0: 
                final_pred = 0 # Covid
            elif pred3 == 1: 
                final_pred = 1 # Normal
            elif pred3 == 2: 
                # --- STEP 2: Classifier B (2-Class) ---
                out2 = model2(img)
                pred2 = torch.argmax(out2, dim=1).item()
                # Mapping: 0:Bacterial, 1:Viral
                
                if pred2 == 0:
                    final_pred = 2 # Bacterial
                else:
                    final_pred = 3 # Viral
            
            y_true.append(true_label)
            y_pred.append(final_pred)

    # 3. Metrics & Tables [cite: 33, 1008]
    acc, prec, rec, f1 = calculate_metrics(y_true, y_pred)
    # Persist metrics and reports alongside console output
    os.makedirs("models", exist_ok=True)
    metrics_log_path = "models/hybrid_metrics.txt"
    table_csv_path = "models/hybrid_classification_report.csv"
    table5_path = "models/table5_models.csv"   # aggregate table for individual models (Table 5)
    table6_path = "models/table6_hybrid.csv"   # aggregate table for hybrid system (Table 6)
    with open(metrics_log_path, "w", encoding="utf-8") as f:
        f.write("HYBRID DIAGCOVIDPNA RESULTS (Table 6)\n")
        f.write(f"Accuracy:  {acc:.4f}\n")
        f.write(f"Precision: {prec:.4f}\n")
        f.write(f"Recall:    {rec:.4f}\n")
        f.write(f"F-Measure: {f1:.4f}\n")
        f.write("\nClassification Report (text)\n")
    print(f"\nMetrics log written to: {metrics_log_path}")
    
    print(f"\n" + "="*40)
    print("HYBRID DIAGCOVIDPNA RESULTS (Table 6)")
    print("="*40)
    print(f"Accuracy:  {acc:.4f} (Paper ~97.5%)")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F-Measure: {f1:.4f}")
    print("-" * 40)
    with open(metrics_log_path, "a", encoding="utf-8") as f:
        f.write(f"\n{'='*40}\n")
        f.write("HYBRID DIAGCOVIDPNA RESULTS (Table 6)\n")
        f.write(f"Accuracy:  {acc:.4f} (Paper ~97.5%)\n")
        f.write(f"Precision: {prec:.4f}\n")
        f.write(f"Recall:    {rec:.4f}\n")
        f.write(f"F-Measure: {f1:.4f}\n")
        f.write("-" * 40 + "\n")
    
    print("\nDetailed Report:")
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=['Covid', 'Normal', 'Bacterial', 'Viral'],
        digits=4,
    )
    print(report_text)
    # Append text report to log
    with open(metrics_log_path, "a", encoding="utf-8") as f:
        f.write(report_text)
        f.write("\n")
    # Save tabular report separately as CSV
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=['Covid', 'Normal', 'Bacterial', 'Viral'],
        digits=4,
        output_dict=True,
    )
    with open(table_csv_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["class", "precision", "recall", "f1-score", "support"])
        for label, scores in report_dict.items():
            if isinstance(scores, dict):
                writer.writerow([
                    label,
                    f"{scores.get('precision', 0):.4f}",
                    f"{scores.get('recall', 0):.4f}",
                    f"{scores.get('f1-score', 0):.4f}",
                    int(scores.get('support', 0)),
                ])
            else:
                writer.writerow([label, scores, "", "", ""])
    print(f"Classification report table saved to: {table_csv_path}")

    # Evaluate individual models for Table 5 (our own runs)
    m3_acc, m3_prec, m3_rec, m3_f1 = evaluate_model3_on_test(test_ds, model3)
    m2_acc, m2_prec, m2_rec, m2_f1 = evaluate_model2_on_test(test_ds, model2)

    # Persist Table 5 (own results)
    table5_headers = ["method", "accuracy", "f_measure", "precision", "recall"]
    table5_rows = [
        ["Model 3 (3-class)", f"{m3_acc:.4f}", f"{m3_f1:.4f}", f"{m3_prec:.4f}", f"{m3_rec:.4f}"],
        ["Model 2 (2-class)", f"{m2_acc:.4f}", f"{m2_f1:.4f}", f"{m2_prec:.4f}", f"{m2_rec:.4f}"],
    ]
    with open(table5_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(table5_headers)
        writer.writerows(table5_rows)
    print(f"Table 5 (own results) saved to: {table5_path}")

    # Persist Table 6 (hybrid) metrics (own run)
    table6_headers = ["method", "accuracy", "f_measure", "precision", "recall"]
    table6_row = ["Model 10 (Hybrid)", f"{acc:.4f}", f"{f1:.4f}", f"{prec:.4f}", f"{rec:.4f}"]
    with open(table6_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(table6_headers)
        writer.writerow(table6_row)
    print(f"Table 6 (own results) saved to: {table6_path}")
    
    # 4. Confusion Matrix [cite: 714]
    cm_path = "models/hybrid_confusion_matrix.png"
    plot_confusion_matrix(
        y_true, y_pred, 
        classes=['Covid', 'Normal', 'Bacterial', 'Viral'], 
        save_path=cm_path,
        title="Hybrid Confusion Matrix"
    )
    print(f"Confusion Matrix saved to: {cm_path}")
    
    # 5. Generate Heatmaps (Figure 14)
    generate_figure14_heatmaps(model3, model2, test_ds)


def evaluate_model3_on_test(test_ds, model3):
    """Evaluate 3-class model on full test set (Covid, Normal, Pneumonia=any pneumonia)."""
    y_true, y_pred = [], []
    loader = DataLoader(test_ds, batch_size=1, shuffle=False)
    with torch.no_grad():
        for img, label in loader:
            img = img.to(DEVICE)
            out = model3(img)
            pred = torch.argmax(out, dim=1).item()

            # Map 4-class ground truth to 3-class scheme
            lbl = label.item()
            mapped_true = 0 if lbl == 0 else 1 if lbl == 1 else 2
            y_true.append(mapped_true)
            y_pred.append(pred)

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=['Covid', 'Normal', 'Pneumonia'],
        digits=4,
        output_dict=True,
        zero_division=0,
    )
    acc, prec, rec, f1 = _extract_macro_metrics(report_dict)
    return acc, prec, rec, f1


def evaluate_model2_on_test(test_ds, model2):
    """Evaluate 2-class model on pneumonia-only subset (Bacterial vs Viral)."""
    y_true, y_pred = [], []
    loader = DataLoader(test_ds, batch_size=1, shuffle=False)
    with torch.no_grad():
        for img, label in loader:
            lbl = label.item()
            if lbl not in (2, 3):
                continue  # only pneumonia cases
            img = img.to(DEVICE)
            out = model2(img)
            pred = torch.argmax(out, dim=1).item()
            mapped_true = 0 if lbl == 2 else 1  # 0=Bacterial,1=Viral
            y_true.append(mapped_true)
            y_pred.append(pred)

    if not y_true:
        return 0.0, 0.0, 0.0, 0.0

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=['Bacterial', 'Viral'],
        digits=4,
        output_dict=True,
        zero_division=0,
    )
    acc, prec, rec, f1 = _extract_macro_metrics(report_dict)
    return acc, prec, rec, f1

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print(" " * 20 + " DiagCovidPNA System")
    print(" " * 10 + "COVID-19 & Pneumonia Classification from CXR Images")
    print("=" * 80)
    print(f" Date: {os.popen('date /t').read().strip()}")
    print(f" Device: {DEVICE}")
    print(f" Batch Size: {BATCH_SIZE} | Learning Rate: {LR} | Epochs: {EPOCHS}")
    print("=" * 80 + "\n")
    
    if not os.path.exists('models'):
        os.makedirs('models')
        print(" Created 'models' directory\n")

    # Output artifacts per phase
    model_3class_path = "models/model_3class.pth"
    model_2class_path = "models/model_2class.pth"
    phase3_outputs = [
        "models/hybrid_confusion_matrix.png",
        "models/heatmap_Covid-19.png",
        "models/heatmap_Normal.png",
        "models/heatmap_Bacterial_Pneumonia.png",
        "models/heatmap_Viral_Pneumonia.png",
    ]

    # PHASE 1: Train 3-Class Model (skip if artifact exists)
    if os.path.exists(model_3class_path):
        print(f"⏭  Skipping Phase 1: {model_3class_path} already exists (artifact ready).\n")
        src_hist = "models/3_Class_Model_history.png"
        alias = FIGURE_ALIASES.get(os.path.basename(src_hist))
        if alias and os.path.exists(src_hist):
            try:
                shutil.copyfile(src_hist, os.path.join("models", alias))
                print(f"   Ensured alias figure present: models/{alias}")
            except OSError as err:
                print(f"   Warning: could not refresh alias figure {alias}: {err}")
    else:
        run_training_phase(
            phase_name="3_Class_Model", 
            classes=['Covid-19', 'Normal', 'Pneumonia'], 
            model_save_path=model_3class_path
        )

    # PHASE 2: Train 2-Class Model (skip if artifact exists)
    if os.path.exists(model_2class_path):
        print(f"⏭  Skipping Phase 2: {model_2class_path} already exists (artifact ready).\n")
        src_hist = "models/2_Class_Model_history.png"
        alias = FIGURE_ALIASES.get(os.path.basename(src_hist))
        if alias and os.path.exists(src_hist):
            try:
                shutil.copyfile(src_hist, os.path.join("models", alias))
                print(f"   Ensured alias figure present: models/{alias}")
            except OSError as err:
                print(f"   Warning: could not refresh alias figure {alias}: {err}")
    else:
        run_training_phase(
            phase_name="2_Class_Model", 
            classes=['Bacterial_Pneumonia', 'Viral_Pneumonia'], 
            model_save_path=model_2class_path
        )

    # PHASE 3: Evaluate & Visualize (skip if all expected outputs exist)
    if all(os.path.exists(p) for p in phase3_outputs):
        print("⏭  Skipping Phase 3: all evaluation artifacts already exist.")
        for p in phase3_outputs:
            print(f"   ✓ {p}")
        print()
    else:
        hybrid_evaluation()
    
    print("\n" + "=" * 80)
    print(" " * 25 + " ALL PHASES COMPLETED! ")
    print("=" * 80)