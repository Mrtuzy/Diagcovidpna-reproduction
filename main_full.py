"""
Main training script for all DiagCovidPNA models.
Trains all models sequentially and generates all required outputs.
"""

import torch
import os
import csv
import shutil
from sklearn.metrics import classification_report

from src.model_configs import MODEL_CONFIGS
from src.model_pipeline import train_model, evaluate_4class_model, evaluate_hybrid_system
from src.metrics import plot_confusion_matrix
from src.gradcam import GradCAM, show_heatmap

# Configuration
DATA_DIR = './Dataset'
RESULTS_DIR = './results'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def generate_heatmaps(model3, model2, test_ds, results_dir):
    """Generate Grad-CAM heatmaps (Figure 14)."""
    print("\n--- Generating Figure 14 Heatmaps (Grad-CAM) ---")
    
    found_classes = {}
    target_classes = [0, 1, 2, 3]
    class_names = ['Covid-19', 'Normal', 'Bacterial_Pneumonia', 'Viral_Pneumonia']
    
    # Get last conv layer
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
        print("Could not locate convolutional layer for Grad-CAM. Skipping heatmaps.")
        return
    
    cam3 = GradCAM(model3, target_layer_3)
    cam2 = GradCAM(model2, target_layer_2)
    
    idx = 0
    while len(found_classes) < 4 and idx < len(test_ds):
        img_tensor, label_tensor = test_ds[idx]
        label = label_tensor.item()
        
        if label in target_classes and label not in found_classes:
            found_classes[label] = img_tensor
            input_tensor = img_tensor.unsqueeze(0).to(DEVICE)
            
            if label == 0 or label == 1:
                target_idx = 0 if label == 0 else 1
                mask = cam3(input_tensor, class_idx=target_idx)
                save_name = os.path.join(results_dir, f"figure14_heatmap_{class_names[label]}.png")
                show_heatmap(img_tensor, mask, save_path=save_name)
            else:
                target_idx = 0 if label == 2 else 1
                mask = cam2(input_tensor, class_idx=target_idx)
                save_name = os.path.join(results_dir, f"figure14_heatmap_{class_names[label]}.png")
                show_heatmap(img_tensor, mask, save_path=save_name)
            
            print(f"Generated heatmap for {class_names[label]}")
        idx += 1


def main():
    print("\n" + "="*80)
    print(" "*25 + "DiagCovidPNA Training Pipeline")
    print(" "*20 + "Training All Models for Tables 5 & 6")
    print("="*80)
    print(f"Device: {DEVICE}")
    print(f"Results Directory: {RESULTS_DIR}")
    print("="*80 + "\n")
    
    # Create results directory
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Storage for results
    table5_results = []
    table6_results = []
    
    print("\n" + "="*80)
    print("PHASE 1: Training Table 5 Models (Models 1-7)")
    print("="*80)
    
    # Train Table 5 models (Models 1-7)
    for i in range(1, 8):
        model_key = f"Model_{i}"
        config = MODEL_CONFIGS[model_key]
        
        # Check if model already trained in results directory
        model_path = os.path.join(RESULTS_DIR, model_key, f"{model_key}.pth")
        if os.path.exists(model_path):
            print(f"\n{model_key} already exists in results, skipping training...")
        else:
            print(f"\nTraining {model_key}...")
            best_acc, model_path = train_model(config, model_key, DATA_DIR, DEVICE, RESULTS_DIR)
        
        # Evaluate
        print(f"\nEvaluating {model_key}...")
        acc, prec, rec, f1 = evaluate_4class_model(model_path, config, DATA_DIR, DEVICE)
        
        table5_results.append({
            'model': model_key,
            'accuracy': acc * 100,
            'precision': prec * 100,
            'recall': rec * 100,
            'f1': f1 * 100
        })
        
        print(f"   Accuracy: {acc*100:.2f}% | Precision: {prec*100:.2f}% | Recall: {rec*100:.2f}% | F1: {f1*100:.2f}%")
    
    # Save Table 5
    table5_path = os.path.join(RESULTS_DIR, "table5.csv")
    with open(table5_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Method', 'Accuracy (%)', 'F-measure (%)', 'Precision (%)', 'Recall (%)'])
        for result in table5_results:
            writer.writerow([
                result['model'],
                f"{result['accuracy']:.2f}",
                f"{result['f1']:.2f}",
                f"{result['precision']:.2f}",
                f"{result['recall']:.2f}"
            ])
    print(f"\nTable 5 saved to: {table5_path}")
    
    print("\n" + "="*80)
    print("PHASE 2: Training Table 6 Models (Models 8-10)")
    print("="*80)
    
    # Train and evaluate hybrid systems (Models 8, 9, 10)
    for model_num in [8, 9, 10]:
        print(f"\n{'='*80}")
        print(f"Training Model {model_num} (Hybrid System)")
        print(f"{'='*80}")
        
        # Train 3-class component
        model_3class_key = f"Model_{model_num}_3class"
        config_3class = MODEL_CONFIGS[model_3class_key]
        
        model3_path = os.path.join(RESULTS_DIR, model_3class_key, f"{model_3class_key}.pth")
        if os.path.exists(model3_path):
            print(f"\n{model_3class_key} already exists in results, skipping training...")
        else:
            print(f"\nTraining {model_3class_key}...")
            _, model3_path = train_model(config_3class, model_3class_key, DATA_DIR, DEVICE, RESULTS_DIR)
        
        # Copy history as Figure 11 for Model 10
        if model_num == 10:
            history_src = os.path.join(RESULTS_DIR, model_3class_key, f"{model_3class_key}_history.png")
            figure11_dst = os.path.join(RESULTS_DIR, "figure11.png")
            if os.path.exists(history_src):
                shutil.copy(history_src, figure11_dst)
                print(f"Figure 11 (3-class training curves) saved to: {figure11_dst}")
        
        # Train 2-class component
        model_2class_key = f"Model_{model_num}_2class"
        config_2class = MODEL_CONFIGS[model_2class_key]
        
        model2_path = os.path.join(RESULTS_DIR, model_2class_key, f"{model_2class_key}.pth")
        if os.path.exists(model2_path):
            print(f"\n{model_2class_key} already exists in results, skipping training...")
        else:
            print(f"\nTraining {model_2class_key}...")
            _, model2_path = train_model(config_2class, model_2class_key, DATA_DIR, DEVICE, RESULTS_DIR)
        
        # Copy history as Figure 13 for Model 10
        if model_num == 10:
            history_src = os.path.join(RESULTS_DIR, model_2class_key, f"{model_2class_key}_history.png")
            figure13_dst = os.path.join(RESULTS_DIR, "figure13.png")
            if os.path.exists(history_src):
                shutil.copy(history_src, figure13_dst)
                print(f"Figure 13 (2-class training curves) saved to: {figure13_dst}")
        
        # Evaluate hybrid system
        print(f"\nEvaluating Model {model_num} (Hybrid)...")
        acc, prec, rec, f1, y_true, y_pred, model3, model2, test_ds = evaluate_hybrid_system(
            model3_path, model2_path, config_3class, config_2class, DATA_DIR, DEVICE, RESULTS_DIR
        )
        
        table6_results.append({
            'model': f'Model {model_num}',
            'accuracy': acc * 100,
            'precision': prec * 100,
            'recall': rec * 100,
            'f1': f1 * 100
        })
        
        print(f"   Accuracy: {acc*100:.2f}% | Precision: {prec*100:.2f}% | Recall: {rec*100:.2f}% | F1: {f1*100:.2f}%")
        
        # Generate additional outputs for Model 10
        if model_num == 10:
            # Confusion Matrix
            cm_path = os.path.join(RESULTS_DIR, "confusion_matrix_model10.png")
            plot_confusion_matrix(
                y_true, y_pred,
                classes=['Covid', 'Normal', 'Bacterial', 'Viral'],
                save_path=cm_path,
                title="Model 10 Confusion Matrix"
            )
            print(f"Confusion Matrix saved to: {cm_path}")
            
            # Classification Report
            report_text = classification_report(
                y_true, y_pred,
                target_names=['Covid', 'Normal', 'Bacterial', 'Viral'],
                digits=4
            )
            report_path = os.path.join(RESULTS_DIR, "classification_report_model10.txt")
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write("Model 10 Classification Report\n")
                f.write("="*50 + "\n\n")
                f.write(report_text)
            print(f"Classification Report saved to: {report_path}")
            
            # Grad-CAM heatmaps (Figure 14)
            generate_heatmaps(model3, model2, test_ds, RESULTS_DIR)
    
    # Save Table 6
    table6_path = os.path.join(RESULTS_DIR, "table6.csv")
    with open(table6_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Method', 'Accuracy (%)', 'F-measure (%)', 'Precision (%)', 'Recall (%)'])
        for result in table6_results:
            writer.writerow([
                result['model'],
                f"{result['accuracy']:.2f}",
                f"{result['f1']:.2f}",
                f"{result['precision']:.2f}",
                f"{result['recall']:.2f}"
            ])
    print(f"\nTable 6 saved to: {table6_path}")
    
    print("\n" + "="*80)
    print(" "*20 + "ALL TRAINING AND EVALUATION COMPLETED!")
    print("="*80)
    print("\nGenerated Outputs:")
    print(f"  Table 5: {table5_path}")
    print(f"  Table 6: {table6_path}")
    print(f"  Figure 11: {os.path.join(RESULTS_DIR, 'figure11.png')}")
    print(f"  Figure 13: {os.path.join(RESULTS_DIR, 'figure13.png')}")
    print(f"  Figure 14: {RESULTS_DIR}/figure14_heatmap_*.png")
    print(f"  All models saved in: {RESULTS_DIR}/")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
