import matplotlib.pyplot as plt
import numpy as np
import itertools
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

def calculate_metrics(y_true, y_pred):
    """
    Calculate metrics according to Equations 1-4 in the paper.
    Weighted average is used because class counts may be imbalanced.
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    return acc, prec, rec, f1

def plot_confusion_matrix(y_true, y_pred, classes, save_path, normalize=True, title='Confusion Matrix', cmap=plt.cm.Oranges):
    """
    Plot Confusion Matrix similar to Figures 10 and 12 in the paper.
    Displays both numerical values and ratios.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    else:
        cm_norm = cm

    plt.figure(figsize=(8, 8))
    plt.imshow(cm_norm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    # Write numbers inside the matrix
    fmt = '.2f' if normalize else 'd'
    thresh = cm_norm.max() / 2.
    
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        # Write both actual count and ratio in the cell (Paper style)
        count = cm[i, j]
        ratio = cm_norm[i, j]
        
        text_label = f"{ratio:.2f}\n({count})"
        
        plt.text(j, i, text_label,
                 horizontalalignment="center",
                 verticalalignment="center",
                 color="white" if cm_norm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(save_path)
    plt.close()
    print(f"Confusion Matrix saved to {save_path}")