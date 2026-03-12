import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        
        # Hooks (use full backward hook to capture gradients reliably)
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        # grad_output is a tuple; take the first element (dL/dActivations)
        self.gradients = grad_output[0]

    def __call__(self, x, class_idx=None):
        # Forward pass
        self.gradients = None  # reset before each call
        output = self.model(x)
        if class_idx is None:
            class_idx = torch.argmax(output)
        
        # Backward pass
        self.model.zero_grad()
        target = output[0, class_idx]
        target.backward()

        if self.gradients is None:
            raise RuntimeError("Gradients were not captured. Check target_layer selection.")
        
        # Generate CAM
        gradients = self.gradients.cpu().data.numpy()[0]
        activations = self.activations.cpu().data.numpy()[0]
        
        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        
        for i, w in enumerate(weights):
            cam += w * activations[i]
            
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (224, 224))
        cam = cam - np.min(cam)
        cam = cam / (np.max(cam) + 1e-8)  # Add epsilon to avoid division by zero
        return cam

def show_heatmap(img_tensor, cam, save_path="heatmap.png"):
    # [cite: 616] Visualization using Heatmap
    img = img_tensor.permute(1, 2, 0).cpu().numpy()
    img = np.uint8(255 * img)
    
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    superimposed = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
    
    plt.figure(figsize=(5, 5))
    plt.imshow(superimposed)
    plt.axis('off')
    plt.savefig(save_path)
    plt.close()