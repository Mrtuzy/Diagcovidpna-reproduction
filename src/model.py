import torch
import torch.nn as nn
import timm

class DiagCovidPNA(nn.Module):
    def __init__(self, num_classes, base_model_name='legacy_xception'):
        super(DiagCovidPNA, self).__init__()
        # [cite: 379] Base architecture: Xception pre-trained on ImageNet
        # Note: Using 'legacy_xception' as 'xception' is deprecated
        self.base_model = timm.create_model(base_model_name, pretrained=True)
        
        # Remove the original classification head
        self.base_model.reset_classifier(0) 

        # [cite: 628] Custom Classifier Architecture (Table 2)
        # Global Average Pooling is handled by 'reset_classifier(0)' logic in timm implicitly or we add it.
        # Timm's forward_features outputs (Batch, features_dim, H, W). We need pooling.
        
        # Get feature dimension dynamically
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            features = self.base_model.forward_features(dummy_input)
            feature_dim = features.shape[1]
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.classifier = nn.Sequential(
            # Layer 1
            nn.BatchNorm1d(feature_dim),
            nn.Dropout(0.5),
            nn.Linear(feature_dim, 1024),
            nn.ReLU(),
            
            # Layer 2
            nn.BatchNorm1d(1024),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(),
            
            # Layer 3
            nn.BatchNorm1d(512),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            
            # Output Layer
            nn.BatchNorm1d(256), # Table 2 has 4 Batch Norm layers
            nn.Dropout(0.5),     # Table 2 has 4 Dropout layers (before output)
            nn.Linear(256, num_classes) 
            # Softmax is included in CrossEntropyLoss during training
        )

    def forward(self, x):
        features = self.base_model.forward_features(x)
        pooled = self.global_pool(features)
        flattened = torch.flatten(pooled, 1)
        output = self.classifier(flattened)
        return output