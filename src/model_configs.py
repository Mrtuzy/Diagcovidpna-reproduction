"""
Model configurations for Table 5 and Table 6 experiments.
Defines different architectures and hyperparameters for each model variant.
"""

MODEL_CONFIGS = {
    # Table 5 Models (base models with variations)
    "Model_1": {
        "base_model": "legacy_xception",
        "num_classes": 4,
        "classes": ['Covid-19', 'Normal', 'Bacterial_Pneumonia', 'Viral_Pneumonia'],
        "lr": 0.00003,
        "batch_size": 32,
        "epochs": 50,  # Reduced for 12-hour deadline
        "description": "4-class Xception baseline"
    },
    "Model_2": {
        "base_model": "legacy_xception",
        "num_classes": 4,
        "classes": ['Covid-19', 'Normal', 'Bacterial_Pneumonia', 'Viral_Pneumonia'],
        "lr": 0.00001,
        "batch_size": 32,
        "epochs": 50,
        "description": "4-class Xception with lower LR"
    },
    "Model_3": {
        "base_model": "legacy_xception",
        "num_classes": 4,
        "classes": ['Covid-19', 'Normal', 'Bacterial_Pneumonia', 'Viral_Pneumonia'],
        "lr": 0.00005,
        "batch_size": 32,
        "epochs": 50,
        "description": "4-class Xception with higher LR"
    },
    "Model_4": {
        "base_model": "legacy_xception",
        "num_classes": 4,
        "classes": ['Covid-19', 'Normal', 'Bacterial_Pneumonia', 'Viral_Pneumonia'],
        "lr": 0.00003,
        "batch_size": 32,
        "epochs": 50,
        "description": "4-class Xception with batch size 32"
    },
    "Model_5": {
        "base_model": "legacy_xception",
        "num_classes": 4,
        "classes": ['Covid-19', 'Normal', 'Bacterial_Pneumonia', 'Viral_Pneumonia'],
        "lr": 0.00003,
        "batch_size": 8,
        "epochs": 50,
        "description": "4-class Xception with batch size 8"
    },
    "Model_6": {
        "base_model": "inception_v3",
        "num_classes": 4,
        "classes": ['Covid-19', 'Normal', 'Bacterial_Pneumonia', 'Viral_Pneumonia'],
        "lr": 0.00003,
        "batch_size": 24,
        "epochs": 50,
        "description": "4-class Inception-v3"
    },
    "Model_7": {
        "base_model": "inception_resnet_v2",
        "num_classes": 4,
        "classes": ['Covid-19', 'Normal', 'Bacterial_Pneumonia', 'Viral_Pneumonia'],
        "lr": 0.00003,
        "batch_size": 16,
        "epochs": 50,
        "description": "4-class Inception-ResNet-v2"
    },
    
    # Table 6 Models (hybrid system components)
    "Model_8_3class": {
        "base_model": "legacy_xception",
        "num_classes": 3,
        "classes": ['Covid-19', 'Normal', 'Pneumonia'],
        "lr": 0.00003,
        "batch_size": 32,
        "epochs": 50,
        "description": "3-class classifier (Covid/Normal/Pneumonia)"
    },
    "Model_8_2class": {
        "base_model": "legacy_xception",
        "num_classes": 2,
        "classes": ['Bacterial_Pneumonia', 'Viral_Pneumonia'],
        "lr": 0.00003,
        "batch_size": 32,
        "epochs": 50,
        "description": "2-class classifier (Bacterial/Viral)"
    },
    "Model_9_3class": {
        "base_model": "legacy_xception",
        "num_classes": 3,
        "classes": ['Covid-19', 'Normal', 'Pneumonia'],
        "lr": 0.00001,
        "batch_size": 32,
        "epochs": 50,
        "description": "3-class classifier optimized"
    },
    "Model_9_2class": {
        "base_model": "legacy_xception",
        "num_classes": 2,
        "classes": ['Bacterial_Pneumonia', 'Viral_Pneumonia'],
        "lr": 0.00001,
        "batch_size": 32,
        "epochs": 50,
        "description": "2-class classifier optimized"
    },
    "Model_10_3class": {
        "base_model": "legacy_xception",
        "num_classes": 3,
        "classes": ['Covid-19', 'Normal', 'Pneumonia'],
        "lr": 0.00003,
        "batch_size": 32,
        "epochs": 50,
        "description": "Final 3-class classifier"
    },
    "Model_10_2class": {
        "base_model": "legacy_xception",
        "num_classes": 2,
        "classes": ['Bacterial_Pneumonia', 'Viral_Pneumonia'],
        "lr": 0.00003,
        "batch_size": 32,
        "epochs": 50,
        "description": "Final 2-class classifier"
    },
}
