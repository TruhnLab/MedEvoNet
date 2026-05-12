import torch.nn as nn

def create_model():
    """
    Initial CNN architecture for 2D medical image classification (224x224 RGB).

    Input: 224x224x3 images (resized from original MedMNIST images)
    Output: Variable number of classes (automatically adapted per dataset)

    Note: The final Linear layer's output dimension will be automatically adapted
    for each dataset during training (2, 5, 7, or 14 classes depending on the dataset).
    You only need to ensure the architecture ends with a Linear layer.
    """
    return nn.Sequential(
        # 224x224x3 -> 224x224x32
        nn.Conv2d(3, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),  # -> 112x112x32

        # 112x112x32 -> 112x112x64
        nn.Conv2d(32, 64, 3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),  # -> 56x56x64

        # 56x56x64 -> 56x56x128
        nn.Conv2d(64, 128, 3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.MaxPool2d(2),  # -> 28x28x128

        # Global pooling and classification
        nn.AdaptiveAvgPool2d((7, 7)),  # -> 7x7x128
        nn.Flatten(),
        nn.Linear(128 * 7 * 7, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, 7)  # Output size will be adapted automatically
    )
