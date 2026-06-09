import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleNeuralNet(nn.Module):
    def __init__(self):
        super(SimpleNeuralNet, self).__init__()
        
        # 1. Flatten Layer: Takes a 28x28 grid and stretches it into a 784-pixel flat line.
        self.flatten = nn.Flatten()
        
        # 2. Hidden Layer 1: Connects all 784 pixels to 128 internal "neurons".
        self.fc1 = nn.Linear(784, 128)
        
        # 3. Hidden Layer 2: Connects those 128 neurons to 64 smaller neurons.
        self.fc2 = nn.Linear(128, 64)
        
        # 4. Output Layer: Connects those 64 neurons to the final 10 digit score lights.
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        # This is the "Forward Pass" pipeline where the data actually flows
        x = self.flatten(x)
        
        # Pass through the first layer, then use ReLU activation function.
        # ReLU acts like a gate: it turns off negative values and passes positive ones, 
        # allowing the network to learn complex non-linear patterns.
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        
        # Output layer gives us the final 10 raw scores (called logits)
        x = self.fc3(x)
        return x