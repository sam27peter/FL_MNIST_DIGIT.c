import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from models.model import SimpleNeuralNet

def main():
    # 1. Configuration Hyperparameters
    BATCH_SIZE = 64
    EPOCHS = 5
    LEARNING_RATE = 0.003
    
    # Check if a graphics card is available, otherwise use CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Load the Datasets using Dataloaders (which chop data into batches)
    transform = transforms.ToTensor()
    
    train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=False, transform=transform)
    test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=False, transform=transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 3. Instantiate the Neural Network, Loss Function, and Optimizer
    model = SimpleNeuralNet().to(device)
    criterion = nn.CrossEntropyLoss() # Measures how wrong predictions are
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE) # Updates the weights

    # Lists to record performance metrics for our graphs
    epoch_losses = []
    epoch_accuracies = []

    print("\n--- Starting Centralized Training Loop ---")
    
    # 4. The Main Training Loop
    for epoch in range(EPOCHS):
        model.train() # Put model in training mode
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        # Loop over every mini-batch of 64 images
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            # Step A: Clear out any old residual math gradients from the last step
            optimizer.zero_grad()

            # Step B: Forward Pass (Get model predictions)
            outputs = model(images)

            # Step C: Compute the Loss (The penalty score)
            loss = criterion(outputs, labels)

            # Step D: Backpropagation (Calculate weight blame/responsibility)
            loss.backward()

            # Step E: Update Weights (Nudge knobs toward better settings)
            optimizer.step()

            # Record metrics for telemetry
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_samples += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()

            # Print updates every 200 batches so the screen stays clean but informative
            if (batch_idx + 1) % 200 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}] | Batch [{batch_idx+1}/{len(train_loader)}] | Live Batch Loss: {loss.item():.4f}")

        # Compute averages for this complete Epoch pass
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = (correct_predictions / total_samples) * 100
        epoch_losses.append(epoch_loss)
        epoch_accuracies.append(epoch_acc)
        
        print(f"🌟 Epoch {epoch+1} Completed -> Avg Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.2f}%\n")

    # 5. Evaluate on Brand New Test Data
    model.eval() # Put model in evaluation/testing mode
    test_correct = 0
    test_total = 0
    with torch.no_grad(): # Turn off weight updating math to save memory
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()

    final_test_accuracy = (test_correct / test_total) * 100
    print(f"🏁 Final Accuracy on 10,000 Unseen Test Images: {final_test_accuracy:.2f}%\n")

    # 6. Generate Performance Graphs using Matplotlib
    print("Generating training graphs... Close chart window to continue.")
    plt.figure(figsize=(12, 5))

    # Plot 1: Loss Curve
    plt.subplot(1, 2, 1)
    plt.plot(range(1, EPOCHS+1), epoch_losses, marker='o', color='red')
    plt.title('Training Loss Decreasing over Time')
    plt.xlabel('Epochs')
    plt.ylabel('Loss Value')
    plt.grid(True)

    # Plot 2: Accuracy Curve
    plt.subplot(1, 2, 2)
    plt.plot(range(1, EPOCHS+1), epoch_accuracies, marker='o', color='green')
    plt.title('Training Accuracy Improving over Time')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.grid(True)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()