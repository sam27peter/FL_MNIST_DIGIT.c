import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

def main():
    print("Downloading and loading the MNIST dataset...")
    
    # We use ToTensor() to convert the images into a grid of numbers (a mathematical matrix)
    # PyTorch requires data in this "Tensor" format to do its math.
    transform = transforms.ToTensor()

    # Download the training data
    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )

    # Download the testing data
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )

    print("\n--- Dataset Properties ---")
    print(f"Total training images: {len(train_dataset)}")
    print(f"Total testing images: {len(test_dataset)}")
    
    # Let's look at the shape of the very first image
    first_image, first_label = train_dataset[0]
    print(f"Shape of one image: {first_image.shape} (Channels, Height, Width)")
    print(f"Label of the first image: {first_label}")

    print("\nOpening visualization window... (Close the pop-up window to end the script)")
    
    # Create a plot to show the first 5 images
    fig, axes = plt.subplots(1, 5, figsize=(10, 3))
    for i in range(5):
        image, label = train_dataset[i]
        # .squeeze() removes the "Channels" dimension so matplotlib can draw a 28x28 2D image
        axes[i].imshow(image.squeeze(), cmap='gray')
        axes[i].set_title(f"Label: {label}")
        axes[i].axis('off')

    # This pauses the script and displays the window
    plt.show()

if __name__ == "__main__":
    main()