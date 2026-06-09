import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import random_split, DataLoader

def create_client_datasets(num_clients=5, batch_size=64):
    """
    Downloads MNIST and splits the 60,000 training images evenly 
    among the specified number of clients.
    """
    transform = transforms.ToTensor()
    
    # Load the full master training dataset (60,000 images)
    full_train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=False, transform=transform
    )
    
    # We want 5 clients, each getting exactly 12,000 images (60,000 / 5)
    total_images = len(full_train_dataset)
    images_per_client = total_images // num_clients
    
    # Create a list defining the size of each split: [12000, 12000, 12000, 12000, 12000]
    lengths = [images_per_client] * num_clients
    
    # Use PyTorch's random_split to slice the data randomly but without overlap
    # We use a fixed generator seed so the split is identical every time we run it
    generator = torch.Generator().manual_seed(42)
    client_datasets = random_split(full_train_dataset, lengths, generator=generator)
    
    return client_datasets

def get_client_loader(client_id, num_clients=5, batch_size=64):
    """
    Helper function that a client script can call to get its specific 
    Data Loader without touching anyone else's data.
    """
    datasets = create_client_datasets(num_clients, batch_size)
    
    # Grab only the dataset belonging to this specific client index
    specific_client_dataset = datasets[client_id]
    
    # Wrap it in a DataLoader so the client can chew through it in mini-batches
    loader = DataLoader(specific_client_dataset, batch_size=batch_size, shuffle=True)
    return loader

# --- Standalone Verification Test ---
# This block only runs if you execute this file directly in the terminal.
if __name__ == "__main__":
    print("🧪 Running Data Partitioning Verification Test...")
    
    # Let's mock a 5-client split
    client_piles = create_client_datasets(num_clients=5)
    
    print("\n--- Partition Verification Results ---")
    total_partitioned = 0
    for i, dataset_slice in enumerate(client_piles):
        slice_size = len(dataset_slice)
        total_partitioned += slice_size
        print(f"👤 Client {i+1} private dataset size: {slice_size} images")
        
    print("---------------------------------------")
    print(f"📊 Total partitioned images: {total_partitioned} / 60000")