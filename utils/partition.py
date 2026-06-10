import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import random_split, DataLoader, Subset
import numpy as np
from collections import Counter

def create_client_datasets(num_clients=5, distribution_type="IID"):
    """
    Downloads MNIST and partitions the 60,000 training images among clients.
    Supports both 'IID' (balanced) and 'Non-IID' (highly biased class distributions).
    """
    transform = transforms.ToTensor()
    
    # Load the full master training dataset (60,000 images)
    full_train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=False, transform=transform
    )
    
    total_images = len(full_train_dataset)
    images_per_client = total_images // num_clients
    
    if distribution_type.upper() == "IID":
        # --- IID Slicing ---
        # Evenly and randomly divide the data so everyone gets a balanced mix of 0-9
        lengths = [images_per_client] * num_clients
        generator = torch.Generator().manual_seed(42)
        client_datasets = random_split(full_train_dataset, lengths, generator=generator)
        
    elif distribution_type.upper() == "NON-IID":
        # --- Extreme Non-IID Slicing ---
        # 1. Grab all labels (targets) from the dataset
        labels = np.array(full_train_dataset.targets)
        
        # 2. Sort the dataset indices based on the labels (All 0s first, then all 1s, etc.)
        sorted_indices = np.argsort(labels)
        
        # 3. Cut this long sorted array of indices into 5 contiguous chunks (shards)
        # Client 1 gets indices containing mostly 0s and 1s
        # Client 5 gets indices containing mostly 8s and 9s
        shards = np.array_split(sorted_indices, num_clients)
        
        # 4. Wrap each shard index block inside a PyTorch Subset
        client_datasets = [Subset(full_train_dataset, shard.tolist()) for shard in shards]
        
    else:
        raise ValueError("distribution_type must be either 'IID' or 'Non-IID'")
        
    return client_datasets

def get_client_loader(client_id, num_clients=5, batch_size=64, distribution_type="IID"):
    """
    Helper function that individual clients will use to load their specific 
    private data partition (IID or Non-IID) during local training.
    """
    datasets = create_client_datasets(num_clients, distribution_type)
    specific_client_dataset = datasets[client_id]
    
    loader = DataLoader(specific_client_dataset, batch_size=batch_size, shuffle=True)
    return loader


# --- Standalone Verification Test ---
if __name__ == "__main__":
    print("🧪 Running Advanced Data Partitioning Verification Test...")
    
    # Test both types to verify our logic works perfectly
    for dist in ["IID", "Non-IID"]:
        print(f"\n=============================================")
        print(f"📊 TESTING DATA DISTRIBUTION TYPE: {dist}")
        print(f"=============================================")
        
        client_piles = create_client_datasets(num_clients=5, distribution_type=dist)
        
        for i, dataset_slice in enumerate(client_piles):
            # To verify what labels this client actually holds, let's sample its targets
            # We look up the original dataset targets using the subset indices
            if isinstance(dataset_slice, Subset):
                indices = dataset_slice.indices
                # Retrieve the true digit labels for these specific indices
                slice_labels = [torchvision.datasets.MNIST(root='./data', train=True).targets[idx].item() for idx in indices[:1000]] # sample first 1000 for speed
            else:
                # For random_split objects
                slice_labels = [dataset_slice.dataset.targets[idx].item() for idx in dataset_slice.indices[:1000]]
                
            # Count the distribution of digits in our sample
            label_counts = Counter(slice_labels)
            # Sort by digit key (0-9) so it prints cleanly
            sorted_counts = sorted(label_counts.items())
            
            print(f"\n👤 Client {i+1} total dataset size: {len(dataset_slice)} images")
            print(f"🗂️ Label distribution sample (Digit: Count out of 1000):")
            print(f"   {sorted_counts}")