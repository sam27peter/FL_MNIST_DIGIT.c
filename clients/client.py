import torch
import torch.nn as nn
import flwr as fl
import numpy as np
from collections import OrderedDict
from models.model import SimpleNeuralNet
from utils.partition import get_client_loader

# --- Helper functions to translate PyTorch weights to NumPy lists ---
def get_model_parameters(model):
    return [val.cpu().numpy() for _, val in model.state_dict().items()]

def set_model_parameters(model, parameters):
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)


# --- Re-engineered Advanced Flower Client Class ---
class MNISTFlowerClient(fl.client.NumPyClient):
    def __init__(self, client_id, distribution_type="IID"):
        self.client_id = client_id
        self.distribution_type = distribution_type
        
        # Initialize model architecture and push to processor (GPU/CPU)
        self.model = SimpleNeuralNet()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # Load this client's unique isolated 12,000-image dataset partition
        self.train_loader = get_client_loader(
            client_id=self.client_id, 
            distribution_type=self.distribution_type
        )
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.003)

    def get_parameters(self, config):
        """Returns the local model parameters."""
        return get_model_parameters(self.model)

    def fit(self, parameters, config):
        """
        WORKFLOW: Receive Global Model -> Train 1 Epoch -> Generate Telemetry -> Return Updates
        """
        # 1. Update local weights with fresh parameters received from server
        set_model_parameters(self.model, parameters)
        
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # 2. Train for 1 full epoch over private dataset slice
        for images, labels in self.train_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            # Keep tracking running accuracy and loss variables
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        # Calculate localized performance metrics
        epoch_loss = running_loss / len(self.train_loader)
        epoch_accuracy = (correct / total) * 100
        
        # 3. Calculate local data serialization profile (Communication Cost)
        # We calculate the total memory size of all parameter matrices in megabytes (MB)
        local_params = get_model_parameters(self.model)
        total_bytes = sum([p.nbytes for p in local_params])
        comm_cost_mb = total_bytes / (1024 * 1024)
        
        # 4. Generate local Confusion Matrix
        # Creates a 10x10 mapping tracking true classes vs what the model guessed
        conf_matrix = np.zeros((10, 10), dtype=int)
        self.model.eval()
        with torch.no_grad():
            for images, labels in self.train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)
                for t, p in zip(labels.view(-1), predicted.view(-1)):
                    conf_matrix[t.long(), p.long()] += 1
                    
        # Flatten confusion matrix and stringify it so Flower framework can transmit it
        conf_matrix_str = ",".join(map(str, conf_matrix.flatten()))
        
        # 🚨 REAL-TIME TELEMETRY PRINT TO TERMINAL
        print(f" [Client {self.client_id + 1}] Done -> Loss: {epoch_loss:.4f} | Accuracy: {epoch_accuracy:.2f}% | Network Sent: {comm_cost_mb:.3f} MB")
        
        # Send updated parameters and compiled metrics bundle back to server
        return (
            local_params, 
            len(self.train_loader.dataset), 
            {
                "accuracy": epoch_accuracy,
                "loss": epoch_loss,
                "comm_cost_mb": comm_cost_mb,
                "confusion_matrix": conf_matrix_str
            }
        )

    def evaluate(self, parameters, config):
        """Evaluates the received global model on the local dataset partition."""
        set_model_parameters(self.model, parameters)
        self.model.eval()
        loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in self.train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss += self.criterion(outputs, labels).item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
        loss /= len(self.train_loader)
        accuracy = (correct / total) * 100
        
        return float(loss), len(self.train_loader.dataset), {"accuracy": accuracy}


# Helper function used during execution phase to boot single isolated client threads
def start_client_instance(client_id, distribution_type="IID"):
    fl.client.start_numpy_client(
        server_address="127.0.0.1:8080", 
        client=MNISTFlowerClient(client_id=client_id, distribution_type=distribution_type)
    )