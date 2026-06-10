import torch
import torch.nn as nn
import flwr as fl
from collections import OrderedDict
from models.model import SimpleNeuralNet
from utils.partition import get_client_loader

# 1. Helper functions to handle the PyTorch <-> NumPy weight translations
def get_model_parameters(model):
    """Extracts PyTorch weights and converts them to a list of NumPy arrays."""
    return [val.cpu().numpy() for _, val in model.state_dict().items()]

def set_model_parameters(model, parameters):
    """Takes a list of NumPy arrays and injects them back into the PyTorch model layers."""
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)


# 2. Define the Flower Client Interface
class MNISTFlowerClient(fl.client.NumPyClient):
    def __init__(self, client_id):
        self.client_id = client_id
        
        # Instantiate this client's local private model and data loader
        self.model = SimpleNeuralNet()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # Pull only this client's unique 12,000 image partition
        self.train_loader = get_client_loader(client_id=self.client_id)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.003)

    def get_parameters(self, config):
        """Called by the server to inspect this client's local weights."""
        return get_model_parameters(self.model)

    def fit(self, parameters, config):
        """
        WORKFLOW STEP: Receive Global Model -> Train for 1 Epoch -> Send Updated Weights
        """
        # Step A: Overwrite our local weights with the server's global model parameters
        set_model_parameters(self.model, parameters)
        
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # Step B: Train for exactly 1 Epoch over our local 12,000 images
        for images, labels in self.train_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            # Keep track of local metrics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        # Calculate local performance metrics
        epoch_loss = running_loss / len(self.train_loader)
        epoch_accuracy = (correct / total) * 100
        
        # 🚨 TERMINAL OUTPUT: Let the user see exactly how this specific client performed!
        print(f" [Client {self.client_id + 1}] Local Training Completed -> Loss: {epoch_loss:.4f} | Accuracy: {epoch_accuracy:.2f}%")
        
        # Step C: Return the brand new updated weights back to the server, 
        # along with a dictionary of metrics so we can draw charts later!
        return get_model_parameters(self.model), len(self.train_loader.dataset), {"accuracy": epoch_accuracy}

    def evaluate(self, parameters, config):
        """
        WORKFLOW STEP: Evaluate Locally on current global model state
        """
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
        
        # Send evaluation results back to the central server
        return float(loss), len(self.train_loader.dataset), {"accuracy": accuracy}

# Helper function to launch this client standalone later
def start_client_instance(client_id):
    fl.client.start_numpy_client(
        server_address="127.0.0.1:8080", 
        client=MNISTFlowerClient(client_id=client_id)
    )