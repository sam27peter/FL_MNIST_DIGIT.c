import torch
import torch.nn as nn
import flwr as fl
import numpy as np
import sys
from collections import OrderedDict
from models.model import SimpleNeuralNet
from utils.partition import get_client_loader

def get_model_parameters(model):
    return [val.cpu().numpy() for _, val in model.state_dict().items()]

def set_model_parameters(model, parameters):
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)

class MNISTFlowerClient(fl.client.NumPyClient):
    def __init__(self, client_id, distribution_type, strategy_type):
        self.client_id = client_id
        self.distribution_type = distribution_type
        
        self.model = SimpleNeuralNet()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        self.train_loader = get_client_loader(client_id=self.client_id, distribution_type=self.distribution_type)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.003)
        
        # Explicit mathematical constraint adjustment
        self.mu = 0.01 if strategy_type.lower() == "fedprox" else 0.0 

    def get_parameters(self, config):
        return get_model_parameters(self.model)

    def fit(self, parameters, config):
        set_model_parameters(self.model, parameters)
        global_weights = [param.clone().detach() for param in self.model.parameters()]
        
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in self.train_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            
            outputs = self.model(images)
            base_loss = self.criterion(outputs, labels)
            
            prox_penalty = 0.0
            if self.mu > 0.0:
                for param, global_param in zip(self.model.parameters(), global_weights):
                    prox_penalty += torch.norm(param - global_param) ** 2
            
            total_loss = base_loss + (self.mu / 2) * prox_penalty
            total_loss.backward()
            self.optimizer.step()
            
            running_loss += base_loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        epoch_loss = running_loss / len(self.train_loader)
        epoch_accuracy = (correct / total) * 100
        
        local_params = get_model_parameters(self.model)
        comm_cost_mb = sum([p.nbytes for p in local_params]) / (1024 * 1024)
        
        # Build local confusion matrix snapshot
        conf_matrix = np.zeros((10, 10), dtype=int)
        self.model.eval()
        with torch.no_grad():
            for images, labels in self.train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)
                for t, p in zip(labels.view(-1), predicted.view(-1)):
                    conf_matrix[t.long(), p.long()] += 1
                    
        conf_matrix_str = ",".join(map(str, conf_matrix.flatten()))
        
        return local_params, len(self.train_loader.dataset), {
            "accuracy": epoch_accuracy,
            "loss": epoch_loss,
            "comm_cost_mb": comm_cost_mb,
            "confusion_matrix": conf_matrix_str
        }

    def evaluate(self, parameters, config):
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
        return float(loss / len(self.train_loader)), len(self.train_loader.dataset), {"accuracy": (correct / total) * 100}

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("❌ Usage: python client.py [client_id] [IID|Non-IID] [FedAvg|FedProx]")
        sys.exit(1)
        
    cid = int(sys.argv[1])
    d_type = sys.argv[2]
    s_type = sys.argv[3]
    
    fl.client.start_numpy_client(
        server_address="127.0.0.1:8080", 
        client=MNISTFlowerClient(client_id=cid, distribution_type=d_type, strategy_type=s_type)
    )