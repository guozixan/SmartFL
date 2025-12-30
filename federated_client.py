import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple

class FederatedClient:
    def __init__(self, client_id: str, data_distribution: Dict[str, Any], device: str = "cpu"):
        self.client_id = client_id
        self.data_distribution = data_distribution
        self.local_dataset = None
        self.local_model = None
        self.device = device
        self.training_history = []
        self.performance_metrics = {}
        
    def initialize_local_model(self, global_model_architecture: nn.Module):
        self.local_model = type(global_model_architecture)()
        self._synchronize_with_global(global_model_architecture)
        
    def perform_local_training(self, num_epochs: int, batch_size: int) -> Dict[str, float]:
        optimizer = optim.Adam(self.local_model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        epoch_metrics = []
        
        for epoch in range(num_epochs):
            dataloader = self._create_dataloader(batch_size)
            epoch_loss = 0.0
            correct_predictions = 0
            total_samples = 0
            
            for batch_data, batch_labels in dataloader:
                optimizer.zero_grad()
                outputs = self.local_model(batch_data)
                loss = criterion(outputs, batch_labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.local_model.parameters(), 1.0)
                optimizer.step()
                
                epoch_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_samples += batch_labels.size(0)
                correct_predictions += (predicted == batch_labels).sum().item()
            
            epoch_accuracy = 100.0 * correct_predictions / total_samples
            epoch_metrics.append({
                'epoch': epoch,
                'loss': epoch_loss / len(dataloader),
                'accuracy': epoch_accuracy
            })
        
        final_metrics = self._compute_final_metrics(epoch_metrics)
        self.training_history.append(final_metrics)
        return final_metrics
    
    def compute_local_performance(self, validation_data: Tuple) -> Dict[str, float]:
        self.local_model.eval()
        criterion = nn.CrossEntropyLoss()
        with torch.no_grad():
            data, labels = validation_data
            outputs = self.local_model(data)
            loss = criterion(outputs, labels).item()
            _, predicted = torch.max(outputs.data, 1)
            accuracy = 100.0 * (predicted == labels).sum().item() / labels.size(0)
        
        return {'local_loss': loss, 'local_accuracy': accuracy}