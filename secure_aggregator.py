import numpy as np
from typing import Dict, List, Tuple
import hashlib

class SecureAggregator:
    def __init__(self, aggregation_method: str = "weighted_average"):
        self.aggregation_method = aggregation_method
        self.aggregation_history = []
        self.security_validator = SecurityValidator()
        
    def weighted_aggregate(self, client_updates: Dict[str, Dict], 
                          contribution_weights: Dict[str, float]) -> Dict[str, np.ndarray]:
        validated_updates = self.security_validator.validate_updates(client_updates)
        aggregated_parameters = {}
        
        sample_client = list(validated_updates.keys())[0]
        parameter_keys = validated_updates[sample_client].keys()
        
        for param_key in parameter_keys:
            weighted_sum = None
            total_weight = 0.0
            
            for client_id, client_update in validated_updates.items():
                if client_id in contribution_weights:
                    weight = contribution_weights[client_id]
                    if weighted_sum is None:
                        weighted_sum = weight * client_update[param_key]
                    else:
                        weighted_sum += weight * client_update[param_key]
                    total_weight += weight
            
            if total_weight > 0:
                aggregated_parameters[param_key] = weighted_sum / total_weight
            else:
                aggregated_parameters[param_key] = validated_updates[sample_client][param_key]
        
        aggregation_record = {
            'contribution_weights': contribution_weights,
            'aggregated_hash': self._compute_parameters_hash(aggregated_parameters)
        }
        self.aggregation_history.append(aggregation_record)
        return aggregated_parameters
    
    def detect_byzantine_updates(self, client_updates: Dict[str, Dict]) -> List[str]:
        parameter_vectors = {}
        for client_id, updates in client_updates.items():
            flattened_vector = self._flatten_parameters(updates)
            parameter_vectors[client_id] = flattened_vector
        
        median_vector = np.median(list(parameter_vectors.values()), axis=0)
        distances = {}
        for client_id, vector in parameter_vectors.items():
            distance = np.linalg.norm(vector - median_vector)
            distances[client_id] = distance
        
        median_distance = np.median(list(distances.values()))
        mad_distance = np.median([abs(d - median_distance) for d in distances.values()])
        threshold = median_distance + 3 * mad_distance
        
        byzantine_clients = [cid for cid, dist in distances.items() if dist > threshold]
        return byzantine_clients