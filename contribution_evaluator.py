import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass
from scipy import stats

@dataclass
class EvaluationMetrics:
    data_volume: float
    loss_improvement: float
    accuracy_score: float
    historical_consistency: float

class ContributionEvaluator:
    def __init__(self, alpha: float = 0.35, beta: float = 0.45, gamma: float = 0.20):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smoothing_factor = 0.7
        self.weight_history = {}
        self.metric_history = {}
        
    def compute_contributions(self, client_metrics: Dict[str, Dict]) -> Dict[str, float]:
        normalized_metrics = self._normalize_all_metrics(client_metrics)
        raw_weights = {}
        
        for client_id, metrics in normalized_metrics.items():
            composite_score = (self.alpha * metrics.data_volume +
                             self.beta * metrics.loss_improvement +
                             self.gamma * metrics.accuracy_score)
            raw_weights[client_id] = composite_score
        
        total_score = sum(raw_weights.values())
        normalized_weights = {cid: w/total_score for cid, w in raw_weights.items()}
        return normalized_weights
    
    def apply_ema_smoothing(self, current_weights: Dict[str, float], round_num: int) -> Dict[str, float]:
        if round_num == 1:
            self.weight_history[round_num] = current_weights
            return current_weights
        
        previous_weights = self.weight_history[round_num - 1]
        smoothed_weights = {}
        
        for client_id in current_weights.keys():
            smoothed = (self.smoothing_factor * previous_weights.get(client_id, 0.0) +
                       (1 - self.smoothing_factor) * current_weights[client_id])
            smoothed_weights[client_id] = smoothed
        
        total_smoothed = sum(smoothed_weights.values())
        normalized_smoothed = {cid: w/total_smoothed for cid, w in smoothed_weights.items()}
        self.weight_history[round_num] = normalized_smoothed
        return normalized_smoothed
    
    def detect_anomalous_behavior(self, current_weights: Dict[str, float], window_size: int = 3) -> List[str]:
        if len(self.weight_history) < window_size:
            return []
        
        anomalous_clients = []
        for client_id in current_weights.keys():
            historical_weights = []
            for round_idx in range(max(1, len(self.weight_history)-window_size+1), len(self.weight_history)+1):
                historical_weights.append(self.weight_history[round_idx].get(client_id, 0.0))
            
            mean_weight = np.mean(historical_weights)
            std_weight = np.std(historical_weights)
            z_score = abs(current_weights[client_id] - mean_weight) / (std_weight + 1e-8)
            
            if z_score > 2.5 or abs(current_weights[client_id] - mean_weight) > 0.3:
                anomalous_clients.append(client_id)
        
        return anomalous_clients