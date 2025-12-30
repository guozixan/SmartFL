import numpy as np
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod

@dataclass
class TrainingRound:
    round_id: int
    global_model_hash: str
    client_updates: Dict[str, Any]
    contribution_weights: Dict[str, float]
    aggregated_model_hash: str

class SmartFLFramework:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.clients = []
        self.evaluator = None
        self.aggregator = None
        self.blockchain_integration = None
        self.global_model = None
        self.training_history = []
        
    def initialize_framework(self):
        self._initialize_clients()
        self._initialize_global_model()
        self._initialize_evaluator()
        self._initialize_aggregator()
        self._initialize_blockchain()
        
    def execute_federated_round(self, round_num: int) -> TrainingRound:
        selected_clients = self._select_clients()
        local_metrics = self._collect_client_updates(selected_clients)
        contribution_weights = self.evaluator.compute_contributions(local_metrics)
        smoothed_weights = self.evaluator.apply_ema_smoothing(contribution_weights, round_num)
        aggregated_update = self.aggregator.weighted_aggregate(smoothed_weights)
        self.global_model = self.aggregator.update_global_model(aggregated_update)
        verifiable_claim = self.blockchain_integration.generate_claim(round_num, smoothed_weights)
        self.blockchain_integration.submit_to_blockchain(verifiable_claim)
        training_round = TrainingRound(round_num, "", {}, smoothed_weights, "")
        self.training_history.append(training_round)
        return training_round
    
    def run_full_training(self, total_rounds: int):
        for round_idx in range(1, total_rounds + 1):
            self.execute_federated_round(round_idx)