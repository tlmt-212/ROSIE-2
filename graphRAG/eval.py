import json
import numpy as np
from typing import List, Dict, Optional
from collections import defaultdict
from sentence_transformers import SentenceTransformer
import openai
import nltk
from Levenshtein import distance as levenshtein_distance
from dataclasses import dataclass

# Download NLTK data (for BLEU)
nltk.download('punkt', quiet=True)

# Assuming QueryResult is defined as:
@dataclass
class QueryResult:
    path: List[str]
    score: float
    routines: List[str]
    explanation: str
    context: Optional[str] = None

def compute_hits_at_k(predictions: List[QueryResult], ground_truth: List[str], k: int, single_step: bool = False) -> bool:
    """Compute Hits@K for single-step or multi-step predictions, case-insensitive."""    
    if not ground_truth or not predictions:
        return False
    # Lowercase ground truth for comparison
    ground_truth_lower = [action.lower() for action in ground_truth]
    if single_step:
        return any(
            any(action.lower() == ground_truth_lower[0] for action in pred.path[1:]) # 1 for ours and 0 for ToG
            for pred in predictions[:k] if len(pred.path) > 1
        )
    else:
        best_score = 0.0
        gt_set = set(ground_truth_lower)
        gt_len = len(gt_set)

        for pred in predictions[:k]:
            pred_set = set(action.lower() for action in pred.path[1:])  # ignore order
            correct = len(gt_set & pred_set)  # intersection
            score = correct / gt_len if gt_len > 0 else 0.0
            best_score = max(best_score, score)

        return best_score


def compute_routine_match(predictions: List[QueryResult], routine_context: str) -> bool:
    """Check if predicted routine (string) matches the ground-truth routine_context, case-insensitive."""
    if not predictions:
        return False
    routine_context_lower = routine_context.lower()
    return any(pred.context and pred.context.lower() == routine_context_lower for pred in predictions)


def compute_edit_distance(pred_path: List[str], ground_truth: List[str]) -> float:
    """Compute normalized Levenshtein distance (lower is better), case-insensitive."""
    pred_str = ' '.join(action.lower() for action in pred_path[1:])  # Skip start_action
    gt_str = ' '.join(action.lower() for action in ground_truth)
    max_len = max(len(pred_str), len(gt_str), 1)
    return levenshtein_distance(pred_str, gt_str) / max_len

def compute_bleu(pred_path: List[str], ground_truth: List[str]) -> float:
    """Compute BLEU-1 score (higher is better), case-insensitive."""
    pred_tokens = [action.lower() for action in pred_path[1:]]  # Skip start_action
    gt_tokens = [action.lower() for action in ground_truth]
    if not pred_tokens or not gt_tokens:
        return 0.0
    weights = (1.0, 0.0, 0.0, 0.0)  # BLEU-1 (unigram precision)
    return nltk.translate.bleu_score.sentence_bleu([gt_tokens], pred_tokens, weights=weights)


def evaluate_retriever(retriever, eval_data: List[Dict], top_k: int = 5, max_depth: int = 3) -> Dict:
    """Evaluate retriever on evaluation dataset."""
    metrics = {
        'hits_at_1_single': [], 'hits_at_3_single': [], 'hits_at_5_single': [],
        'hits_at_1_multi': [], 'hits_at_3_multi': [], 'hits_at_5_multi': [],
        'routine_match': [],
        'edit_distance': [],
        'bleu': []
    }
    
    for query in eval_data:
        query_id = query['query_id']
        start_action = query['start_action']
        routine_context = query['routine_context']
        ground_truth = query['ground_truth']
        
        # Formulate query as natural language
        query_text = query['query_text']
        print(f"Processing query {query_id}: {query_text}")
        
        # Run retriever
        predictions = retriever.query(query, query_text, top_k=5, max_depth=max_depth)
        print(f"Predictions: {predictions}")
        # Compute metrics
        # Hits@K (single-step)
        metrics['hits_at_1_single'].append(compute_hits_at_k(predictions, ground_truth, k=1, single_step=True))
        metrics['hits_at_3_single'].append(compute_hits_at_k(predictions, ground_truth, k=3, single_step=True))
        metrics['hits_at_5_single'].append(compute_hits_at_k(predictions, ground_truth, k=5, single_step=True))
        
        # Hits@K (multi-step)
        metrics['hits_at_1_multi'].append(compute_hits_at_k(predictions, ground_truth, k=1, single_step=False))
        metrics['hits_at_3_multi'].append(compute_hits_at_k(predictions, ground_truth, k=3, single_step=False))
        metrics['hits_at_5_multi'].append(compute_hits_at_k(predictions, ground_truth, k=5, single_step=False))
        
        # Routine Match Rate
        metrics['routine_match'].append(compute_routine_match(predictions, routine_context))
        
        # Sequence Quality (use highest-scoring prediction)
        if predictions:
            best_pred = predictions[0].path
            metrics['edit_distance'].append(compute_edit_distance(best_pred, ground_truth))
            metrics['bleu'].append(compute_bleu(best_pred, ground_truth))
        else:
            metrics['edit_distance'].append(1.0)  # Max distance if no prediction
            metrics['bleu'].append(0.0)  # Min BLEU if no prediction
    print(f"Metrics collected: {metrics}")
    # Aggregate metrics
    results = {}
    for metric, values in metrics.items():
        mean = np.mean(values)
        std = np.std(values)
        results[metric] = {'mean': mean, 'std': std}
    
    return results

def evaluate_ToG_retriever(eval_data: List[Dict], top_k: int = 3, max_depth: int = 3) -> Dict:
    """Evaluate retriever on evaluation dataset."""
    metrics = {
        'hits_at_1_single': [], 'hits_at_3_single': [], 'hits_at_5_single': [],
        'hits_at_1_multi': [], 'hits_at_3_multi': [], 'hits_at_5_multi': [],
        'routine_match': [],
        'edit_distance': [],
        'bleu': []
    }
    
    for query in eval_data:
        query_id = query['query_id']
        start_action = query['start_action']
        routine_context = query['routine_context']
        ground_truth = query['ground_truth']
        predictions = query["predictions"]

        # Formulate query as natural language
        query_text = query['query_text']
        print(f"Processing query {query_id}: {query_text}")
        # print("Predictions: ", predictions)
        print(f"Predictions: {[pred.path for pred in predictions]}")
        print(f"Ground Truth: {ground_truth}")
        # Compute metrics
        # Hits@K (single-step)
        metrics['hits_at_1_single'].append(compute_hits_at_k(predictions, ground_truth, k=1, single_step=True))
        metrics['hits_at_3_single'].append(compute_hits_at_k(predictions, ground_truth, k=3, single_step=True))
        metrics['hits_at_5_single'].append(compute_hits_at_k(predictions, ground_truth, k=5, single_step=True))
        
        # Hits@K (multi-step)
        metrics['hits_at_1_multi'].append(compute_hits_at_k(predictions, ground_truth, k=1, single_step=False))
        metrics['hits_at_3_multi'].append(compute_hits_at_k(predictions, ground_truth, k=3, single_step=False))
        metrics['hits_at_5_multi'].append(compute_hits_at_k(predictions, ground_truth, k=5, single_step=False))
        
        # Routine Match Rate
        metrics['routine_match'].append(compute_routine_match(predictions, routine_context))
        
        # Sequence Quality (use highest-scoring prediction)
        if predictions:
            best_pred = predictions[0].path
            metrics['edit_distance'].append(compute_edit_distance(best_pred, ground_truth))
            metrics['bleu'].append(compute_bleu(best_pred, ground_truth))
        else:
            metrics['edit_distance'].append(1.0)  # Max distance if no prediction
            metrics['bleu'].append(0.0)  # Min BLEU if no prediction
    print(f"Metrics collected: {metrics}")
    # Aggregate metrics
    results = {}
    for metric, values in metrics.items():
        mean = np.mean(values)
        std = np.std(values)
        results[metric] = {'mean': mean, 'std': std}
    
    return results

def save_results(results: Dict, output_file: str):
    """Save evaluation results to JSON."""
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {output_file}")