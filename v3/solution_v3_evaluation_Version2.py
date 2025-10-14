"""
Solution V3 - Evaluation Module
Computes Mean F1 Score for validation
"""

import pandas as pd
import numpy as np
from typing import Set, Dict

def parse_objects(obj_str: str) -> Set[str]:
    """Parse space-separated object string to set"""
    if pd.isna(obj_str) or obj_str == '' or obj_str == 'none':
        return set()
    return set(str(obj_str).strip().split())

def compute_f1(pred_objs: Set[str], true_objs: Set[str]) -> float:
    """Compute F1 score for a single category"""
    # If both are empty, perfect match
    if len(true_objs) == 0 and len(pred_objs) == 0:
        return 1.0
    
    # If one is empty and other is not, score is 0
    if len(true_objs) == 0 or len(pred_objs) == 0:
        return 0.0
    
    tp = len(pred_objs & true_objs)
    fp = len(pred_objs - true_objs)
    fn = len(true_objs - pred_objs)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * (precision * recall) / (precision + recall)
    return f1

def evaluate_predictions(pred_csv: str, truth_csv: str) -> Dict[str, float]:
    """
    Evaluate predictions against ground truth
    Returns: Dict with category F1 scores and mean F1
    """
    pred_df = pd.read_csv(pred_csv)
    truth_df = pd.read_csv(truth_csv)
    
    # Ensure img_id is string for consistent merging
    pred_df['img_id'] = pred_df['img_id'].astype(str)
    truth_df['img_id'] = truth_df['img_id'].astype(str)
    
    # Merge on img_id
    merged = pred_df.merge(truth_df, on='img_id', suffixes=('_pred', '_true'))
    
    f1_scores = {'added': [], 'removed': [], 'changed': []}
    
    for _, row in merged.iterrows():
        for category in ['added_objs', 'removed_objs', 'changed_objs']:
            pred_objs = parse_objects(row[f'{category}_pred'])
            true_objs = parse_objects(row[f'{category}_true'])
            
            f1 = compute_f1(pred_objs, true_objs)
            cat_key = category.replace('_objs', '')
            f1_scores[cat_key].append(f1)
    
    results = {
        'added_f1': np.mean(f1_scores['added']),
        'removed_f1': np.mean(f1_scores['removed']),
        'changed_f1': np.mean(f1_scores['changed'])
    }
    results['mean_f1'] = np.mean([results['added_f1'], results['removed_f1'], results['changed_f1']])
    
    return results

def print_evaluation_report(results: Dict[str, float]):
    """Print formatted evaluation report"""
    print("\n" + "=" * 70)
    print("EVALUATION REPORT - Solution V3")
    print("=" * 70)
    print(f"Added Objects F1:    {results['added_f1']:.4f}")
    print(f"Removed Objects F1:  {results['removed_f1']:.4f}")
    print(f"Changed Objects F1:  {results['changed_f1']:.4f}")
    print("-" * 70)
    print(f"MEAN F1 SCORE:       {results['mean_f1']:.4f}")
    print("=" * 70)

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python solution_v3_evaluation.py <predictions_csv> <ground_truth_csv>")
        print("\nExample (validation on training data):")
        print("  python solution_v3_evaluation.py predictions_train.csv data/train.csv")
        sys.exit(1)
    
    pred_csv = sys.argv[1]
    truth_csv = sys.argv[2]
    
    try:
        results = evaluate_predictions(pred_csv, truth_csv)
        print_evaluation_report(results)
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)