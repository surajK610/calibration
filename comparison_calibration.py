"""
Comparison-Based Calibration using Bradley-Terry Model

This script implements pairwise comparison-based calibration that uses O(n log n) comparisons
instead of O(n²) to beat temperature scaling.

Key approaches:
1. Bradley-Terry model with sparse comparisons
2. Spectral ranking from graph Laplacian
3. Per-answer calibration (calibrate within groups of same predicted answer)
"""

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
import pickle
import os

# ============================================================================
# CALIBRATION METRICS
# ============================================================================

def compute_brier_score(confidences, correct):
    """Brier score: (1/n) Σ (confidence_i - correct_i)²"""
    return np.mean((confidences - correct) ** 2)

def compute_ece(confidences, correct, n_bins=10, p_norm=1):
    """Expected Calibration Error"""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(correct[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])

            if p_norm == 1:
                ece += prop_in_bin * np.abs(accuracy_in_bin - avg_confidence_in_bin)
            elif p_norm == 2:
                ece += prop_in_bin * (accuracy_in_bin - avg_confidence_in_bin) ** 2

    if p_norm == 2:
        ece = np.sqrt(ece)

    return ece

def compute_mce(confidences, correct, n_bins=10):
    """Maximum Calibration Error"""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    mce = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(correct[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            calibration_error = np.abs(accuracy_in_bin - avg_confidence_in_bin)
            mce = max(mce, calibration_error)

    return mce

def compute_all_metrics(predictions, confidences, true_labels):
    """Compute all calibration metrics"""
    correct = (predictions == true_labels).astype(float)
    accuracy = np.mean(correct)
    avg_confidence = np.mean(confidences)

    brier = compute_brier_score(confidences, correct)
    ece_l1 = compute_ece(confidences, correct, n_bins=10, p_norm=1)
    ece_l2 = compute_ece(confidences, correct, n_bins=10, p_norm=2)
    mce = compute_mce(confidences, correct, n_bins=10)

    return {
        'accuracy': accuracy,
        'avg_confidence': avg_confidence,
        'brier': brier,
        'ece_l1': ece_l1,
        'ece_l2': ece_l2,
        'mce': mce
    }

# ============================================================================
# COMPARISON ORACLE
# ============================================================================

def compute_comparison_scores(features_dict):
    """
    Compute a score for each instance indicating likelihood of being correct.
    Higher score = more likely to be correct

    Features considered:
    - max_prob: higher is better (more confident)
    - entropy: lower is better (less uncertain)
    - logit_gap: higher is better (clearer separation between top-1 and top-2)
    """
    max_prob = features_dict['max_prob']
    entropy = features_dict['entropy']
    logit_gap = features_dict['logit_gap']

    # Normalize entropy (invert so higher is better)
    entropy_norm = 1 - (entropy - entropy.min()) / (entropy.max() - entropy.min() + 1e-8)

    # Normalize logit_gap
    logit_gap_norm = (logit_gap - logit_gap.min()) / (logit_gap.max() - logit_gap.min() + 1e-8)

    # Combined score (weighted average)
    scores = 0.5 * max_prob + 0.3 * logit_gap_norm + 0.2 * entropy_norm

    return scores

# ============================================================================
# SPARSE PAIRWISE COMPARISON GENERATION
# ============================================================================

def generate_sparse_comparisons(n, num_comparisons=None, method='random'):
    """
    Generate O(n log n) pairwise comparisons instead of O(n²)

    Args:
        n: number of items
        num_comparisons: number of comparisons to generate (default: n * log(n))
        method: 'random', 'sorted_chunks', or 'swiss_system'

    Returns:
        pairs: list of (i, j) tuples where i, j are indices
    """
    if num_comparisons is None:
        num_comparisons = int(n * np.log2(n + 1))

    pairs = []

    if method == 'random':
        # Random sampling of pairs
        while len(pairs) < num_comparisons:
            i, j = np.random.choice(n, size=2, replace=False)
            if i != j and (i, j) not in pairs and (j, i) not in pairs:
                pairs.append((i, j))

    elif method == 'sorted_chunks':
        # Divide into chunks and compare within/across chunks
        chunk_size = int(np.sqrt(n)) + 1
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            chunk = list(range(start, end))

            # Compare within chunk
            for i in range(len(chunk)):
                for j in range(i + 1, min(i + 5, len(chunk))):  # Limit comparisons per item
                    pairs.append((chunk[i], chunk[j]))

            # Compare with next chunk
            if end < n:
                next_end = min(end + chunk_size, n)
                next_chunk = list(range(end, next_end))
                for i in chunk[:min(3, len(chunk))]:
                    for j in next_chunk[:min(3, len(next_chunk))]:
                        pairs.append((i, j))

    elif method == 'swiss_system':
        # Swiss-system tournament style (like chess tournaments)
        # Each "round" pairs items with similar current scores
        scores = np.zeros(n)  # Start with equal scores
        num_rounds = int(np.log2(n)) + 2

        for round_idx in range(num_rounds):
            # Sort by current scores
            sorted_indices = np.argsort(-scores)

            # Pair adjacent items in sorted order
            for i in range(0, n - 1, 2):
                idx1, idx2 = sorted_indices[i], sorted_indices[i + 1]
                pairs.append((idx1, idx2))

                # Update scores (just for pairing, not real BT scores yet)
                scores[idx1] += np.random.randn() * 0.1
                scores[idx2] += np.random.randn() * 0.1

    # Return only the requested number
    return pairs[:num_comparisons]

# ============================================================================
# BRADLEY-TERRY MODEL
# ============================================================================

def fit_bradley_terry(pairs, outcomes, n, regularization=0.01, max_iter=100):
    """
    Fit Bradley-Terry model from pairwise comparisons.

    Args:
        pairs: list of (i, j) tuples
        outcomes: list of results (1 if i wins, 0 if j wins)
        n: number of items
        regularization: L2 regularization strength

    Returns:
        theta: skill/quality scores for each item (higher = more likely correct)
    """
    # Initialize scores
    theta = np.zeros(n)

    # Iterative MM (Minorization-Maximization) algorithm
    for iteration in range(max_iter):
        theta_old = theta.copy()

        # Compute wins and total comparisons for each item
        wins = np.zeros(n)
        comparisons = np.zeros(n)
        denominators = np.zeros(n)

        for (i, j), outcome in zip(pairs, outcomes):
            exp_i = np.exp(theta[i])
            exp_j = np.exp(theta[j])
            denom = exp_i + exp_j

            if outcome == 1:  # i wins
                wins[i] += 1
            else:  # j wins
                wins[j] += 1

            comparisons[i] += 1
            comparisons[j] += 1

            denominators[i] += 1.0 / denom
            denominators[j] += 1.0 / denom

        # Update theta
        theta = np.log(wins + regularization) - np.log(denominators + regularization)

        # Check convergence
        if np.max(np.abs(theta - theta_old)) < 1e-6:
            break

    # Convert to probabilities (calibrated confidences)
    # Use softmax-like transformation
    theta_probs = 1.0 / (1.0 + np.exp(-theta))

    return theta, theta_probs

# ============================================================================
# SPECTRAL RANKING
# ============================================================================

def spectral_ranking(pairs, outcomes, n):
    """
    Spectral ranking method using graph Laplacian

    Based on: "Approximate ranking from pairwise comparisons" (Heckel et al., 2018)

    Args:
        pairs: list of (i, j) tuples
        outcomes: list of results (1 if i wins, 0 if j wins)
        n: number of items

    Returns:
        scores: ranking scores for each item
    """
    # Build comparison matrix
    Y = np.zeros((n, n))

    for (i, j), outcome in zip(pairs, outcomes):
        if outcome == 1:  # i > j
            Y[i, j] += 1
        else:  # j > i
            Y[j, i] += 1

    # Symmetrize to get affinity matrix
    A = Y + Y.T

    # Compute degree matrix
    D = np.diag(A.sum(axis=1))

    # Compute normalized Laplacian
    D_inv_sqrt = np.diag(1.0 / (np.sqrt(np.diag(D)) + 1e-8))
    L_norm = np.eye(n) - D_inv_sqrt @ A @ D_inv_sqrt

    # Compute eigenvector for smallest non-zero eigenvalue
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(L_norm)
        # Get second smallest eigenvalue (first is always 0)
        idx = np.argsort(eigenvalues)[1]
        scores = eigenvectors[:, idx]
    except:
        # Fallback: use simple win rate
        scores = Y.sum(axis=1) - Y.sum(axis=0)

    # Normalize to [0, 1]
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)

    return scores

# ============================================================================
# PER-ANSWER CALIBRATION
# ============================================================================

def per_answer_calibration_bt(predictions, features_dict, true_labels,
                               cal_predictions, cal_features_dict, cal_true_labels,
                               method='bradley-terry', num_comparisons_per_answer=None):
    """
    Perform calibration separately for each predicted answer (A, B, C, D)

    This is KEY: Among instances where the model predicted "A", use comparisons
    to determine which are more likely to actually be correct.

    Args:
        predictions: test set predictions
        features_dict: test set features
        true_labels: test set labels (only for evaluation)
        cal_predictions: calibration set predictions
        cal_features_dict: calibration set features
        cal_true_labels: calibration set labels
        method: 'bradley-terry' or 'spectral'

    Returns:
        calibrated_confidences: confidence scores for test set
    """
    calibrated_confidences = np.zeros(len(predictions))

    # Process each answer class separately
    for answer in range(4):  # A=0, B=1, C=2, D=3
        # Get instances that predicted this answer
        cal_mask = (cal_predictions == answer)
        test_mask = (predictions == answer)

        if cal_mask.sum() < 2:  # Need at least 2 instances
            # Fallback to max_prob
            if test_mask.sum() > 0:
                calibrated_confidences[test_mask] = features_dict['max_prob'][test_mask]
            continue

        # Extract features for this answer
        cal_features_subset = {k: v[cal_mask] for k, v in cal_features_dict.items()}
        cal_labels_subset = cal_true_labels[cal_mask]
        n_cal = cal_mask.sum()

        # Compute comparison scores
        cal_scores = compute_comparison_scores(cal_features_subset)

        # Generate sparse comparisons
        if num_comparisons_per_answer is None:
            num_comp = max(int(n_cal * np.log2(n_cal + 1)), n_cal)
        else:
            num_comp = num_comparisons_per_answer

        pairs = generate_sparse_comparisons(n_cal, num_comp, method='random')

        # Create comparison outcomes based on scores
        outcomes = [1 if cal_scores[i] > cal_scores[j] else 0 for i, j in pairs]

        # Fit model
        if method == 'bradley-terry':
            theta, bt_probs = fit_bradley_terry(pairs, outcomes, n_cal)
            cal_calibrated_probs = bt_probs
        else:  # spectral
            cal_calibrated_probs = spectral_ranking(pairs, outcomes, n_cal)

        # Map test instances to calibrated probabilities
        # For each test instance, find similar calibration instance and use its confidence
        if test_mask.sum() > 0:
            test_features_subset = {k: v[test_mask] for k, v in features_dict.items()}
            test_scores = compute_comparison_scores(test_features_subset)

            # For each test instance, find nearest neighbor in cal set
            for idx, test_score in enumerate(test_scores):
                # Find closest calibration score
                distances = np.abs(cal_scores - test_score)
                nearest_idx = np.argmin(distances)

                # Use calibrated probability from nearest neighbor
                calibrated_confidences[np.where(test_mask)[0][idx]] = cal_calibrated_probs[nearest_idx]

    return calibrated_confidences

# ============================================================================
# BASELINE: TEMPERATURE SCALING
# ============================================================================

def temperature_scaling(cal_logits, cal_labels, test_logits):
    """Standard temperature scaling baseline"""
    def nll_loss(temperature):
        temperature = max(temperature, 0.01)
        scaled_logits = cal_logits / temperature
        exp_logits = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        log_probs = np.log(probs[np.arange(len(cal_labels)), cal_labels] + 1e-12)
        return -np.mean(log_probs)

    result = minimize(nll_loss, x0=1.0, method='L-BFGS-B', bounds=[(0.01, 20.0)])
    optimal_temp = result.x[0]

    # Apply to test set
    scaled_logits = test_logits / optimal_temp
    probs = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
    probs = probs / np.sum(probs, axis=1, keepdims=True)

    return probs, optimal_temp

# ============================================================================
# MAIN EVALUATION
# ============================================================================

def main():
    print("="*80)
    print("COMPARISON-BASED CALIBRATION")
    print("="*80)

    # Load cached data (from previous notebook run)
    cache_file = "/Users/surajk610/Documents/transformers/calibration/cached_mmlu_data.pkl"

    if not os.path.exists(cache_file):
        print("ERROR: Cached data not found. Please run the data extraction first.")
        print("Expected file:", cache_file)
        return

    with open(cache_file, 'rb') as f:
        data = pickle.load(f)

    cal_data = data['cal']
    test_data = data['test']

    print(f"\nLoaded data:")
    print(f"  Cal:  {len(cal_data['predictions'])} samples")
    print(f"  Test: {len(test_data['predictions'])} samples")

    # ========================================================================
    # BASELINE: Temperature Scaling
    # ========================================================================
    print("\n" + "="*80)
    print("BASELINE: Temperature Scaling")
    print("="*80)

    temp_probs, optimal_temp = temperature_scaling(
        cal_data['logits'], cal_data['true_labels'], test_data['logits']
    )

    temp_metrics = compute_all_metrics(
        np.argmax(temp_probs, axis=1),
        np.max(temp_probs, axis=1),
        test_data['true_labels']
    )

    print(f"\nOptimal Temperature: {optimal_temp:.2f}")
    print(f"  Accuracy:       {temp_metrics['accuracy']:.3f}")
    print(f"  Avg Confidence: {temp_metrics['avg_confidence']:.3f}")
    print(f"  Brier Score:    {temp_metrics['brier']:.3f}")
    print(f"  ECE-L1:         {temp_metrics['ece_l1']:.3f}")
    print(f"  ECE-L2:         {temp_metrics['ece_l2']:.3f}")
    print(f"  MCE:            {temp_metrics['mce']:.3f}")

    # ========================================================================
    # METHOD 1: Bradley-Terry with Per-Answer Calibration
    # ========================================================================
    print("\n" + "="*80)
    print("METHOD 1: Bradley-Terry with Per-Answer Calibration")
    print("="*80)

    bt_confidences = per_answer_calibration_bt(
        test_data['predictions'],
        test_data['features'],
        test_data['true_labels'],
        cal_data['predictions'],
        cal_data['features'],
        cal_data['true_labels'],
        method='bradley-terry'
    )

    bt_metrics = compute_all_metrics(
        test_data['predictions'],
        bt_confidences,
        test_data['true_labels']
    )

    print(f"\nBradley-Terry Results:")
    print(f"  Accuracy:       {bt_metrics['accuracy']:.3f}")
    print(f"  Avg Confidence: {bt_metrics['avg_confidence']:.3f}")
    print(f"  Brier Score:    {bt_metrics['brier']:.3f}")
    print(f"  ECE-L1:         {bt_metrics['ece_l1']:.3f}")
    print(f"  ECE-L2:         {bt_metrics['ece_l2']:.3f}")
    print(f"  MCE:            {bt_metrics['mce']:.3f}")

    # ========================================================================
    # METHOD 2: Spectral Ranking with Per-Answer Calibration
    # ========================================================================
    print("\n" + "="*80)
    print("METHOD 2: Spectral Ranking with Per-Answer Calibration")
    print("="*80)

    spectral_confidences = per_answer_calibration_bt(
        test_data['predictions'],
        test_data['features'],
        test_data['true_labels'],
        cal_data['predictions'],
        cal_data['features'],
        cal_data['true_labels'],
        method='spectral'
    )

    spectral_metrics = compute_all_metrics(
        test_data['predictions'],
        spectral_confidences,
        test_data['true_labels']
    )

    print(f"\nSpectral Ranking Results:")
    print(f"  Accuracy:       {spectral_metrics['accuracy']:.3f}")
    print(f"  Avg Confidence: {spectral_metrics['avg_confidence']:.3f}")
    print(f"  Brier Score:    {spectral_metrics['brier']:.3f}")
    print(f"  ECE-L1:         {spectral_metrics['ece_l1']:.3f}")
    print(f"  ECE-L2:         {spectral_metrics['ece_l2']:.3f}")
    print(f"  MCE:            {spectral_metrics['mce']:.3f}")

    # ========================================================================
    # COMPARISON TABLE
    # ========================================================================
    print("\n" + "="*80)
    print("FINAL COMPARISON")
    print("="*80)

    print(f"\n{'Method':<40} {'ECE-L1':>10} {'Brier':>10} {'MCE':>10}")
    print("-" * 80)
    print(f"{'Temperature Scaling (baseline)':<40} {temp_metrics['ece_l1']:>10.3f} {temp_metrics['brier']:>10.3f} {temp_metrics['mce']:>10.3f}")
    print(f"{'Bradley-Terry (per-answer)':<40} {bt_metrics['ece_l1']:>10.3f} {bt_metrics['brier']:>10.3f} {bt_metrics['mce']:>10.3f}")
    print(f"{'Spectral Ranking (per-answer)':<40} {spectral_metrics['ece_l1']:>10.3f} {spectral_metrics['brier']:>10.3f} {spectral_metrics['mce']:>10.3f}")

    # Compute improvements
    print("\n" + "="*80)
    print("IMPROVEMENT OVER TEMPERATURE SCALING")
    print("="*80)

    bt_improvement = (temp_metrics['ece_l1'] - bt_metrics['ece_l1']) / temp_metrics['ece_l1'] * 100
    spectral_improvement = (temp_metrics['ece_l1'] - spectral_metrics['ece_l1']) / temp_metrics['ece_l1'] * 100

    print(f"\nBradley-Terry ECE-L1 improvement: {bt_improvement:+.1f}%")
    print(f"Spectral Ranking ECE-L1 improvement: {spectral_improvement:+.1f}%")

    if bt_improvement > 0 or spectral_improvement > 0:
        print("\n🎉 SUCCESS! Comparison-based calibration beats temperature scaling!")
    else:
        print("\n⚠️  Need to tune comparison oracle or use different features.")

if __name__ == "__main__":
    main()
