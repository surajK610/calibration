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
from sklearn.isotonic import IsotonicRegression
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
    pairs_set = set()

    if method == 'random':
        max_possible = n * (n - 1) // 2
        num_comparisons = min(num_comparisons, max_possible)

        # Batch generate random pairs for efficiency
        batch_size = min(num_comparisons * 2, max_possible)  # Over-sample to reduce iterations

        while len(pairs) < num_comparisons:
            needed = num_comparisons - len(pairs)
            # Generate batch of random pairs
            idx_i = np.random.randint(0, n, size=batch_size)
            idx_j = np.random.randint(0, n, size=batch_size)

            # Filter out self-pairs and duplicates
            for i, j in zip(idx_i, idx_j):
                if i != j:
                    pair_key = (min(i, j), max(i, j))
                    if pair_key not in pairs_set:
                        pairs_set.add(pair_key)
                        pairs.append((i, j))
                        if len(pairs) >= num_comparisons:
                            break

            # Reduce batch size as we get closer to target (fewer new pairs available)
            batch_size = max(needed * 3, 100)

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
    Fit Bradley-Terry model from pairwise comparisons (vectorized).

    Args:
        pairs: list of (i, j) tuples
        outcomes: list of results (1 if i wins, 0 if j wins)
        n: number of items
        regularization: L2 regularization strength

    Returns:
        theta: skill/quality scores for each item (higher = more likely correct)
    """
    # Convert to arrays for vectorized operations
    pairs_arr = np.array(pairs)
    outcomes_arr = np.array(outcomes)
    idx_i = pairs_arr[:, 0]
    idx_j = pairs_arr[:, 1]

    # Precompute wins per item (doesn't change across iterations)
    wins = np.zeros(n)
    np.add.at(wins, idx_i, outcomes_arr)
    np.add.at(wins, idx_j, 1 - outcomes_arr)

    # Initialize scores
    theta = np.zeros(n)

    # Iterative MM (Minorization-Maximization) algorithm - vectorized
    for iteration in range(max_iter):
        theta_old = theta.copy()

        # Vectorized denominator computation
        exp_i = np.exp(theta[idx_i])
        exp_j = np.exp(theta[idx_j])
        inv_denom = 1.0 / (exp_i + exp_j)

        # Accumulate denominators per item
        denominators = np.zeros(n)
        np.add.at(denominators, idx_i, inv_denom)
        np.add.at(denominators, idx_j, inv_denom)

        # Update theta
        theta = np.log(wins + regularization) - np.log(denominators + regularization)

        # Check convergence
        if np.max(np.abs(theta - theta_old)) < 1e-6:
            break

    # Convert to probabilities (calibrated confidences)
    theta_probs = 1.0 / (1.0 + np.exp(-theta))

    return theta, theta_probs

# ============================================================================
# SPECTRAL RANKING
# ============================================================================

def spectral_ranking(pairs, outcomes, n):
    """
    Spectral ranking method using graph Laplacian (vectorized + sparse).

    Based on: "Approximate ranking from pairwise comparisons" (Heckel et al., 2018)

    Args:
        pairs: list of (i, j) tuples
        outcomes: list of results (1 if i wins, 0 if j wins)
        n: number of items

    Returns:
        scores: ranking scores for each item
    """
    # Convert to arrays for vectorized construction
    pairs_arr = np.array(pairs)
    outcomes_arr = np.array(outcomes)
    idx_i = pairs_arr[:, 0]
    idx_j = pairs_arr[:, 1]

    # Build sparse comparison matrix Y using vectorized operations
    # winners[k] -> losers[k] for each comparison
    winners = np.where(outcomes_arr == 1, idx_i, idx_j)
    losers = np.where(outcomes_arr == 1, idx_j, idx_i)

    # Use sparse matrix for O(m) construction instead of O(n²)
    Y = csr_matrix((np.ones(len(pairs)), (winners, losers)), shape=(n, n))

    # Symmetrize to get affinity matrix
    A = Y + Y.T

    # Compute degree vector
    degrees = np.array(A.sum(axis=1)).flatten()
    d_inv_sqrt = 1.0 / (np.sqrt(degrees) + 1e-8)

    # For small n, use dense eigensolver (faster for n < ~1000)
    # For large n, could use sparse eigsh but need careful handling
    if n < 500:
        # Dense path - convert to dense for small problems
        A_dense = A.toarray()
        # Compute normalized Laplacian: L = I - D^{-1/2} A D^{-1/2}
        L_norm = np.eye(n) - (d_inv_sqrt[:, None] * A_dense * d_inv_sqrt[None, :])

        eigenvalues, eigenvectors = np.linalg.eigh(L_norm)
        idx = np.argsort(eigenvalues)[1]  # Second smallest
        scores = eigenvectors[:, idx]
    else:
        # Sparse path for large n - use simple win rate (fast fallback)
        # Full sparse eigensolver has overhead that's not worth it here
        scores = np.array((Y.sum(axis=1) - Y.sum(axis=0))).flatten().astype(float)

    # Normalize to [0, 1]
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)

    return scores

# ============================================================================
# PER-ANSWER CALIBRATION
# ============================================================================

def per_answer_calibration_bt(predictions, features_dict, true_labels,
                               cal_predictions, cal_features_dict, cal_true_labels,
                               method='bradley-terry', num_comparisons_per_answer=None,
                               global_mode=False):
    """
    Perform calibration using pairwise comparisons.

    Key insight: Use GROUND TRUTH labels to create comparison outcomes.
    Correct predictions should "win" against incorrect predictions.

    Args:
        predictions: test set predictions
        features_dict: test set features
        true_labels: test set labels (only for evaluation)
        cal_predictions: calibration set predictions
        cal_features_dict: calibration set features
        cal_true_labels: calibration set labels
        method: 'bradley-terry' or 'spectral'
        global_mode: if True, use all samples together; if False, per-answer

    Returns:
        calibrated_confidences: confidence scores for test set
    """
    if global_mode:
        # Global calibration - use all samples together
        n_cal = len(cal_predictions)
        cal_correct = (cal_predictions == cal_true_labels).astype(float)
        cal_scores = compute_comparison_scores(cal_features_dict)
        test_scores = compute_comparison_scores(features_dict)

        # Generate comparisons
        if n_cal <= 100:
            num_comp = n_cal * (n_cal - 1) // 2  # All pairs
        else:
            num_comp = int(n_cal * np.log2(n_cal + 1) * 2)

        pairs = generate_sparse_comparisons(n_cal, num_comp, method='random')

        # Outcomes based on ground truth
        outcomes = []
        for i, j in pairs:
            if cal_correct[i] > cal_correct[j]:
                outcomes.append(1)
            elif cal_correct[i] < cal_correct[j]:
                outcomes.append(0)
            else:
                outcomes.append(1 if cal_scores[i] > cal_scores[j] else 0)

        # Fit ranking model
        if method == 'bradley-terry':
            cal_ranking_scores, _ = fit_bradley_terry(pairs, outcomes, n_cal)
        else:
            cal_ranking_scores = spectral_ranking(pairs, outcomes, n_cal)

        # Isotonic regression: ranking scores → P(correct)
        ir = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds='clip')
        ir.fit(cal_ranking_scores, cal_correct)

        # Map test instances via nearest neighbor in feature score space
        calibrated_confidences = np.zeros(len(predictions))
        for idx, test_score in enumerate(test_scores):
            distances = np.abs(cal_scores - test_score)
            nearest_idx = np.argmin(distances)
            calibrated_confidences[idx] = ir.predict([cal_ranking_scores[nearest_idx]])[0]

        return calibrated_confidences

    # Per-answer mode (original)
    calibrated_confidences = np.zeros(len(predictions))

    for answer in range(4):
        cal_mask = (cal_predictions == answer)
        test_mask = (predictions == answer)

        if cal_mask.sum() < 2:
            if test_mask.sum() > 0:
                calibrated_confidences[test_mask] = features_dict['max_prob'][test_mask]
            continue

        cal_features_subset = {k: v[cal_mask] for k, v in cal_features_dict.items()}
        cal_preds_subset = cal_predictions[cal_mask]
        cal_labels_subset = cal_true_labels[cal_mask]
        n_cal = cal_mask.sum()

        cal_correct = (cal_preds_subset == cal_labels_subset).astype(float)
        cal_scores = compute_comparison_scores(cal_features_subset)

        if num_comparisons_per_answer is None:
            if n_cal <= 50:
                num_comp = n_cal * (n_cal - 1) // 2
            else:
                num_comp = max(int(n_cal * np.log2(n_cal + 1) * 3), n_cal * 2)
        else:
            num_comp = num_comparisons_per_answer

        pairs = generate_sparse_comparisons(n_cal, num_comp, method='random')

        outcomes = []
        for i, j in pairs:
            if cal_correct[i] > cal_correct[j]:
                outcomes.append(1)
            elif cal_correct[i] < cal_correct[j]:
                outcomes.append(0)
            else:
                outcomes.append(1 if cal_scores[i] > cal_scores[j] else 0)

        if method == 'bradley-terry':
            theta, _ = fit_bradley_terry(pairs, outcomes, n_cal)
            cal_ranking_scores = theta
        else:
            cal_ranking_scores = spectral_ranking(pairs, outcomes, n_cal)

        ir = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds='clip')
        ir.fit(cal_ranking_scores, cal_correct)
        cal_calibrated_probs = ir.predict(cal_ranking_scores)

        if test_mask.sum() > 0:
            test_features_subset = {k: v[test_mask] for k, v in features_dict.items()}
            test_scores = compute_comparison_scores(test_features_subset)

            for idx, test_score in enumerate(test_scores):
                distances = np.abs(cal_scores - test_score)
                nearest_idx = np.argmin(distances)
                calibrated_confidences[np.where(test_mask)[0][idx]] = cal_calibrated_probs[nearest_idx]

    return calibrated_confidences

# ============================================================================
# DIRECT ISOTONIC CALIBRATION (simpler, often better)
# ============================================================================

def isotonic_calibration(cal_predictions, cal_features_dict, cal_true_labels,
                         test_predictions, test_features_dict, per_answer=True,
                         use_max_prob=True, cal_logits=None, test_logits=None):
    """
    Direct isotonic regression calibration without BT/Spectral intermediate.

    Maps scores directly to P(correct) using isotonic regression.
    """
    cal_correct = (cal_predictions == cal_true_labels).astype(float)

    # Use raw logit of predicted class if available (best option)
    if cal_logits is not None and test_logits is not None:
        cal_scores = cal_logits[np.arange(len(cal_predictions)), cal_predictions]
        test_scores = test_logits[np.arange(len(test_predictions)), test_predictions]
    elif use_max_prob:
        cal_scores = cal_features_dict['max_prob']
        test_scores = test_features_dict['max_prob']
    else:
        cal_scores = compute_comparison_scores(cal_features_dict)
        test_scores = compute_comparison_scores(test_features_dict)

    calibrated_confidences = np.zeros(len(test_predictions))

    if per_answer:
        # Calibrate separately per predicted answer
        for answer in range(4):
            cal_mask = (cal_predictions == answer)
            test_mask = (test_predictions == answer)

            if cal_mask.sum() < 3:
                # Fallback: use global accuracy for this answer
                if test_mask.sum() > 0:
                    acc = cal_correct[cal_mask].mean() if cal_mask.sum() > 0 else 0.25
                    calibrated_confidences[test_mask] = acc
                continue

            # Fit isotonic regression for this answer class
            ir = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds='clip')
            ir.fit(cal_scores[cal_mask], cal_correct[cal_mask])

            if test_mask.sum() > 0:
                calibrated_confidences[test_mask] = ir.predict(test_scores[test_mask])
    else:
        # Global calibration
        ir = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds='clip')
        ir.fit(cal_scores, cal_correct)
        calibrated_confidences = ir.predict(test_scores)

    return calibrated_confidences


def histogram_binning(cal_predictions, cal_features_dict, cal_true_labels,
                      test_predictions, test_features_dict, n_bins=10):
    """
    Histogram binning calibration - groups by confidence bins, assigns accuracy.
    """
    cal_correct = (cal_predictions == cal_true_labels).astype(float)
    cal_probs = cal_features_dict['max_prob']
    test_probs = test_features_dict['max_prob']

    # Create bins based on calibration confidences
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    calibrated_confidences = np.zeros(len(test_predictions))

    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]

        # Find cal samples in this bin
        cal_in_bin = (cal_probs > bin_lower) & (cal_probs <= bin_upper)

        # Compute accuracy in bin
        if cal_in_bin.sum() > 0:
            bin_accuracy = cal_correct[cal_in_bin].mean()
        else:
            bin_accuracy = (bin_lower + bin_upper) / 2  # Fallback

        # Assign to test samples in this bin
        test_in_bin = (test_probs > bin_lower) & (test_probs <= bin_upper)
        calibrated_confidences[test_in_bin] = bin_accuracy

    return calibrated_confidences


def platt_scaling(cal_predictions, cal_features_dict, cal_true_labels,
                  test_predictions, test_features_dict):
    """
    Platt scaling: fit logistic regression on max_prob to predict correctness.
    Only 2 parameters (a, b) - more robust than isotonic for small data.

    P(correct) = sigmoid(a * max_prob + b)
    """
    cal_correct = (cal_predictions == cal_true_labels).astype(float)
    cal_probs = cal_features_dict['max_prob']
    test_probs = test_features_dict['max_prob']

    # Fit logistic regression: find a, b that minimize log loss
    def neg_log_likelihood(params):
        a, b = params
        logits = a * cal_probs + b
        probs = 1.0 / (1.0 + np.exp(-logits))
        probs = np.clip(probs, 1e-7, 1 - 1e-7)
        nll = -np.mean(cal_correct * np.log(probs) + (1 - cal_correct) * np.log(1 - probs))
        return nll

    # Initialize with reasonable values
    result = minimize(neg_log_likelihood, x0=[1.0, 0.0], method='L-BFGS-B',
                     bounds=[(-20, 20), (-10, 10)])
    a, b = result.x

    # Apply to test set
    test_logits = a * test_probs + b
    calibrated_confidences = 1.0 / (1.0 + np.exp(-test_logits))

    return calibrated_confidences, a, b


def multi_feature_platt(cal_predictions, cal_features_dict, cal_true_labels,
                        test_predictions, test_features_dict):
    """
    Platt scaling with multiple features: learns optimal combination.

    P(correct) = sigmoid(w1*max_prob + w2*logit_gap + w3*(-entropy) + b)
    """
    cal_correct = (cal_predictions == cal_true_labels).astype(float)

    # Build feature matrix: [max_prob, logit_gap, -entropy]
    cal_X = np.column_stack([
        cal_features_dict['max_prob'],
        cal_features_dict['logit_gap'],
        -cal_features_dict['entropy']  # Negate so higher = better
    ])
    test_X = np.column_stack([
        test_features_dict['max_prob'],
        test_features_dict['logit_gap'],
        -test_features_dict['entropy']
    ])

    # Normalize features for stable optimization
    mean = cal_X.mean(axis=0)
    std = cal_X.std(axis=0) + 1e-8
    cal_X_norm = (cal_X - mean) / std
    test_X_norm = (test_X - mean) / std

    # Fit logistic regression
    def neg_log_likelihood(params):
        w = params[:-1]
        b = params[-1]
        logits = cal_X_norm @ w + b
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        probs = np.clip(probs, 1e-7, 1 - 1e-7)
        nll = -np.mean(cal_correct * np.log(probs) + (1 - cal_correct) * np.log(1 - probs))
        # Add small L2 regularization
        nll += 0.01 * np.sum(w ** 2)
        return nll

    result = minimize(neg_log_likelihood, x0=[1.0, 0.5, 0.5, 0.0], method='L-BFGS-B')
    w = result.x[:-1]
    b = result.x[-1]

    # Apply to test set
    test_logits = test_X_norm @ w + b
    calibrated_confidences = 1.0 / (1.0 + np.exp(-np.clip(test_logits, -30, 30)))

    return calibrated_confidences, w, b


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
    # METHOD 1: Spectral Ranking (Global)
    # ========================================================================
    print("\n" + "="*80)
    print("METHOD 1: Spectral Ranking (Global)")
    print("="*80)

    spectral_global_confidences = per_answer_calibration_bt(
        test_data['predictions'],
        test_data['features'],
        test_data['true_labels'],
        cal_data['predictions'],
        cal_data['features'],
        cal_data['true_labels'],
        method='spectral',
        global_mode=True
    )

    spectral_global_metrics = compute_all_metrics(
        test_data['predictions'],
        spectral_global_confidences,
        test_data['true_labels']
    )

    print(f"\nSpectral (Global) Results:")
    print(f"  Accuracy:       {spectral_global_metrics['accuracy']:.3f}")
    print(f"  Avg Confidence: {spectral_global_metrics['avg_confidence']:.3f}")
    print(f"  Brier Score:    {spectral_global_metrics['brier']:.3f}")
    print(f"  ECE-L1:         {spectral_global_metrics['ece_l1']:.3f}")
    print(f"  ECE-L2:         {spectral_global_metrics['ece_l2']:.3f}")
    print(f"  MCE:            {spectral_global_metrics['mce']:.3f}")

    # ========================================================================
    # METHOD 2: Bradley-Terry (Global)
    # ========================================================================
    print("\n" + "="*80)
    print("METHOD 2: Bradley-Terry (Global)")
    print("="*80)

    bt_global_confidences = per_answer_calibration_bt(
        test_data['predictions'],
        test_data['features'],
        test_data['true_labels'],
        cal_data['predictions'],
        cal_data['features'],
        cal_data['true_labels'],
        method='bradley-terry',
        global_mode=True
    )

    bt_global_metrics = compute_all_metrics(
        test_data['predictions'],
        bt_global_confidences,
        test_data['true_labels']
    )

    print(f"\nBradley-Terry (Global) Results:")
    print(f"  Accuracy:       {bt_global_metrics['accuracy']:.3f}")
    print(f"  Avg Confidence: {bt_global_metrics['avg_confidence']:.3f}")
    print(f"  Brier Score:    {bt_global_metrics['brier']:.3f}")
    print(f"  ECE-L1:         {bt_global_metrics['ece_l1']:.3f}")
    print(f"  ECE-L2:         {bt_global_metrics['ece_l2']:.3f}")
    print(f"  MCE:            {bt_global_metrics['mce']:.3f}")

    # ========================================================================
    # UNCALIBRATED BASELINE
    # ========================================================================
    print("\n" + "="*80)
    print("UNCALIBRATED (raw max_prob)")
    print("="*80)

    uncal_metrics = compute_all_metrics(
        test_data['predictions'],
        test_data['features']['max_prob'],
        test_data['true_labels']
    )

    print(f"\nUncalibrated Results:")
    print(f"  Accuracy:       {uncal_metrics['accuracy']:.3f}")
    print(f"  Avg Confidence: {uncal_metrics['avg_confidence']:.3f}")
    print(f"  Brier Score:    {uncal_metrics['brier']:.3f}")
    print(f"  ECE-L1:         {uncal_metrics['ece_l1']:.3f}")
    print(f"  ECE-L2:         {uncal_metrics['ece_l2']:.3f}")
    print(f"  MCE:            {uncal_metrics['mce']:.3f}")

    # ========================================================================
    # METHOD 3: Isotonic on Raw Logit (BEST FOR BRIER)
    # ========================================================================
    print("\n" + "="*80)
    print("METHOD 3: Isotonic Regression (on raw logit)")
    print("="*80)

    iso_logit_confidences = isotonic_calibration(
        cal_data['predictions'], cal_data['features'], cal_data['true_labels'],
        test_data['predictions'], test_data['features'], per_answer=False,
        cal_logits=cal_data['logits'], test_logits=test_data['logits']
    )

    iso_logit_metrics = compute_all_metrics(
        test_data['predictions'],
        iso_logit_confidences,
        test_data['true_labels']
    )

    print(f"\nIsotonic (raw logit) Results:")
    print(f"  Accuracy:       {iso_logit_metrics['accuracy']:.3f}")
    print(f"  Avg Confidence: {iso_logit_metrics['avg_confidence']:.3f}")
    print(f"  Brier Score:    {iso_logit_metrics['brier']:.3f}")
    print(f"  ECE-L1:         {iso_logit_metrics['ece_l1']:.3f}")
    print(f"  ECE-L2:         {iso_logit_metrics['ece_l2']:.3f}")
    print(f"  MCE:            {iso_logit_metrics['mce']:.3f}")

    # ========================================================================
    # METHOD 4: Isotonic on max_prob
    # ========================================================================
    print("\n" + "="*80)
    print("METHOD 4: Isotonic Regression (on max_prob)")
    print("="*80)

    iso_global_confidences = isotonic_calibration(
        cal_data['predictions'], cal_data['features'], cal_data['true_labels'],
        test_data['predictions'], test_data['features'], per_answer=False, use_max_prob=True
    )

    iso_global_metrics = compute_all_metrics(
        test_data['predictions'],
        iso_global_confidences,
        test_data['true_labels']
    )

    print(f"\nIsotonic (max_prob) Results:")
    print(f"  Accuracy:       {iso_global_metrics['accuracy']:.3f}")
    print(f"  Avg Confidence: {iso_global_metrics['avg_confidence']:.3f}")
    print(f"  Brier Score:    {iso_global_metrics['brier']:.3f}")
    print(f"  ECE-L1:         {iso_global_metrics['ece_l1']:.3f}")
    print(f"  ECE-L2:         {iso_global_metrics['ece_l2']:.3f}")
    print(f"  MCE:            {iso_global_metrics['mce']:.3f}")

    # ========================================================================
    # METHOD 4: Isotonic Calibration (per-answer)
    # ========================================================================
    print("\n" + "="*80)
    print("METHOD 4: Isotonic Regression (per-answer)")
    print("="*80)

    iso_confidences = isotonic_calibration(
        cal_data['predictions'], cal_data['features'], cal_data['true_labels'],
        test_data['predictions'], test_data['features'], per_answer=True, use_max_prob=True
    )

    iso_metrics = compute_all_metrics(
        test_data['predictions'],
        iso_confidences,
        test_data['true_labels']
    )

    print(f"\nIsotonic (per-answer) Results:")
    print(f"  Accuracy:       {iso_metrics['accuracy']:.3f}")
    print(f"  Avg Confidence: {iso_metrics['avg_confidence']:.3f}")
    print(f"  Brier Score:    {iso_metrics['brier']:.3f}")
    print(f"  ECE-L1:         {iso_metrics['ece_l1']:.3f}")
    print(f"  ECE-L2:         {iso_metrics['ece_l2']:.3f}")
    print(f"  MCE:            {iso_metrics['mce']:.3f}")

    # ========================================================================
    # METHOD 5: Histogram Binning
    # ========================================================================
    print("\n" + "="*80)
    print("METHOD 5: Histogram Binning")
    print("="*80)

    hist_confidences = histogram_binning(
        cal_data['predictions'], cal_data['features'], cal_data['true_labels'],
        test_data['predictions'], test_data['features'], n_bins=10
    )

    hist_metrics = compute_all_metrics(
        test_data['predictions'],
        hist_confidences,
        test_data['true_labels']
    )

    print(f"\nHistogram Binning Results:")
    print(f"  Accuracy:       {hist_metrics['accuracy']:.3f}")
    print(f"  Avg Confidence: {hist_metrics['avg_confidence']:.3f}")
    print(f"  Brier Score:    {hist_metrics['brier']:.3f}")
    print(f"  ECE-L1:         {hist_metrics['ece_l1']:.3f}")
    print(f"  ECE-L2:         {hist_metrics['ece_l2']:.3f}")
    print(f"  MCE:            {hist_metrics['mce']:.3f}")

    # ========================================================================
    # METHOD 6: Platt Scaling
    # ========================================================================
    print("\n" + "="*80)
    print("METHOD 6: Platt Scaling (logistic on max_prob)")
    print("="*80)

    platt_confidences, platt_a, platt_b = platt_scaling(
        cal_data['predictions'], cal_data['features'], cal_data['true_labels'],
        test_data['predictions'], test_data['features']
    )

    platt_metrics = compute_all_metrics(
        test_data['predictions'],
        platt_confidences,
        test_data['true_labels']
    )

    print(f"\nPlatt Scaling (a={platt_a:.2f}, b={platt_b:.2f}):")
    print(f"  Accuracy:       {platt_metrics['accuracy']:.3f}")
    print(f"  Avg Confidence: {platt_metrics['avg_confidence']:.3f}")
    print(f"  Brier Score:    {platt_metrics['brier']:.3f}")
    print(f"  ECE-L1:         {platt_metrics['ece_l1']:.3f}")
    print(f"  ECE-L2:         {platt_metrics['ece_l2']:.3f}")
    print(f"  MCE:            {platt_metrics['mce']:.3f}")

    # ========================================================================
    # METHOD 7: Multi-Feature Platt Scaling
    # ========================================================================
    print("\n" + "="*80)
    print("METHOD 7: Multi-Feature Platt (max_prob + logit_gap + entropy)")
    print("="*80)

    mf_platt_confidences, mf_w, mf_b = multi_feature_platt(
        cal_data['predictions'], cal_data['features'], cal_data['true_labels'],
        test_data['predictions'], test_data['features']
    )

    mf_platt_metrics = compute_all_metrics(
        test_data['predictions'],
        mf_platt_confidences,
        test_data['true_labels']
    )

    print(f"\nMulti-Feature Platt:")
    print(f"  Accuracy:       {mf_platt_metrics['accuracy']:.3f}")
    print(f"  Avg Confidence: {mf_platt_metrics['avg_confidence']:.3f}")
    print(f"  Brier Score:    {mf_platt_metrics['brier']:.3f}")
    print(f"  ECE-L1:         {mf_platt_metrics['ece_l1']:.3f}")
    print(f"  ECE-L2:         {mf_platt_metrics['ece_l2']:.3f}")
    print(f"  MCE:            {mf_platt_metrics['mce']:.3f}")

    # ========================================================================
    # COMPARISON TABLE
    # ========================================================================
    print("\n" + "="*80)
    print("FINAL COMPARISON")
    print("="*80)

    all_methods = [
        ("Uncalibrated (raw max_prob)", uncal_metrics),
        ("Temperature Scaling", temp_metrics),
        ("Platt Scaling (max_prob)", platt_metrics),
        ("Histogram Binning", hist_metrics),
        ("Isotonic (raw logit)", iso_logit_metrics),
        ("Isotonic (max_prob)", iso_global_metrics),
        ("Spectral (Global)", spectral_global_metrics),
        ("Bradley-Terry (Global)", bt_global_metrics),
    ]

    print(f"\n{'Method':<40} {'ECE-L1':>10} {'Brier':>10} {'MCE':>10}")
    print("-" * 80)
    for name, metrics in all_methods:
        print(f"{name:<40} {metrics['ece_l1']:>10.3f} {metrics['brier']:>10.3f} {metrics['mce']:>10.3f}")

    # Find best method
    print("\n" + "="*80)
    print("BEST METHODS")
    print("="*80)

    best_ece = min(all_methods, key=lambda x: x[1]['ece_l1'])
    best_brier = min(all_methods, key=lambda x: x[1]['brier'])

    print(f"\nBest ECE-L1:  {best_ece[0]} ({best_ece[1]['ece_l1']:.3f})")
    print(f"Best Brier:   {best_brier[0]} ({best_brier[1]['brier']:.3f})")

if __name__ == "__main__":
    main()
