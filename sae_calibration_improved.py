"""
Improved SAE-Based Calibration using insights from:
"LLMs Know More Than They Show: On the Intrinsic Representation of LLM Hallucinations"
(arXiv:2410.02707, ICLR 2025)

Key insights applied:
1. Truthfulness signals concentrate in specific tokens (answer tokens)
2. Middle-to-later layers have stronger truthfulness encoding
3. Probing classifiers on internal representations detect errors
4. Multi-layer, multi-token analysis improves detection

Author: Claude
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sae_lens import SAE
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# Configuration
# ============================================================================

CONFIG = {
    'model_name': 'google/gemma-2b-it',
    'sae_release': 'gemma-2b-res-jb',
    'sae_layers': [8, 10, 12, 14, 16],  # Multiple layers for analysis
    'subjects': ['abstract_algebra', 'anatomy', 'astronomy', 'college_chemistry'],
    'max_train': 80,
    'max_cal': 60,
    'max_test': 100,
    'device': 'mps' if torch.backends.mps.is_available() else 'cpu'
}


# ============================================================================
# Utility Functions
# ============================================================================

def format_prompt(question, choices):
    return f"""Question: {question}

A. {choices[0]}
B. {choices[1]}
C. {choices[2]}
D. {choices[3]}

Answer:"""


def logits_to_probs(logits):
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)


def compute_ece(confs, correct, n_bins=10):
    bin_bounds = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (confs > bin_bounds[i]) & (confs <= bin_bounds[i+1])
        if np.sum(in_bin) > 0:
            acc = np.mean(correct[in_bin])
            conf = np.mean(confs[in_bin])
            ece += np.mean(in_bin) * np.abs(acc - conf)
    return ece


def compute_metrics(preds, confs, labels):
    correct = (preds == labels).astype(float)
    return {
        'accuracy': np.mean(correct),
        'avg_conf': np.mean(confs),
        'brier': np.mean((confs - correct) ** 2),
        'ece': compute_ece(confs, correct)
    }


# ============================================================================
# Multi-Layer SAE Feature Extraction (Key insight from paper)
# ============================================================================

class MultiLayerSAEExtractor:
    """
    Extract SAE features from multiple layers and token positions.

    Key insight from paper: "truthfulness information is concentrated in
    specific tokens" and "middle to later layers often yield the most
    effective probing results"
    """

    def __init__(self, model, tokenizer, sae_release, layers, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.layers = layers

        # Load SAEs for each layer
        print(f"Loading SAEs for layers {layers}...")
        self.saes = {}
        for layer in layers:
            try:
                sae, _, _ = SAE.from_pretrained(
                    release=sae_release,
                    sae_id=f"blocks.{layer}.hook_resid_post",
                    device='cpu'
                )
                self.saes[layer] = sae.to(device)
                print(f"  Layer {layer}: loaded (d_sae={sae.cfg.d_sae})")
            except Exception as e:
                print(f"  Layer {layer}: failed ({e})")

        # Get choice token IDs
        self.choice_tokens = {
            'A': tokenizer.encode('A', add_special_tokens=False)[0],
            'B': tokenizer.encode('B', add_special_tokens=False)[0],
            'C': tokenizer.encode('C', add_special_tokens=False)[0],
            'D': tokenizer.encode('D', add_special_tokens=False)[0],
        }

    def extract(self, prompt):
        """
        Extract features from multiple layers and positions.

        Returns:
            - logits: answer choice logits [4]
            - layer_features: dict mapping layer -> SAE features
            - token_positions: features at different positions
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        seq_len = inputs['input_ids'].shape[1]

        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)

            # Get answer logits
            last_logits = outputs.logits[0, -1, :]
            choice_logits = np.array([
                last_logits[self.choice_tokens['A']].item(),
                last_logits[self.choice_tokens['B']].item(),
                last_logits[self.choice_tokens['C']].item(),
                last_logits[self.choice_tokens['D']].item()
            ])

            # Extract features from multiple layers and positions
            # Key insight: answer token position contains concentrated truthfulness info
            layer_features = {}

            for layer in self.layers:
                if layer not in self.saes:
                    continue

                hidden = outputs.hidden_states[layer][0]  # [seq_len, d_model]
                sae = self.saes[layer]

                # Position 1: Last token (answer position)
                last_token_hidden = hidden[-1, :]
                last_sae = sae.encode(last_token_hidden.unsqueeze(0).float())[0]

                # Position 2: Second-to-last token (before answer)
                prev_token_hidden = hidden[-2, :] if seq_len > 1 else hidden[-1, :]
                prev_sae = sae.encode(prev_token_hidden.unsqueeze(0).float())[0]

                # Position 3: Question end (around "Answer:" token)
                # Approximate as position at 90% of sequence
                q_pos = int(seq_len * 0.9)
                q_hidden = hidden[q_pos, :]
                q_sae = sae.encode(q_hidden.unsqueeze(0).float())[0]

                layer_features[layer] = {
                    'last': last_sae.cpu().numpy(),
                    'prev': prev_sae.cpu().numpy(),
                    'question_end': q_sae.cpu().numpy()
                }

            return choice_logits, layer_features


def compute_sae_statistics(sae_features):
    """Compute interpretable statistics from SAE activations."""
    nonzero = sae_features > 0
    return {
        'sparsity': np.mean(nonzero),
        'l1_norm': np.sum(np.abs(sae_features)),
        'max_act': np.max(sae_features),
        'mean_act': np.mean(sae_features[nonzero]) if np.any(nonzero) else 0,
        'num_active': np.sum(nonzero),
        'top10_sum': np.sum(np.sort(sae_features)[-10:]),
        'entropy': -np.sum(sae_features[nonzero] * np.log(sae_features[nonzero] + 1e-10)) if np.any(nonzero) else 0
    }


# ============================================================================
# Multi-Layer Truthfulness Probing (Key technique from paper)
# ============================================================================

class TruthfulnessProbe:
    """
    Probe internal representations to predict correctness.

    Key insight from paper: "probing classifiers to discover and utilize
    truthfulness features" with focus on "exact answer tokens"
    """

    def __init__(self, layers):
        self.layers = layers
        self.probes = {}  # One probe per layer
        self.scalers = {}
        self.layer_weights = None

    def prepare_features(self, layer_features_list, position='last'):
        """Prepare features from a specific position across all layers."""
        all_features = []

        for layer in self.layers:
            layer_stats = []
            for sample_features in layer_features_list:
                if layer in sample_features:
                    sae_acts = sample_features[layer][position]
                    stats = compute_sae_statistics(sae_acts)
                    layer_stats.append([
                        stats['sparsity'],
                        stats['l1_norm'],
                        stats['max_act'],
                        stats['mean_act'],
                        stats['num_active'],
                        stats['top10_sum'],
                        stats['entropy']
                    ])
                else:
                    layer_stats.append([0] * 7)

            all_features.append(np.array(layer_stats))

        # Concatenate features from all layers
        return np.hstack(all_features)

    def train(self, layer_features_list, correct_labels, positions=['last', 'prev', 'question_end']):
        """
        Train probes on multiple positions and learn optimal combination.
        """
        print("Training truthfulness probes...")

        position_probs = {}

        for pos in positions:
            features = self.prepare_features(layer_features_list, position=pos)

            # Normalize
            scaler = StandardScaler()
            features_norm = scaler.fit_transform(features)
            self.scalers[pos] = scaler

            # Train logistic regression probe
            probe = LogisticRegression(C=0.1, max_iter=1000)
            probe.fit(features_norm, correct_labels)
            self.probes[pos] = probe

            # Get predicted probabilities
            probs = probe.predict_proba(features_norm)[:, 1]
            position_probs[pos] = probs

            # Evaluate
            ece = compute_ece(probs, correct_labels.astype(float))
            print(f"  Position '{pos}': ECE={ece:.4f}")

        # Learn optimal weights for combining positions
        # Key insight: different positions may be informative for different error types
        def loss_fn(weights):
            weights = np.abs(weights) / np.sum(np.abs(weights))
            combined = sum(w * position_probs[pos] for w, pos in zip(weights, positions))
            return compute_ece(combined, correct_labels.astype(float))

        result = minimize(loss_fn, np.ones(len(positions)) / len(positions), method='Nelder-Mead')
        self.position_weights = np.abs(result.x) / np.sum(np.abs(result.x))

        combined_probs = sum(w * position_probs[pos] for w, pos in zip(self.position_weights, positions))
        combined_ece = compute_ece(combined_probs, correct_labels.astype(float))
        print(f"  Combined (weights={self.position_weights.round(2)}): ECE={combined_ece:.4f}")

        return combined_probs

    def predict(self, layer_features_list, positions=['last', 'prev', 'question_end']):
        """Predict calibrated confidence using trained probes."""
        position_probs = {}

        for pos in positions:
            features = self.prepare_features(layer_features_list, position=pos)
            features_norm = self.scalers[pos].transform(features)
            probs = self.probes[pos].predict_proba(features_norm)[:, 1]
            position_probs[pos] = probs

        # Combine using learned weights
        combined = sum(w * position_probs[pos] for w, pos in zip(self.position_weights, positions))
        return combined


# ============================================================================
# Enhanced Calibrator with Multi-Layer SAE Features
# ============================================================================

class EnhancedSAECalibrator:
    """
    Combines temperature scaling with multi-layer SAE probing.

    Implements insights from the paper:
    1. Multi-layer analysis for robust truthfulness detection
    2. Token-specific probing (answer position focus)
    3. Learned combination of multiple signals
    """

    def __init__(self, layers):
        self.layers = layers
        self.probe = TruthfulnessProbe(layers)
        self.temp = None
        self.alpha = None  # Weight for probe vs temp scaling

    def fit(self, logits, labels, layer_features):
        """
        Fit the calibrator using both temperature scaling and SAE probing.
        """
        # Step 1: Find optimal temperature
        def nll_loss(T):
            T = max(T, 0.01)
            probs = logits_to_probs(logits / T)
            return -np.mean(np.log(probs[np.arange(len(labels)), labels] + 1e-12))

        from scipy.optimize import minimize_scalar
        result = minimize_scalar(nll_loss, bounds=(0.1, 100), method='bounded')
        self.temp = result.x
        print(f"Optimal temperature: {self.temp:.2f}")

        # Step 2: Get temp-scaled confidences
        temp_probs = logits_to_probs(logits / self.temp)
        temp_confs = np.max(temp_probs, axis=1)
        preds = np.argmax(temp_probs, axis=1)
        correct = (preds == labels).astype(int)

        temp_ece = compute_ece(temp_confs, correct.astype(float))
        print(f"Temperature scaling ECE: {temp_ece:.4f}")

        # Step 3: Train SAE probe
        probe_confs = self.probe.train(layer_features, correct)

        # Step 4: Learn optimal combination of temp scaling and probe
        def combined_loss(alpha):
            alpha = np.clip(alpha, 0, 1)
            combined = alpha * probe_confs + (1 - alpha) * temp_confs
            return compute_ece(combined, correct.astype(float))

        result = minimize_scalar(combined_loss, bounds=(0, 1), method='bounded')
        self.alpha = result.x

        combined_confs = self.alpha * probe_confs + (1 - self.alpha) * temp_confs
        combined_ece = compute_ece(combined_confs, correct.astype(float))
        print(f"Combined (alpha={self.alpha:.2f}): ECE={combined_ece:.4f}")

        return combined_confs

    def predict(self, logits, layer_features):
        """Generate calibrated confidences for new data."""
        # Temperature-scaled confidence
        temp_probs = logits_to_probs(logits / self.temp)
        temp_confs = np.max(temp_probs, axis=1)

        # Probe-based confidence
        probe_confs = self.probe.predict(layer_features)

        # Combine
        combined = self.alpha * probe_confs + (1 - self.alpha) * temp_confs
        return combined


# ============================================================================
# Main Execution
# ============================================================================

def main():
    print("=" * 70)
    print("IMPROVED SAE CALIBRATION")
    print("Using insights from 'LLMs Know More Than They Show' (arXiv:2410.02707)")
    print("=" * 70)

    device = CONFIG['device']
    print(f"\nDevice: {device}")

    # Load model
    print("\n[1/5] Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(CONFIG['model_name'])
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG['model_name'],
        torch_dtype=torch.float16,
        device_map=device,
        output_hidden_states=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    print(f"Loaded {CONFIG['model_name']}")

    # Initialize multi-layer extractor
    print("\n[2/5] Loading SAEs for multiple layers...")
    extractor = MultiLayerSAEExtractor(
        model, tokenizer,
        CONFIG['sae_release'],
        CONFIG['sae_layers'],
        device
    )

    # Load MMLU data
    print("\n[3/5] Loading MMLU data...")
    all_train, all_cal, all_test = [], [], []

    for subject in CONFIG['subjects']:
        dataset = load_dataset("cais/mmlu", subject, split='test')
        n = len(dataset)
        train_size = int(0.4 * n)
        cal_size = int(0.3 * n)

        all_train.extend([dict(s) for s in dataset.select(range(train_size))])
        all_cal.extend([dict(s) for s in dataset.select(range(train_size, train_size + cal_size))])
        all_test.extend([dict(s) for s in dataset.select(range(train_size + cal_size, n))])

    train_data = all_train[:CONFIG['max_train']]
    cal_data = all_cal[:CONFIG['max_cal']]
    test_data = all_test[:CONFIG['max_test']]
    print(f"Train: {len(train_data)}, Cal: {len(cal_data)}, Test: {len(test_data)}")

    # Extract features
    print("\n[4/5] Extracting multi-layer SAE features...")

    def extract_all(data_list, desc):
        logits_list = []
        labels_list = []
        features_list = []

        for sample in tqdm(data_list, desc=desc):
            prompt = format_prompt(sample['question'], sample['choices'])
            logits, layer_features = extractor.extract(prompt)

            logits_list.append(logits)
            labels_list.append(sample['answer'])
            features_list.append(layer_features)

        return np.array(logits_list), np.array(labels_list), features_list

    train_logits, train_labels, train_features = extract_all(train_data, "Train")
    cal_logits, cal_labels, cal_features = extract_all(cal_data, "Cal")
    test_logits, test_labels, test_features = extract_all(test_data, "Test")

    # Combine train and cal for fitting
    combined_logits = np.vstack([train_logits, cal_logits])
    combined_labels = np.concatenate([train_labels, cal_labels])
    combined_features = train_features + cal_features

    # Train enhanced calibrator
    print("\n[5/5] Training enhanced calibrator...")
    calibrator = EnhancedSAECalibrator(CONFIG['sae_layers'])
    calibrator.fit(combined_logits, combined_labels, combined_features)

    # Evaluate on test set
    print("\n" + "=" * 70)
    print("EVALUATION ON TEST SET")
    print("=" * 70)

    test_preds = np.argmax(test_logits, axis=1)
    test_correct = (test_preds == test_labels).astype(float)

    # Baseline: raw logits
    raw_probs = logits_to_probs(test_logits)
    raw_confs = np.max(raw_probs, axis=1)
    raw_metrics = compute_metrics(test_preds, raw_confs, test_labels)
    print(f"\nBaseline (raw logits): ECE={raw_metrics['ece']:.4f}")

    # Temperature scaling only
    temp_probs = logits_to_probs(test_logits / calibrator.temp)
    temp_confs = np.max(temp_probs, axis=1)
    temp_metrics = compute_metrics(test_preds, temp_confs, test_labels)
    print(f"Temperature scaling (T={calibrator.temp:.2f}): ECE={temp_metrics['ece']:.4f}")

    # Enhanced SAE calibration
    enhanced_confs = calibrator.predict(test_logits, test_features)
    enhanced_metrics = compute_metrics(test_preds, enhanced_confs, test_labels)
    print(f"Enhanced SAE calibration: ECE={enhanced_metrics['ece']:.4f}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    improvement = (1 - enhanced_metrics['ece'] / temp_metrics['ece']) * 100
    print(f"""
Method                          ECE
─────────────────────────────────────
Baseline (raw)                  {raw_metrics['ece']:.4f}
Temperature Scaling             {temp_metrics['ece']:.4f}
Enhanced SAE (Multi-layer)      {enhanced_metrics['ece']:.4f}

Improvement over temp scaling: {improvement:.1f}%

Key techniques from arXiv:2410.02707:
1. Multi-layer probing (layers {CONFIG['sae_layers']})
2. Token-specific analysis (last, prev, question_end positions)
3. Learned combination of position-specific probes
4. Ensemble of temperature scaling + SAE probing
""")

    return enhanced_metrics


if __name__ == "__main__":
    results = main()
