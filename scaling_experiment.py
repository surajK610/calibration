"""
Scaling Experiment: How do calibration methods perform as dataset size increases?

Tests Spectral, Bradley-Terry, and baseline methods with increasing calibration set sizes.
"""

import numpy as np
from datasets import load_dataset
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import matplotlib.pyplot as plt
from comparison_calibration import (
    compute_all_metrics, temperature_scaling, per_answer_calibration_bt,
    isotonic_calibration, platt_scaling, histogram_binning
)

# ============================================================================
# DATA LOADING
# ============================================================================

def load_mmlu_data(split='test', max_samples=None, subjects=None):
    """Load MMLU dataset and return raw data."""
    dataset = load_dataset("cais/mmlu", "all", split=split)

    if subjects:
        dataset = dataset.filter(lambda x: x['subject'] in subjects)

    if max_samples and len(dataset) > max_samples:
        dataset = dataset.select(range(max_samples))

    return dataset


def run_inference(dataset, model, tokenizer, device, batch_size=8):
    """Run model inference and extract logits/predictions."""
    all_logits = []
    all_predictions = []
    all_true_labels = []
    all_features = {'max_prob': [], 'entropy': [], 'logit_gap': []}

    choices = ['A', 'B', 'C', 'D']
    choice_tokens = [tokenizer.encode(c, add_special_tokens=False)[0] for c in choices]

    for i in tqdm(range(0, len(dataset), batch_size), desc="Inference"):
        batch = dataset[i:i+batch_size]

        for j in range(len(batch['question'])):
            question = batch['question'][j]
            options = batch['choices'][j]
            answer_idx = batch['answer'][j]

            # Format prompt
            prompt = f"Question: {question}\n"
            for k, opt in enumerate(options):
                prompt += f"{choices[k]}. {opt}\n"
            prompt += "Answer:"

            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)
                last_logits = outputs.logits[0, -1, :]

            # Extract logits for A, B, C, D
            option_logits = last_logits[choice_tokens].cpu().numpy()

            # Compute softmax probabilities
            probs = np.exp(option_logits - np.max(option_logits))
            probs = probs / probs.sum()

            prediction = np.argmax(probs)
            max_prob = probs[prediction]
            entropy = -np.sum(probs * np.log(probs + 1e-10))
            sorted_probs = np.sort(probs)[::-1]
            logit_gap = sorted_probs[0] - sorted_probs[1]

            all_logits.append(option_logits)
            all_predictions.append(prediction)
            all_true_labels.append(answer_idx)
            all_features['max_prob'].append(max_prob)
            all_features['entropy'].append(entropy)
            all_features['logit_gap'].append(logit_gap)

    return {
        'logits': np.array(all_logits),
        'predictions': np.array(all_predictions),
        'true_labels': np.array(all_true_labels),
        'features': {k: np.array(v) for k, v in all_features.items()}
    }


# ============================================================================
# SCALING EXPERIMENT
# ============================================================================

def run_scaling_experiment(cal_data, test_data, cal_sizes):
    """Run calibration methods with different calibration set sizes."""

    results = {
        'cal_size': [],
        'temp_scaling': {'ece': [], 'brier': []},
        'platt': {'ece': [], 'brier': []},
        'histogram': {'ece': [], 'brier': []},
        'isotonic_logit': {'ece': [], 'brier': []},
        'spectral_global': {'ece': [], 'brier': []},
        'bt_global': {'ece': [], 'brier': []},
    }

    n_total = len(cal_data['predictions'])

    for cal_size in tqdm(cal_sizes, desc="Scaling experiment"):
        if cal_size > n_total:
            continue

        # Subsample calibration set
        indices = np.random.choice(n_total, size=cal_size, replace=False)
        cal_subset = {
            'logits': cal_data['logits'][indices],
            'predictions': cal_data['predictions'][indices],
            'true_labels': cal_data['true_labels'][indices],
            'features': {k: v[indices] for k, v in cal_data['features'].items()}
        }

        results['cal_size'].append(cal_size)

        # 1. Temperature Scaling
        try:
            temp_probs, _ = temperature_scaling(
                cal_subset['logits'], cal_subset['true_labels'], test_data['logits']
            )
            temp_m = compute_all_metrics(
                np.argmax(temp_probs, axis=1), np.max(temp_probs, axis=1), test_data['true_labels']
            )
            results['temp_scaling']['ece'].append(temp_m['ece_l1'])
            results['temp_scaling']['brier'].append(temp_m['brier'])
        except:
            results['temp_scaling']['ece'].append(np.nan)
            results['temp_scaling']['brier'].append(np.nan)

        # 2. Platt Scaling
        try:
            platt_conf, _, _ = platt_scaling(
                cal_subset['predictions'], cal_subset['features'], cal_subset['true_labels'],
                test_data['predictions'], test_data['features']
            )
            platt_m = compute_all_metrics(test_data['predictions'], platt_conf, test_data['true_labels'])
            results['platt']['ece'].append(platt_m['ece_l1'])
            results['platt']['brier'].append(platt_m['brier'])
        except:
            results['platt']['ece'].append(np.nan)
            results['platt']['brier'].append(np.nan)

        # 3. Histogram Binning
        try:
            hist_conf = histogram_binning(
                cal_subset['predictions'], cal_subset['features'], cal_subset['true_labels'],
                test_data['predictions'], test_data['features'], n_bins=10
            )
            hist_m = compute_all_metrics(test_data['predictions'], hist_conf, test_data['true_labels'])
            results['histogram']['ece'].append(hist_m['ece_l1'])
            results['histogram']['brier'].append(hist_m['brier'])
        except:
            results['histogram']['ece'].append(np.nan)
            results['histogram']['brier'].append(np.nan)

        # 4. Isotonic on raw logit
        try:
            iso_conf = isotonic_calibration(
                cal_subset['predictions'], cal_subset['features'], cal_subset['true_labels'],
                test_data['predictions'], test_data['features'], per_answer=False,
                cal_logits=cal_subset['logits'], test_logits=test_data['logits']
            )
            iso_m = compute_all_metrics(test_data['predictions'], iso_conf, test_data['true_labels'])
            results['isotonic_logit']['ece'].append(iso_m['ece_l1'])
            results['isotonic_logit']['brier'].append(iso_m['brier'])
        except:
            results['isotonic_logit']['ece'].append(np.nan)
            results['isotonic_logit']['brier'].append(np.nan)

        # 5. Spectral (Global)
        try:
            spec_conf = per_answer_calibration_bt(
                test_data['predictions'], test_data['features'], test_data['true_labels'],
                cal_subset['predictions'], cal_subset['features'], cal_subset['true_labels'],
                method='spectral', global_mode=True
            )
            spec_m = compute_all_metrics(test_data['predictions'], spec_conf, test_data['true_labels'])
            results['spectral_global']['ece'].append(spec_m['ece_l1'])
            results['spectral_global']['brier'].append(spec_m['brier'])
        except:
            results['spectral_global']['ece'].append(np.nan)
            results['spectral_global']['brier'].append(np.nan)

        # 6. Bradley-Terry (Global)
        try:
            bt_conf = per_answer_calibration_bt(
                test_data['predictions'], test_data['features'], test_data['true_labels'],
                cal_subset['predictions'], cal_subset['features'], cal_subset['true_labels'],
                method='bradley-terry', global_mode=True
            )
            bt_m = compute_all_metrics(test_data['predictions'], bt_conf, test_data['true_labels'])
            results['bt_global']['ece'].append(bt_m['ece_l1'])
            results['bt_global']['brier'].append(bt_m['brier'])
        except:
            results['bt_global']['ece'].append(np.nan)
            results['bt_global']['brier'].append(np.nan)

    return results


def plot_results(results, save_path='scaling_results.png'):
    """Plot ECE and Brier score vs calibration set size."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    methods = [
        ('temp_scaling', 'Temperature Scaling', 'b-o'),
        ('platt', 'Platt Scaling', 'g-s'),
        ('histogram', 'Histogram Binning', 'c-^'),
        ('isotonic_logit', 'Isotonic (logit)', 'm-d'),
        ('spectral_global', 'Spectral (Global)', 'r-v'),
        ('bt_global', 'Bradley-Terry (Global)', 'orange'),
    ]

    cal_sizes = results['cal_size']

    # ECE plot
    ax1 = axes[0]
    for method_key, label, style in methods:
        if method_key == 'bt_global':
            ax1.plot(cal_sizes, results[method_key]['ece'], 'v-', color='orange', label=label, markersize=6)
        else:
            ax1.plot(cal_sizes, results[method_key]['ece'], style, label=label, markersize=6)
    ax1.set_xlabel('Calibration Set Size', fontsize=12)
    ax1.set_ylabel('ECE-L1', fontsize=12)
    ax1.set_title('Expected Calibration Error vs Dataset Size', fontsize=14)
    ax1.legend(loc='upper right')
    ax1.set_xscale('log')
    ax1.grid(True, alpha=0.3)

    # Brier plot
    ax2 = axes[1]
    for method_key, label, style in methods:
        if method_key == 'bt_global':
            ax2.plot(cal_sizes, results[method_key]['brier'], 'v-', color='orange', label=label, markersize=6)
        else:
            ax2.plot(cal_sizes, results[method_key]['brier'], style, label=label, markersize=6)
    ax2.set_xlabel('Calibration Set Size', fontsize=12)
    ax2.set_ylabel('Brier Score', fontsize=12)
    ax2.set_title('Brier Score vs Dataset Size', fontsize=14)
    ax2.legend(loc='upper right')
    ax2.set_xscale('log')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved plot to {save_path}")


def print_results_table(results):
    """Print results as a table."""
    print("\n" + "="*100)
    print("SCALING EXPERIMENT RESULTS")
    print("="*100)

    methods = ['temp_scaling', 'platt', 'histogram', 'isotonic_logit', 'spectral_global', 'bt_global']
    method_names = ['TempScale', 'Platt', 'Histogram', 'Iso(logit)', 'Spectral', 'BT']

    # ECE table
    print("\nECE-L1 by Calibration Set Size:")
    print("-"*100)
    header = f"{'Cal Size':>10}" + "".join(f"{name:>12}" for name in method_names)
    print(header)
    print("-"*100)

    for i, cal_size in enumerate(results['cal_size']):
        row = f"{cal_size:>10}"
        for method in methods:
            val = results[method]['ece'][i]
            row += f"{val:>12.3f}" if not np.isnan(val) else f"{'N/A':>12}"
        print(row)

    # Brier table
    print("\nBrier Score by Calibration Set Size:")
    print("-"*100)
    print(header)
    print("-"*100)

    for i, cal_size in enumerate(results['cal_size']):
        row = f"{cal_size:>10}"
        for method in methods:
            val = results[method]['brier'][i]
            row += f"{val:>12.3f}" if not np.isnan(val) else f"{'N/A':>12}"
        print(row)


# ============================================================================
# MAIN
# ============================================================================

def main():
    import pickle
    import os

    cache_file = "scaling_experiment_data.pkl"

    # Check if we have cached data
    if os.path.exists(cache_file):
        print(f"Loading cached data from {cache_file}...")
        with open(cache_file, 'rb') as f:
            data = pickle.load(f)
        cal_data = data['cal']
        test_data = data['test']
        print(f"Loaded: Cal={len(cal_data['predictions'])}, Test={len(test_data['predictions'])}")
    else:
        print("Loading model and running inference...")
        print("This will take a while for the first run...")

        # Load model
        model_name = "google/gemma-2-2b-it"
        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
            device_map=device
        )
        model.eval()

        # Load more MMLU data
        print("Loading MMLU dataset...")

        # Use validation split for calibration (larger), test for evaluation
        cal_dataset = load_mmlu_data(split='validation', max_samples=2000)
        test_dataset = load_mmlu_data(split='test', max_samples=500)

        print(f"Cal samples: {len(cal_dataset)}, Test samples: {len(test_dataset)}")

        # Run inference
        print("Running inference on calibration set...")
        cal_data = run_inference(cal_dataset, model, tokenizer, device)

        print("Running inference on test set...")
        test_data = run_inference(test_dataset, model, tokenizer, device)

        # Cache the data
        print(f"Caching data to {cache_file}...")
        with open(cache_file, 'wb') as f:
            pickle.dump({'cal': cal_data, 'test': test_data}, f)

    # Print dataset stats
    cal_acc = (cal_data['predictions'] == cal_data['true_labels']).mean()
    test_acc = (test_data['predictions'] == test_data['true_labels']).mean()
    print(f"\nDataset Stats:")
    print(f"  Cal accuracy:  {cal_acc:.3f}")
    print(f"  Test accuracy: {test_acc:.3f}")

    # Define calibration set sizes to test
    cal_sizes = [50, 100, 200, 500, 1000, 1500]
    cal_sizes = [s for s in cal_sizes if s <= len(cal_data['predictions'])]

    print(f"\nTesting calibration set sizes: {cal_sizes}")

    # Run scaling experiment
    np.random.seed(42)
    results = run_scaling_experiment(cal_data, test_data, cal_sizes)

    # Print and plot results
    print_results_table(results)
    plot_results(results)

    # Find crossover points
    print("\n" + "="*100)
    print("ANALYSIS")
    print("="*100)

    for i, cal_size in enumerate(results['cal_size']):
        spec_ece = results['spectral_global']['ece'][i]
        temp_ece = results['temp_scaling']['ece'][i]
        spec_brier = results['spectral_global']['brier'][i]
        temp_brier = results['temp_scaling']['brier'][i]

        if not np.isnan(spec_ece) and not np.isnan(temp_ece):
            if spec_ece < temp_ece:
                print(f"At n={cal_size}: Spectral beats TempScale on ECE ({spec_ece:.3f} < {temp_ece:.3f})")
            if spec_brier < temp_brier:
                print(f"At n={cal_size}: Spectral beats TempScale on Brier ({spec_brier:.3f} < {temp_brier:.3f})")


if __name__ == "__main__":
    main()
