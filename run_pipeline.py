import os
import numpy as np
import keras
from generate_fixed_povm import generate_and_save_povm
from data_generation import generate_dataset, density_to_cholesky
from model_training import train_model
from model_evaluation import evaluate_model

def main():
    dimensions = [2, 5, 7]

    print("\n" + "="*60)
    print("We will generate the fixed POVMs")
    print("="*60)
    os.makedirs('data', exist_ok=True)
    for d in dimensions:
        povm_file = f'data/SRMpom{d}.npz'
        if not os.path.exists(povm_file):
            generate_and_save_povm(d)
        else:
            print(f"POVM for d={d} already exists")

    print("\n" + "="*60)
    print("2. DATA GENERATION")
    print("="*60)
    for d in dimensions:
        print(f"\nGenerating data for dimension {d}")
        train_probs, train_rho = generate_dataset(d, num_states=600000,
                                                   sampled_fraction=0.25,
                                                   use_fixed_povm=True)
        val_probs, val_rho = generate_dataset(d, num_states=200000,
                                               sampled_fraction=0.25,
                                               use_fixed_povm=True)

        print("Converting to Cholesky representation...")
        train_cholesky = density_to_cholesky(train_rho)
        val_cholesky = density_to_cholesky(val_rho)

        combined_probs = np.concatenate([train_probs, val_probs])
        combined_cholesky = np.concatenate([train_cholesky, val_cholesky])

        indices = np.random.permutation(len(combined_probs))
        combined_probs = combined_probs[indices]
        combined_cholesky = combined_cholesky[indices]

        split_idx = int(0.8 * len(combined_probs))

        filename = f'data/quantum_training_data_d{d}.npz'
        np.savez_compressed(
            filename,
            train_input=combined_probs[:split_idx],
            train_output=combined_cholesky[:split_idx],
            val_input=combined_probs[split_idx:],
            val_output=combined_cholesky[split_idx:],
        )
        print(f"Saved to {filename}\n")

    print("\n" + "="*60)
    print("3. MODEL TRAINING")
    print("="*60)
    os.makedirs('models', exist_ok=True)
    for d in dimensions:
        print(f"\n{'='*60}")
        print(f"Training model for dimension {d}")
        print('='*60)
        data_file = f'data/quantum_training_data_d{d}.npz'
        model_path = f'models/best_model_d{d}.h5'
        train_model(d, data_file, model_path)

    print("\n" + "="*60)
    print("4. MODEL EVALUATION")
    print("="*60)
    os.makedirs('results', exist_ok=True)

    all_results = {}
    for d in dimensions:
        print(f"\n{'='*60}")
        print(f"Evaluating model for dimension {d}")
        print('='*60)

        model = keras.models.load_model(f'models/best_model_d{d}.h5', compile=False)
        results = evaluate_model(model, d, test_size=10000)
        all_results[d] = results

    with open('results/evaluation_results.txt', 'w') as f:
        for d in dimensions:
            f.write(f"\n{'='*60}\n")
            f.write(f"Results for dimension {d}\n")
            f.write('='*60 + '\n')
            for trials, metrics in all_results[d].items():
                f.write(f"\nTrials: {trials}\n")
                f.write(f"  Mean HS distance: {metrics['mean_hs_distance']:.6f}\n")
                f.write(f"  Std HS distance: {metrics['std_hs_distance']:.6f}\n")
                f.write(f"  Positive states: {metrics['percent_positive']:.1f}%\n")

    print("\n" + "="*60)
    print("COMPLETE")
    print("="*60)

if __name__ == "__main__":
    main()
