IMPORTANT: This is not my theoretical work, just an implementation of this work: https://arxiv.org/abs/2206.06736 (The contributions such as tomography to states with different kind of noise and the characterization of the model is well detailed in the document)


This repository implements a paper about neural network approach to quantum state tomography: a model learns to reconstruct a density matrix rho from measurement outcome statistics generated from a fixed POVM (Square-Root Measurement / SRM).
The whole purpose was to characterize the model.

The pipeline includes: fixed POVM generation, synthetic dataset generation (Hilbert Schmidt random states + multinomial sampling noise), neural network training (Keras), and evaluation using Hilbert–Schmidt distance and physicality checks.

## What is included
- `generate_fixed_povm.py`: creates and saves a fixed SRM POVM as `data/SRM_povm_d{d}.npz`.
- `data_generation.py`: generates training/validation data and converts density matrices to/from a Cholesky representation.
- `model_training.py`: defines and trains a fully connected Keras model, saves the best model to `models/`.
- `model_evaluation.py`: evaluates performance vs number of trials, reports mean and STD of the Hilbert Schmidt distance and % of (approximately) positive states.
- `run_pipeline.py`: end to end run (POVM, data, training, evaluation) for d ∈ {2,5,7}.
- `evaluate_only.py`: evaluate an already trained model from `models/` without retraining.

## Requirements
- Python 3.10
- NumPy
- TensorFlow/Keras (this repo uses `keras` imports)

## Quickstart
1) Create folders and run everything (POVM + data + training + evaluation):
python run_pipeline.py
