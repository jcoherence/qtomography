import numpy as np
from numpy import linalg as la

def haar_random_state(dim):
    vec = np.random.randn(dim) + 1j * np.random.randn(dim)
    vec /= la.norm(vec)
    return vec

def generate_and_save_povm(dim):
    """
    Square Root Measurement
    """
    print(f"Generating fixed POVM for dimension {dim}...")
    
    povm_states = []
    for _ in range(dim**2):
        state = haar_random_state(dim)
        povm_states.append(np.outer(state, state.conj()))
    
    povm_states = np.array(povm_states)
    S_op = np.sum(povm_states, axis=0)
    
    eigenvalues, eigenvectors = la.eigh(S_op)
    S_sqrt_inv = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.conj().T
    
    # Apply transformation
    povm = np.array([S_sqrt_inv @ povm_states[i] @ S_sqrt_inv for i in range(dim**2)])
    
    filename = f'data/SRMpom{dim}.npz'
    np.savez(filename, povm=povm)
    return povm

if __name__ == "__main__":
    import os
    os.makedirs('data', exist_ok=True)
    
    for d in [2, 5, 7]:
        generate_and_save_povm(d)

