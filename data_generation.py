import os

import numpy as np
from numpy import linalg as la

def random_HS_state(dim):
    X = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
    rho = X @ X.conj().T
    rho /= np.trace(rho)
    return rho

def haar_random_state(dim):
    vec = np.random.randn(dim) + 1j * np.random.randn(dim)
    vec /= la.norm(vec)
    return vec

def generate_POVM(dim):
    povm_states = [haar_random_state(dim) for _ in range(dim**2)]
    povm_elements = [np.outer(state, state.conj()) for state in povm_states]
    return povm_elements

def get_probabilities(rho, povm_elements):
    probs = np.array([np.real(np.trace(rho @ E)) for E in povm_elements])
    probs /= np.sum(probs)
    return probs

def sample_measurements(probabilities, trials):
    return np.random.multinomial(trials, probabilities)
def generate_dataset(dim, num_states, sampled_fraction=0.25, use_fixed_povm=True):

    if use_fixed_povm:
        povm = load_fixed_povm(dim)
    else:
        povm = generate_POVM(dim)

    sampling_dist = generate_sampling_distribution()

    data_probs = []
    labels = []

    for i in range(num_states):
        if i % 10000 == 0:
            print(f"  Generated {i}/{num_states} states...")

        rho = random_HS_state(dim)
        probs = get_probabilities(rho, povm)

        # 75% theoretical (noiseless), 25% sampled (noisy)
        if np.random.rand() < (1 - sampled_fraction):
            data_probs.append(probs)
        else:
            # Sample trials from cube-root distribution
            trials = sample_num_trials(dim, sampling_dist)
            counts = sample_measurements(probs, trials)
            data_probs.append(counts / trials)

        labels.append(rho)

    return np.array(data_probs), np.array(labels)

def density_to_cholesky(rho_array):
    """
    Convert density matrices to Cholesky vector representation.
    Exact implementation from the paper's code.
    """
    num_states = rho_array.shape[0]
    dim = rho_array.shape[1]
    cholesky_vectors = np.zeros((num_states, dim**2))

    for n in range(num_states):
        L = np.linalg.cholesky(rho_array[n])
        imL = np.imag(L)
        reL = np.real(L)

        k_i = 0
        # Real parts INCLUDING diagonal (j goes from 0 to i+1)
        for i in range(dim):
            for j in range(0, i+1):  #i+1, includes diagonal
                cholesky_vectors[n, k_i] = reL[i, j]
                k_i += 1

        # Imaginary parts (strictly lower triangular, no diagonal)
        for i in range(1, dim):
            for j in range(i):
                cholesky_vectors[n, k_i] = imL[i, j]
                k_i += 1

    return cholesky_vectors

def cholesky_to_density(cholesky_vec, dim):
    """
    Convert Cholesky vector back to density matrix.
    Exact implementation from the paper's code.
    """
    rhoC = np.zeros((dim, dim), dtype=complex)

    k_i = 0
    # Real parts INCLUDING diagonal
    for i in range(dim):
        for j in range(0, i+1):  # NOTE: i+1, includes diagonal!
            rhoC[i, j] += cholesky_vec[k_i]
            k_i += 1

    # Imaginary parts (strictly lower triangular)
    for i in range(1, dim):
        for j in range(i):
            rhoC[i, j] += 1j * cholesky_vec[k_i]
            k_i += 1

    rho = np.dot(rhoC, rhoC.T.conj())
    rho /= np.trace(rho)
    return rho

def generate_sampling_distribution(max_count=100000):
    """
    Generate cube-root sampling distribution for number of trials.
    This matches the paper's approach.
    """
    l = np.cbrt(np.arange(1, max_count + 1))
    pl = l / np.sum(l)
    return pl

def sample_num_trials(dim, sampling_dist):
    """
    Sample number of trials from the cube-root distribution.
    Returns a value between dim^2 and ~100000.
    """
    idx = np.random.choice(len(sampling_dist), p=sampling_dist)
    return dim**2 + idx

def load_fixed_povm(dim):
    """Load the pre-generated fixed POVM."""
    filename = f'data/SRMpom{dim}.npz'
    if not os.path.exists(filename):
        raise FileNotFoundError(f"POVM file {filename} not found. Run generate_fixed_povm.py first.")
    data = np.load(filename)
    return data['povm']
