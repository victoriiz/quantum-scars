import numpy as np
from numpy.linalg import eigvals, eigh
import matplotlib.pyplot as plt
from scipy.sparse import kron, eye

sigma_x = np.array([[0, 1], [1, 0]])
sigma_z = np.array([[1, 0], [0, -1]])

L = 10
h = (np.sqrt(5) + 1) / 4  # longitudinal field
g = (np.sqrt(5) + 5) / 8  # transverse field
J = 1  # interaction strength

def construct_hamiltonian(L, g, h, J):
    H = np.zeros((2**L, 2**L), dtype=complex)
    
    for i in range(L):
        # transverse: g * σ_i^x
        term = 1
        for j in range(L):
            if j == i:
                term = kron(term, sigma_x)
            else:
                term = kron(term, eye(2))
        H += g * term
        
        # longitudinal: h * σ_i^z (for i = 2, ..., L-1)
        if 1 <= i < L - 1:  # only apply to sites 2, ..., L-1
            term = 1
            for j in range(L):
                if j == i:
                    term = kron(term, sigma_z)
                else:
                    term = kron(term, eye(2))
            H += h * term
    
    # (h - J) * (σ_1^z + σ_L^z)
    for i in [0, L - 1]:  # only apply on the first and last sites
        term = 1
        for j in range(L):
            if j == i:
                term = kron(term, sigma_z)
            else:
                term = kron(term, eye(2))
        H += (h - J) * term
    
    # J * σ_i^z σ_{i+1}^z
    for i in range(L - 1):
        term = 1
        for j in range(L):
            if j == i or j == i + 1:
                term = kron(term, sigma_z)
            else:
                term = kron(term, eye(2))
        H += J * term
        
    return H

# construct the Hamiltonian and get all eigenstates
H = construct_hamiltonian(L, g, h, J)
eigenvals, eigenstates = eigh(H)

def gen_rho_A(psi, m, n):
    C = psi.reshape(m, n)
    rho_A = C @ C.conj().T
    return rho_A

def calc_entropy(rho_A):
    eigenvals = eigvals(rho_A)
    eigenvals = np.abs(eigenvals)
    entropy_ln = -np.sum(eigenvals * np.log(eigenvals + 1e-10))
    entropy_base2 = entropy_ln / np.log(2)
    return (entropy_ln, entropy_base2)

def calc_page_approx(m, n):
    if m > n:
        return np.log(n) - n / (2 * m)
    else:
        return np.log(m) - m / (2 * n)

def calc_page_exact(m, n):
    if m > n:
        m, n = n, m
    sum_result = 0
    for k in range(n + 1, m * n + 1):
        sum_result += 1 / k
    return sum_result - ((m - 1) / (2 * n))

# Calculate half-system entanglement for all eigenstates
half_L = L // 2
m = 2**half_L
n = 2**(L - half_L)
page_value = calc_page_exact(m, n)

entropies_all = []
for i in range(len(eigenvals)):
    state = eigenstates[:, i]
    rho_A = gen_rho_A(state, m, n)
    entropy_ln, _ = calc_entropy(rho_A)
    entropies_all.append(entropy_ln)

# plot results
plt.figure(figsize=(10, 6))
plt.scatter(eigenvals, entropies_all, s=10, label='Entanglement Entropy')
plt.axhline(y=page_value, color='r', linestyle='--', label='Page Value')
plt.xlabel('Energy Eigenvalue')
plt.ylabel('Half-system Entanglement Entropy (ln)')
plt.legend()
plt.title(f"Half-system Entanglement Entropy for All Eigenstates (L={L})")
plt.grid(True)
plt.show()
