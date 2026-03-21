import numpy as np
from numpy.linalg import eigvals, eigh
import matplotlib.pyplot as plt

# Define the system size
L = 12

# Define the Pauli matrices
sx = np.array([[0, 1], [1, 0]])
sz = np.array([[1, 0], [0, -1]])

# Create the Hamiltonian
def create_hamiltonian(L, h, g, J):
    H = np.zeros((2**L, 2**L))
    for i in range(L):
        # Transverse field term
        H += g * np.kron(np.eye(2**i), np.kron(sx, np.eye(2**(L-i-1))))
        
        # Longitudinal field term
        if i == 0 or i == L-1:
            H += (h - J) * np.kron(np.eye(2**i), np.kron(sz, np.eye(2**(L-i-1))))
        else:
            H += h * np.kron(np.eye(2**i), np.kron(sz, np.eye(2**(L-i-1))))
            
        # Interaction term
        if i < L-1:
            H += J * np.kron(np.eye(2**i), np.kron(sz, np.kron(sz, np.eye(2**(L-i-2)))))
    return H

# Set the parameters
h = (5 + 1) / 4
g = (5 + 5) / 8
J = 1

# Create the Hamiltonian
H = create_hamiltonian(L, h, g, J)

# Calculate the eigenstates and eigenvalues
eigenvals, eigenstates = eigh(H)

# Select the middle state
mid_state_index = len(eigenvals) // 2
mid_state = eigenstates[:, mid_state_index]

entropies_ln = []
entropies_base2 = []
page_list = []

def gen_rho_A(psi, m, n):
    C = psi.reshape(m, n)
    rho_A = C @ C.conj().T
    return rho_A

def calc_entropy(rho_A):
    eigenvals = eigvals(rho_A)
    eigenvals = np.abs(eigenvals)
    entropy_ln = -np.sum(eigenvals * np.log(eigenvals + 1e-10))
    entropy_base2 = entropy_ln/np.log(2)
    return (entropy_ln, entropy_base2)

def calc_page_approx(m, n):
    if m > n:
        return np.log(n) - n/(2*m)
    else:
        return np.log(m) - m/(2*n)

def calc_page_exact(m, n):
    if m > n:
        m_dup = m
        m = n
        n = m_dup
    sum_result = 0
    for k in range(n+1, m*n+1):
        sum_result += 1/k
    return sum_result - ((m-1)/(2*n))

for n_A in range(1, L):
    n_B = L - n_A
    m = 2**n_A
    n = 2**n_B
    
    # C*Cdagger approach
    rho_A = gen_rho_A(mid_state, m, n)
    
    entropy_ln, entropy_base2 = calc_entropy(rho_A)
    page_approx = calc_page_approx(m, n)
    page_exact = calc_page_exact(m, n)
    
    # store entropies and eigenvalues
    entropies_ln.append(entropy_ln)
    entropies_base2.append(entropy_base2)
    page_list.append(page_approx)

# plot the entropies vs n_A
n_A_list = np.arange(1, L)
plt.plot(n_A_list, entropies_ln, label='ln Entropy')
plt.plot(n_A_list, page_list, label='Page Approximation')
plt.xlabel('n_A')
plt.ylabel('Entropy')
plt.legend()
plt.title("Comparing Entropy Calculations for the Mid-state eigenstate")
plt.show()