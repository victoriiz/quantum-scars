import numpy as np
from numpy.linalg import eigvals, eigh
import matplotlib.pyplot as plt

# Define the system size
L = 8
D = 2**L  

# create Hamiltonian
#H = np.random.normal(0, 1, (2**L, 2**L)) + 1j * np.random.normal(0, 1, (2**L, 2**L)) #ensure right hamiltonian (not completely random state)
#H = (H + H.conj().T) / 2  

X = (np.random.randn(D, D) + 1j * np.random.randn(D, D)) / np.sqrt(2)        #scaling factor sqrt2
H = (X + X.conj().T) / 2

#np.fill_diagonal(H, np.random.randn(D))

eigenvals, eigenstates = eigh(H)

#mid_state_index = len(eigenvals) // 2
mid_state_index = 0
mid_state = eigenstates[:, len(eigenvals)//2]

entropies_ln = []
entropies_base2 = []
eigenval_list = []
page_list = []

def gen_rho_A(psi,m,n):
    C = psi.reshape(m,n)
    rho_A = C @ C.conj().T
    return rho_A

def calc_entropy(rho_A):
    eigenvals = eigvals(rho_A)
    eigenvals = np.abs(eigenvals)
    entropy_ln = -np.sum(eigenvals * np.log(eigenvals + 1e-10))
    entropy_base2 = entropy_ln/np.log(2)
    return (entropy_ln, entropy_base2)

def calc_page_approx(m,n):
    if m>n:
        return np.log(n) - n/(2*m)
    else:
        return np.log(m) - m/(2*n)

def calc_page_exact(m,n):
    if m>n:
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
    page_approx = calc_page_approx(m,n)
    page_exact = calc_page_exact(m,n)
    
    # store entropies and eigenvalues
    entropies_ln.append(entropy_ln)
    entropies_base2.append(entropy_base2)
    page_list.append(page_exact)
    eigenval_list.append(eigenvals[mid_state_index])

# sort the entropies and eigenvals by energy
sorted_indices = np.argsort(eigenval_list)
entropies_ln = np.array(entropies_ln)[sorted_indices]
entropies_base2 = np.array(entropies_base2)[sorted_indices]
eigenval_list = np.array(eigenval_list)[sorted_indices]

print(f"Page approximation value: {page_list[0]}, numerical approach --> ln: {entropies_ln[0]}")
#print(f"Difference between numerical and approximation: {(avg_entropies - exact_page_val)}")

# plot the entropies vs n_A
n_A_list = np.arange(1, L)
plt.plot(n_A_list, entropies_ln, label='ln Entropy')
plt.plot(n_A_list, page_list, label='Page Approximation')
plt.xlabel('n_A')
plt.ylabel('Entropy')
plt.legend()
plt.title("Comparing Entropy Calculations for the Mid-state eigenstate")
plt.show()


#fix hamiltonian
#transverse ising model (sqrt5 parameter)
# read about hamiltonian and attempt to implement 