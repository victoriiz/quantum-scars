import numpy as np
from numpy.linalg import eigvals

#for a generalized system with n_A, n_B qubits, with n_A+n_B qubits for system total
n_A = 4
n_B = 4
m = 2**n_A; n = 2**n_B
dim_total = m*n
num_iters = 10000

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
    return np.log(m) - m/(2*n)

def calc_page_exact(m,n):
    sum_result = 0
    for k in range(n+1, m*n+1):
        sum_result += 1/k
    return sum_result - ((m-1)/(2*n))

exact_page_val = calc_page_exact(m,n)
entropies = np.zeros(num_iters)

for n_iter in range(num_iters):
    psi = np.random.normal(0,1,dim_total) +1j*np.random.normal(0,1,dim_total)
    psi/=np.linalg.norm(psi) 
    
    rho_A = gen_rho_A(psi,m,n)
    entropy_ln, entropy_base2 = calc_entropy(rho_A)
    entropies[n_iter] = entropy_ln

avg_entropies = np.mean(entropies)

print(f"Exact Page value: {exact_page_val}, numerical approach --> ln: {entropy_ln}, base2: {entropy_base2}")
print(f"Difference between numerical and approximation: {(avg_entropies - exact_page_val)}")

#create quantum state with total system size 20 or 8 (random), compute average entropy for n_A in [1,19], and plot, compare with Page val
#can create error bars
#two figures

#create hamiltonian, find eigenstates, half-system entanglement entropy of those states
#first choose state in middle of spectrum (of eigenvals), look at entanglement entropy for n_A in [1, L-1], compare with Page curve


# order above by energy (eigenval. vs half-system entropy)