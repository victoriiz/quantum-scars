import numpy as np
from numpy.linalg import eigvals
import matplotlib.pyplot as plt

#code to plot comparision of numerical and page values
L = int(input("Please input the total number of qubits in the system (L): "))

subsystem_sizes = np.arange(1, L)  
numerical_entropies = []  
page_entropies = []  

dim_total = 2**L
psi = np.random.normal(0, 1, dim_total) + 1j * np.random.normal(0, 1, dim_total)
psi /= np.linalg.norm(psi)  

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
    sum_result = 0
    for k in range(n+1, m*n+1):
        sum_result += 1/k
    return sum_result - ((m-1)/(2*n))

# plots
def make_plot():
    #print(numerical_entropies)
    #print(page_entropies)
    plt.figure(figsize=(8, 6))
    plt.plot(subsystem_sizes, numerical_entropies, 'bo-', label="Numerical Entropy")
    plt.plot(subsystem_sizes, page_entropies, 'r--', label="Page's Approximation")  
    plt.xlabel("Size of Subsystem A (n_A)")
    plt.ylabel("Entanglement Entropy (ln)")
    plt.title(f"Entanglement Entropy vs Subsystem Size (L = {L})")
    plt.legend()
    plt.grid()
    plt.show()

for n_A in subsystem_sizes:
    n_B = L - n_A  # size of subsystem B
    m = 2**n_A
    n = 2**n_B

    rho_A = gen_rho_A(psi,m,n)
    entropy_ln, _ = calc_entropy(rho_A)
    
    numerical_entropies.append(entropy_ln)
    page_entropies.append(calc_page_approx(m,n))

make_plot()   
print("successful!!!")