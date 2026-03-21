import numpy as np
from numpy.linalg import eigvals


n_A = int(input("Please input the number of qubits for subsystem A: "))
n_B = int(input("Please input the number of qubits for subsystem B: "))

m = 2**n_A
n = 2**n_B

psi = np.random.normal(0, 1, size=m*n) + 1j*np.random.normal(0, 1, size=m*n)
psi /= np.linalg.norm(psi)

#MANUALLY TRACING OUT THE PARTIAL TRACES
rho_full = np.outer(psi, psi.conj())
rho_A = np.zeros((m, m), dtype=complex)
for i in range(m):
    for j in range(m):
        rho_A[i, j] = np.sum([psi[i*n+k]*psi[j*n+k].conj() for k in range(n)])

eigenvals = eigvals(rho_A)
eigenvals = np.abs(eigenvals)

entropy_ln = -np.sum(eigenvals * np.log(eigenvals + 1e-10))
entropy_base2 = entropy_ln/np.log(2)

# calculate the average entropy approximation
page_ln = np.log(m) - m/(2*n)
page_base2 = page_ln/np.log(2)

# Print the results
print(f"Quantum State |ψ⟩: {psi}")
print(f"Entanglement Entropy (ln): {entropy_ln}")
print(f"Entanglement Entropy (base 2): {entropy_base2}")
print(f"Average Entropy Approximation (ln): {page_ln}")
print(f"Average Entropy Approximation (base 2): {page_base2}")

#checks
print(f"\nDifference between numerical and approximation: {abs(entropy_ln - page_ln)}")
print(f"Is the calculated entropy consistent with the average entropy approximation? {np.isclose(entropy_ln, page_ln)}")

print("successful!!!")
