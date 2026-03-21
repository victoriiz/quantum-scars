import numpy as np
from numpy.linalg import eigvals

#for a generalized system with n_A, n_B qubits, with n_A+n_B qubits for system total
n_A = int(input("Please input the number of qubits for subsystem A: "))
n_B = int(input("Please input the number of qubits for subsystem B: "))
m = 2**n_A; n = 2**n_B
dim_total = m*n

#global vars to compare partial traces later
rho_A_C = None
rho_A = None

#normalize
#psi = np.array([c1, c2, c3, c4])
psi = None
option = input("generate a random state (r) or input an existing one (e)?")
if option == 'r':
    psi = np.random.normal(0,1,dim_total) +1j*np.random.normal(0,1,dim_total)
    psi/=np.linalg.norm(psi) 
elif option == 'e':
    #psi = np.array([complex(x) for x in list(input("Enter the state: ").split())])
    psi_str = input(f"Input the quantum state as a complex-valued array of length {m*n}:")
    psi_str = psi_str.replace('[', '').replace(']', '').replace('\n', '')
    psi_str = psi_str.split()
    
    psi = np.array([complex(x) for x in psi_str])
    psi /= np.linalg.norm(psi)
    psi/=np.linalg.norm(psi) 
else:
    print("Invalid option, generating random state instead")
    psi = np.random.normal(0,1,dim_total) +1j*np.random.normal(0,1,dim_total)
    psi/=np.linalg.norm(psi) 

#USING C*CDAGGER APPROACH
def entropy_C(m,n):  #local variable, use as parameter the reduced density matrix or og density matrix or state
    global rho_A_C 
    C = psi.reshape(m,n) 
    rho_A_C = C @ C.conj().T    #these lines as independent function to compute density matrix, each function does one thing

    eigenvals = eigvals(rho_A_C)
    eigenvals = np.abs(eigenvals)
    entropy_ln = -np.sum(eigenvals * np.log(eigenvals + 1e-10))
    entropy_base2 = entropy_ln/np.log(2)
    return (entropy_ln, entropy_base2) #return rho_A_C as well for comparision

#one function to transform state to density matrix
#another function to compute entropy of density matrix 

#requires more memory
def entropy_matrix(m,n):
    global rho_A
    rho_full = np.outer(psi, psi.conj())
    rho_A = np.zeros((m, m), dtype=complex)
    for i in range(m):
        for j in range(m):
            rho_A[i, j] = np.sum([psi[i*n+k]*psi[j*n+k].conj() for k in range(n)])
    
    eigenvals = eigvals(rho_A)
    eigenvals = np.abs(eigenvals)
    entropy_ln = -np.sum(eigenvals * np.log(eigenvals + 1e-10))
    entropy_base2 = entropy_ln/np.log(2)
    return (entropy_ln, entropy_base2)

def format_complex_number(z, prec=2):
    real = f"{z.real:.{prec}f}"
    imag = f"{abs(z.imag):.{prec}f}"
    if z.imag >= 0:
        return f"{real} + {imag}i"
    else:
        return f"{real} - {imag}i"

def pretty_print(psi, prec=2):
    basis_states = ["|00⟩", "|01⟩", "|10⟩", "|11⟩"]
    formatted_terms = [f"{format_complex_number(psi[i], prec)} {basis_states[i]}" for i in range(len(psi))]
    non_zero_terms = [term for term in formatted_terms if not term.startswith("0.00 + 0.00i")]
    return " + ".join(non_zero_terms)

page_entropy = np.log(m) - m/(2*n)

print(f"Quantum State |ψ⟩: {psi}")

e1_ln, e1_base2 = entropy_C(m,n)
e2_ln, e2_base2 = entropy_matrix(m,n)
print(f"Entanglement Entropy (ln). Using the Cdagger approach: {e1_ln}. Using the matrix approach: {e2_ln}")
print(f"Entanglement Entropy (base 2): Using the Cdagger approach: {e1_base2}. Using the matrix approach: {e2_base2}")
print(f"\nDifference in partial trace matricies: {np.linalg.norm(rho_A-rho_A_C)}")
print(f"\nAverage Entanglement Entropy (Page's approx.): {page_entropy}")
print(f"Difference between numerical and approximation: {abs(e1_ln - page_entropy)}")

'''
[-0.10911707+0.15771334j  0.08797704+0.28030937j  0.01724559+0.33727014j
 -0.11990752+0.01086276j  0.14373754+0.25213739j -0.02498514+0.01046034j
  0.09782232+0.23302017j  0.15997206-0.01715882j  0.17658025-0.02564721j
  0.40603626-0.01618683j  0.07564355-0.1229211j  -0.17024393+0.04953893j
 -0.29571759+0.17279831j  0.16194644+0.15386596j -0.22172403+0.20798493j
 -0.25284993+0.02907605j]
 '''