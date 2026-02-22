import numpy as np
from scipy.linalg import expm
import matplotlib.pyplot as plt

# Two-qubit starter snippet (time evolution + entanglement proxy)
# Notes: The concurrence formula used above is a quick proxy 
# (works for some pure states). 
# For rigorous concurrence compute Wootters formula or use qutip.
# command (Windows): python two_qubit_sim.py
# command (Mac): python3 two_qubit_sim.py

# single qubit Pauli matrices
sx = np.array([[0,1],[1,0]], dtype=complex)
sz = np.array([[1,0],[0,-1]], dtype=complex)
I = np.eye(2, dtype=complex)

# tensor product helpers
def kron(a,b): return np.kron(a,b)

# parameters
omega = 1.0
J = 0.3 #0.3
hbar = 1.0

# two-qubit Hamiltonian: H = (omega/2)(sz1 + sz2) + J * sx1 sx2
H = 0.5*omega*(kron(sz,I) + kron(I,sz)) + J * kron(sx, sx)

# initial state |10> (one excitation on qubit1)
psi0 = np.zeros(4, dtype=complex)
psi0[2] = 1.0  # basis ordering: |00>=0,|01>=1,|10>=2,|11>=3 iS : 2

# time grid
tmax = 100.0
nsteps = 800
times = np.linspace(0, tmax, nsteps)

# function to compute reduced density matrix for qubit 1
def rho_reduced(psi, sys=1):
    # full density matrix
    rho = np.outer(psi, np.conjugate(psi))
    # trace out qubit 2 if sys==1, else trace out qubit1
    if sys == 1:
        # reshape to (2,2,2,2) then trace over last pair
        rho4 = rho.reshape(2,2,2,2)
        rho1 = np.trace(rho4, axis1=2, axis2=3)
    else:
        rho4 = rho.reshape(2,2,2,2)
        rho1 = np.trace(rho4, axis1=0, axis2=1)
    return rho1

p_excitation = []
concurrence = []  # rough entanglement proxy: 2*sqrt(det(rho_reduced)) for pure states

for t in times:
    U = expm(-1j*H*t/hbar)
    psi_t = U.dot(psi0)
    # prob qubit1 is excited = sum of |10|^2 + |11|^2
    p1 = np.abs(psi_t[2])**2 + np.abs(psi_t[3])**2
    p_excitation.append(p1)

    # reduced density of qubit1
    rho1 = rho_reduced(psi_t, sys=1)
    det = np.linalg.det(rho1)
    concurrence.append(max(0, 2*np.sqrt(np.abs(det))))  # only for pure states

plt.figure(figsize=(8,4))
plt.plot(times, p_excitation, label='Qubit1 excitation probability')
plt.plot(times, concurrence, label='Entanglement proxy (2*sqrt(det))')
plt.xlabel('Time')
plt.legend()
plt.title('Two-qubit dynamics: excitation transfer and entanglement proxy')
plt.tight_layout()
plt.show()
