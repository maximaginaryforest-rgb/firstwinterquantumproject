import numpy as np
from scipy.linalg import expm
import matplotlib.pyplot as plt

# This program simulates 1-qubit time evolution and plot populations
# It requires numpy, scipy, matplotlib.
# What to check: oscillation frequency (Rabi frequency) matches 
# expectations from eigenvalue gap.
# command (Windows): python one_qubit_sim.py
# command (Mac): python3 one_qubit_sim.py

# Pauli matrices
sx = np.array([[0,1],[1,0]], dtype=complex)
sy = np.array([[0,-1j],[1j,0]], dtype=complex)
sz = np.array([[1,0],[0,-1]], dtype=complex)
I = np.eye(2, dtype=complex)

# parameters (choose values)
omega = 1.0   # energy splitting number 1.0
Omega = 0.8   # transverse field strength number 0.8
hbar = 1.0   #number 1.0

# Hamiltonian H = (omega/2) * sz + (Omega/2) * sx
H = 0.5 * omega * sz + 0.5 * Omega * sx

# initial state |0> (spin up)
psi0 = np.array([1.0+0j, 0.0+0j])

# time grid
tmax = 50.0
nsteps = 500
times = np.linspace(0, tmax, nsteps)

# compute populations
pop0 = []
pop1 = []
for t in times:
    U = expm(-1j * H * t / hbar)
    psi_t = U.dot(psi0)
    p0 = np.abs(psi_t[0])**2
    p1 = np.abs(psi_t[1])**2
    pop0.append(p0)
    pop1.append(p1)

plt.figure(figsize=(8,4))
plt.plot(times, pop0, label='|0> population')
plt.plot(times, pop1, label='|1> population')
plt.xlabel('Time (arb. units)')
plt.ylabel('Population')
plt.legend()
plt.title('Rabi-like oscillations for 1-qubit Hamiltonian')
plt.tight_layout()
plt.show()
