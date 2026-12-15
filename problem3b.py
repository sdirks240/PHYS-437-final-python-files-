
import numpy as np


# Problem 3(b)


# Constants
B = 7.619964       # eV Angstrom^2
d = 2.35           # Angstrom
a = 4 * d / np.sqrt(3)


scale = B / d**2

Vss = -1.32 * scale
Vsp =  1.42 * scale
Vpp_sigma =  2.22 * scale
Vpp_pi = -0.63 * scale

Delta = Vpp_sigma - Vpp_pi


Vsstar_p = 2.94     # eV


D = np.diag([
    -14.79,
    -7.59,
    -7.59,
    -7.59,
    -3.21
])


directions = np.array([
    [ 1,  1,  1],
    [ 1, -1, -1],
    [-1,  1, -1],
    [-1, -1,  1]
]) / np.sqrt(3)



def bond_hamiltonian(u):

    ux, uy, uz = u

    h = np.zeros((5, 5), dtype=float)

    # s-s
    h[0, 0] = Vss

    # s-p couplings
    h[0, 1:4] = Vsp * u
    h[1:4, 0] = -Vsp * u

    # p-p couplings
    for i in range(3):
        for j in range(3):

            if i == j:
                h[i+1, j+1] = (
                    Vpp_pi + Delta * u[i] * u[j]
                )
            else:
                h[i+1, j+1] = Delta * u[i] * u[j]

    # s*-p couplings
    h[4, 1:4] = Vsstar_p * u
    h[1:4, 4] = -Vsstar_p * u

    return h



T = np.zeros((5, 5), dtype=complex)

for u in directions:
    T += bond_hamiltonian(u)


H = np.block([
    [D, T],
    [T.conj().T, D]
])


hermiticity_error = np.max(np.abs(H - H.conj().T))

print("Hermiticity error:", hermiticity_error)
assert hermiticity_error < 1e-12


numerical_eigenvalues = np.linalg.eigvalsh(H)


tss = 4 * Vss
tpp = (4/3) * (Vpp_sigma + 2 * Vpp_pi)

analytical_eigenvalues = np.array([
    -14.79 - tss,
    -14.79 + tss,
    -7.59 - tpp,
    -7.59 - tpp,
    -7.59 - tpp,
    -7.59 + tpp,
    -7.59 + tpp,
    -7.59 + tpp,
    -3.21,
    -3.21
])

analytical_eigenvalues.sort()


print("\nNumerical eigenvalues (eV):")
print(numerical_eigenvalues)

print("\nAnalytical eigenvalues (eV):")
print(analytical_eigenvalues)

difference = np.max(
    np.abs(numerical_eigenvalues - analytical_eigenvalues)
)

print("\nMaximum eigenvalue difference:", difference)


print("\nT(Gamma):")
print(np.real_if_close(T))

assert difference < 1e-10

print("\nAll verification checks passed.")
