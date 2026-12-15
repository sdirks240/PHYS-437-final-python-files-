
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar


# Problem 3(c)


# Constants
B = 7.619964       # eV Angstrom^2
d = 2.35           # Angstrom
a = 4 * d / np.sqrt(3)


scale = B / d**2

Vss = -1.32 * scale
Vsp = 1.42 * scale
Vpp_sigma = 2.22 * scale
Vpp_pi = -0.63 * scale

Delta = Vpp_sigma - Vpp_pi
Vsstar_p = 2.94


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


delta_vectors = (a / 4) * np.array([
    [ 1,  1,  1],
    [ 1, -1, -1],
    [-1,  1, -1],
    [-1, -1,  1]
])




def bond_hamiltonian(u):

    h = np.zeros((5, 5), dtype=float)

    # s-s
    h[0, 0] = Vss

    # s-p and p-s
    h[0, 1:4] = Vsp * u
    h[1:4, 0] = -Vsp * u

    # p-p
    for i in range(3):
        for j in range(3):

            h[i+1, j+1] = (
                Vpp_pi * (i == j)
                + Delta * u[i] * u[j]
            )

    # s*-p and p-s*
    h[4, 1:4] = Vsstar_p * u
    h[1:4, 4] = -Vsstar_p * u

    return h


bond_matrices = [
    bond_hamiltonian(u) for u in directions
]




def hamiltonian(s):

    kx = 2 * np.pi * s / a

    T = np.zeros((5, 5), dtype=complex)

    for l in range(4):

        phase = np.exp(
            1j * kx * delta_vectors[l, 0]
        )

        T += bond_matrices[l] * phase

    H = np.block([
        [D, T],
        [T.conj().T, D]
    ])

    return H



def bands(s):

    H = hamiltonian(s)

    herm_error = np.max(
        np.abs(H - H.conj().T)
    )

    if herm_error > 1e-12:
        raise ValueError(
            f"Non-Hermitian Hamiltonian at s={s}"
        )

    return np.linalg.eigvalsh(H)




N = 801

s_values = np.linspace(0, 1, N)

energies = np.array([
    bands(s) for s in s_values
])


E_reference = energies[0, 3]


relative_energies = energies - E_reference




fifth_band = energies[:, 4]

grid_min_index = np.argmin(fifth_band)


left_index = max(0, grid_min_index - 1)
right_index = min(N - 1, grid_min_index + 1)

left = s_values[left_index]
right = s_values[right_index]

def fifth_band_function(s):
    return bands(s)[4]


result = minimize_scalar(
    fifth_band_function,
    bounds=(left, right),
    method="bounded",
    options={"xatol": 1e-12}
)

if not result.success:
    raise RuntimeError("Fifth-band minimization failed.")

s_min = result.x
E5_min = result.fun


gap_delta = E5_min - E_reference
gap_gamma = energies[0, 4] - E_reference




tss = 4 * Vss
tpp = (4 / 3) * (Vpp_sigma + 2 * Vpp_pi)

analytical_gamma = np.sort(np.array([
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
]))

gamma_error = np.max(
    np.abs(energies[0] - analytical_gamma)
)

assert gamma_error < 1e-9




print("Lattice constant:", a, "Angstrom")
print("Number of path points:", N)

print("\nGamma-point eigenvalues (eV):")
print(energies[0])

print("\nEnergy reference E4(Gamma):")
print(E_reference, "eV")

print("\nFifth-band minimum:")
print("s_min =", s_min)
print("E5_min =", E5_min, "eV")

print("\nRequested gaps:")
print("Delta-path gap =", gap_delta, "eV")
print("Direct Gamma gap =", gap_gamma, "eV")

print("\nIndependent Gamma verification:")
print("Maximum analytical/numerical difference:",
      gamma_error, "eV")




plt.figure(figsize=(9, 6))

for n in range(10):

    plt.plot(
        s_values,
        relative_energies[:, n],
        linewidth=1.5,
        label=f"Band {n+1}"
    )


plt.scatter(
    s_min,
    E5_min - E_reference,
    color="red",
    zorder=5,
    label="Fifth-band minimum"
)

plt.axhline(
    0,
    color="black",
    linestyle="--",
    linewidth=0.8
)

plt.xlabel(r"$s$ in $k=(2\pi/a)(s,0,0)$")
plt.ylabel(r"$E_n(k)-E_4(\Gamma)$ (eV)")
plt.title("Silicon: Ten-orbital Harrison tight-binding bands")

plt.xlim(0, 1)
plt.grid(True, alpha=0.3)
plt.legend(ncol=2, fontsize=8)
plt.tight_layout()

plt.savefig(
    "silicon_bands_problem3c.png",
    dpi=300
)

plt.show()
