
import numpy as np
import matplotlib.pyplot as plt


# Problem 1(c)


# Load Hamiltonian constructed in Problem 1(b)
H = np.load("cyclohexane_H.npy")


N = 36
N_electrons = 36
N_occupied = N_electrons // 2



hermiticity_error = np.max(np.abs(H - H.conj().T))

print("Hermiticity error:", hermiticity_error)

assert hermiticity_error < 1e-12


# Diagonalize



energies, eigenvectors = np.linalg.eigh(H)


print("\nAll molecular orbital energies (eV):")

for i, energy in enumerate(energies):
    print(f"MO {i+1:2d}: {energy:12.8f} eV")



occupations = np.zeros(N, dtype=int)
occupations[:N_occupied] = 2

print("\nMO energy and occupation table")
print("--------------------------------")

for i in range(N):
    print(
        f"MO {i+1:2d} | "
        f"Energy = {energies[i]:12.8f} eV | "
        f"Occupation = {occupations[i]}"
    )

print("\nTotal electrons:", np.sum(occupations))

assert np.sum(occupations) == N_electrons



HOMO = energies[N_occupied - 1]
LUMO = energies[N_occupied]

gap = LUMO - HOMO

print("\nMO GAP RESULTS")
print("------------------------------")
print(f"HOMO energy = {HOMO:.10f} eV")
print(f"LUMO energy = {LUMO:.10f} eV")
print(f"HOMO-LUMO gap = {gap:.10f} eV")



trace_H = np.trace(H)
sum_eigenvalues = np.sum(energies)

trace_error = abs(trace_H - sum_eigenvalues)

print("\nTRACE VERIFICATION")
print("------------------------------")
print(f"Trace of Hamiltonian = {trace_H:.12f} eV")
print(f"Sum of eigenvalues   = {sum_eigenvalues:.12f} eV")
print(f"Absolute difference  = {trace_error:.12e} eV")

assert np.isclose(
    trace_H,
    sum_eigenvalues,
    rtol=1e-10,
    atol=1e-10
)

print("Trace verification PASSED.")



fig, ax = plt.subplots(figsize=(9, 9))

for i, energy in enumerate(energies):

    if i < N_occupied:
        color = "royalblue"
        label = "Occupied" if i == 0 else None
    else:
        color = "crimson"
        label = "Unoccupied" if i == N_occupied else None

    ax.hlines(
        energy,
        xmin=0.2,
        xmax=0.8,
        color=color,
        linewidth=2
    )

    ax.text(
        0.85,
        energy,
        f"{i+1}",
        va="center",
        fontsize=8
    )

ax.axhline(
    HOMO,
    color="blue",
    linestyle="--",
    alpha=0.6
)

ax.axhline(
    LUMO,
    color="red",
    linestyle="--",
    alpha=0.6
)

ax.annotate(
    f"HOMO = {HOMO:.3f} eV",
    xy=(0.8, HOMO),
    xytext=(1.15, HOMO),
    fontsize=9,
    color="blue",
    arrowprops=dict(arrowstyle="->", color="blue")
)

ax.annotate(
    f"LUMO = {LUMO:.3f} eV",
    xy=(0.8, LUMO),
    xytext=(1.15, LUMO),
    fontsize=9,
    color="red",
    arrowprops=dict(arrowstyle="->", color="red")
)

ax.set_xlim(0, 2.8)
ax.set_ylabel("Energy (eV)")
ax.set_title("Cyclohexane Molecular Orbital Energy Levels")
ax.set_xticks([])
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    "cyclohexane_energy_levels.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()



data = np.column_stack((
    np.arange(1, N+1),
    energies,
    occupations
))

np.savetxt(
    "cyclohexane_MO_energies.csv",
    data,
    delimiter=",",
    header="MO,Energy_eV,Occupation",
    comments="",
    fmt=["%d", "%.10f", "%d"]
)

print("\nSaved:")
print("- cyclohexane_energy_levels.png")
print("- cyclohexane_MO_energies.csv")
