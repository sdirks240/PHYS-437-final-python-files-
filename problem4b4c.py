
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from itertools import product


# Problem 4(b)




a = 5.43                    # Angstrom
B = 7.619964                # eV Angstrom^2
Ry = 13.605693122994         # eV

gc_values = [11, 19, 27]

N_points = 401
s_values = np.linspace(0, 1, N_points)


V = {
    3: -0.21 * Ry,
    8:  0.04 * Ry,
    11: 0.08 * Ry
}

print("Form factors (eV):")
for shell, value in V.items():
    print(f"V_{shell} = {value:.10f}")




def generate_basis(gc):

    limit = int(np.ceil(np.sqrt(gc)))

    basis = []

    for gx, gy, gz in product(
        range(-limit, limit + 1), repeat=3
    ):


        all_even = (
            gx % 2 == 0
            and gy % 2 == 0
            and gz % 2 == 0
        )

        all_odd = (
            gx % 2 != 0
            and gy % 2 != 0
            and gz % 2 != 0
        )

        g_squared = gx**2 + gy**2 + gz**2

        if (all_even or all_odd) and g_squared <= gc:
            basis.append((gx, gy, gz))

   
    basis.sort()

    return np.array(basis, dtype=int)


bases = {
    gc: generate_basis(gc)
    for gc in gc_values
}

print("\nBasis sizes:")

for gc, basis in bases.items():
    print(f"gc = {gc:2d}: N_PW = {len(basis)}")




for gc, basis in bases.items():

    basis_set = set(map(tuple, basis))

    
    for g in basis_set:
        assert tuple(-np.array(g)) in basis_set

    
    for gx, gy, gz in basis:

        assert gx**2 + gy**2 + gz**2 <= gc

        all_even = gx % 2 == gy % 2 == gz % 2
        assert all_even

print("\nAll basis checks passed.")




def hamiltonian(k_s, basis):

    N = len(basis)

    H = np.zeros((N, N), dtype=float)

    
    k_factor = 2 * np.pi / a

    for i in range(N):

        gi = basis[i]

       
        qx = k_s + gi[0]
        qy = gi[1]
        qz = gi[2]

        H[i, i] = (
            B / 2
            * k_factor**2
            * (qx**2 + qy**2 + qz**2)
        )

        for j in range(i + 1, N):

            gj = basis[j]

          
            dg = gi - gj

            shell = int(np.dot(dg, dg))

           
            if shell in V:

                phase = (
                    np.pi / 4
                    * np.sum(dg)
                )

                potential = (
                    2 * V[shell] * np.cos(phase)
                )

                H[i, j] = potential
                H[j, i] = potential

    return H




def calculate_eigenvalues(s, basis):

    H = hamiltonian(s, basis)

    
    herm_error = np.max(
        np.abs(H - H.T.conj())
    )

    assert herm_error < 1e-12

  
    eigenvalues = np.linalg.eigvalsh(H)

   
    return eigenvalues[:8]




band_results = {}

for gc in gc_values:

    basis = bases[gc]

    print(f"\nCalculating gc = {gc} ...")

    energies = np.array([
        calculate_eigenvalues(s, basis)
        for s in s_values
    ])

    band_results[gc] = energies

    print("Calculation complete.")



def find_fifth_band_minimum(basis, energies):

    fifth = energies[:, 4]

  
    candidate_indices = []

    for i in range(1, len(fifth) - 1):

        if (
            fifth[i] <= fifth[i-1]
            and fifth[i] <= fifth[i+1]
        ):
            candidate_indices.append(i)

   
    candidate_points = [
        (0.0, fifth[0]),
        (1.0, fifth[-1])
    ]

   
    for i in candidate_indices:

        left = s_values[i-1]
        right = s_values[i+1]

        result = minimize_scalar(
            lambda s: calculate_eigenvalues(
                s, basis
            )[4],
            bounds=(left, right),
            method="bounded",
            options={"xatol": 1e-12}
        )

        if result.success:
            candidate_points.append(
                (result.x, result.fun)
            )

   
    s_min, E_min = min(
        candidate_points,
        key=lambda item: item[1]
    )

    return s_min, E_min



results = {}

for gc in gc_values:

    energies = band_results[gc]
    basis = bases[gc]


    E4_gamma = energies[0, 3]

 
    E5_gamma = energies[0, 4]

 
    s_min, E5_min = find_fifth_band_minimum(
        basis, energies
    )

   
    gap_path = E5_min - E4_gamma
    gap_gamma = E5_gamma - E4_gamma

    results[gc] = {
        "N": len(basis),
        "E4_gamma": E4_gamma,
        "E5_gamma": E5_gamma,
        "s_min": s_min,
        "E5_min": E5_min,
        "gap_path": gap_path,
        "gap_gamma": gap_gamma
    }




print("\n")
print("=" * 100)
print("PROBLEM 4(b): NUMERICAL RESULTS")
print("=" * 100)

print(
    f"{'gc':>5} {'N_PW':>7} "
    f"{'s_min':>13} {'E5_min (eV)':>16} "
    f"{'E4(Gamma) (eV)':>17} "
    f"{'Path gap (eV)':>16} "
    f"{'Gamma gap (eV)':>16}"
)

for gc in gc_values:

    r = results[gc]

    print(
        f"{gc:5d} {r['N']:7d} "
        f"{r['s_min']:13.8f} "
        f"{r['E5_min']:16.8f} "
        f"{r['E4_gamma']:17.8f} "
        f"{r['gap_path']:16.8f} "
        f"{r['gap_gamma']:16.8f}"
    )




fig, ax = plt.subplots(figsize=(11, 7))


colors = plt.cm.tab10(np.arange(8))


line_styles = {
    11: "-",
    19: "--",
    27: ":"
}

for gc in gc_values:

    energies = band_results[gc]
    reference = results[gc]["E4_gamma"]

    for band in range(8):

        label = None

      
        if band == 0:
            label = f"$g_c={gc}$"

        ax.plot(
            s_values,
            energies[:, band] - reference,
            color=colors[band],
            linestyle=line_styles[gc],
            linewidth=1.5,
            label=label
        )

  
    ax.scatter(
        results[gc]["s_min"],
        results[gc]["E5_min"] - reference,
        color="black",
        marker="o",
        s=30,
        zorder=5
    )

ax.axhline(
    0,
    color="black",
    linewidth=0.8,
    alpha=0.6
)

ax.set_xlabel(
    r"$s$ in $\mathbf{k}=(2\pi/a)(s,0,0)$"
)

ax.set_ylabel(
    r"$E_n(\mathbf{k})-E_4(\Gamma)$ (eV)"
)

ax.set_title(
    "Silicon empirical pseudopotential: "
    "Plane-wave basis convergence"
)

ax.set_xlim(0, 1)
ax.grid(True, alpha=0.25)

ax.legend(
    title="Basis cutoff",
    loc="best"
)

fig.tight_layout()

fig.savefig(
    "problem4b_band_convergence.png",
    dpi=300
)

plt.show()




np.savetxt(
    "problem4b_results.csv",
    np.array([
        [
            gc,
            results[gc]["N"],
            results[gc]["s_min"],
            results[gc]["E5_min"],
            results[gc]["E4_gamma"],
            results[gc]["gap_path"],
            results[gc]["gap_gamma"]
        ]
        for gc in gc_values
    ]),
    delimiter=",",
    header=(
        "gc,N_PW,s_min,E5_min,E4_gamma,"
        "path_gap,gamma_gap"
    ),
    comments=""
)

print("\nSaved:")
print("problem4b_band_convergence.png")
print("problem4b_results.csv")
print("\nAll calculations completed.")





# Problem 4(c)


V0 = 2.30  # eV


gc = 27
basis = bases[gc]

s_test = 0.37


H = hamiltonian(s_test, basis)


H_shifted = H + V0 * np.eye(len(basis))



err_H = np.max(np.abs(H - H.conj().T))
err_shifted = np.max(
    np.abs(H_shifted - H_shifted.conj().T)
)

assert err_H < 1e-12
assert err_shifted < 1e-12



E_original, U_original = np.linalg.eigh(H)

E_shifted, U_shifted = np.linalg.eigh(H_shifted)



energy_shift_error = np.max(
    np.abs(E_shifted - (E_original + V0))
)

print("\nEigenvalue shift verification:")
print("Expected shift:", V0, "eV")
print("Maximum shift error:", energy_shift_error, "eV")

assert energy_shift_error < 1e-9



projector_errors = []

for n in range(len(E_original)):

    u = U_original[:, n]
    v = U_shifted[:, n]

    P_original = np.outer(u, u.conj())
    P_shifted = np.outer(v, v.conj())

    projector_errors.append(
        np.max(np.abs(P_original - P_shifted))
    )

max_projector_error = max(projector_errors)

print("\nEigenvector projector verification:")
print("Maximum projector error:", max_projector_error)





residuals = []

for n in range(len(E_original)):

    u = U_shifted[:, n]
    E = E_shifted[n]

    residual = (
        H_shifted @ u - E * u
    )

    residuals.append(
        np.linalg.norm(residual)
    )

max_residual = max(residuals)

print("\nEigenvector residual verification:")
print("Maximum residual:", max_residual)

assert max_residual < 1e-8



gap_original = E_original[4] - E_original[3]
gap_shifted = E_shifted[4] - E_shifted[3]

print("\nEnergy gap verification:")
print("Original gap:", gap_original, "eV")
print("Shifted gap:", gap_shifted, "eV")
print(
    "Gap difference:",
    abs(gap_original - gap_shifted),
    "eV"
)

assert abs(gap_original - gap_shifted) < 1e-9


print("\nAll Problem 4(c) verification checks passed.")

