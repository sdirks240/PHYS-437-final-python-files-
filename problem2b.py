
import numpy as np


# Problem 2(b)


# Given constants
B = 7.619964  # eV Angstrom^2

# Electron density
ns_cm = 1.0e14  # cm^-2
ns_m = ns_cm * 1e4  # m^-2


# Fermi wave vector and Fermi energy


ns_A = ns_cm * 1e-16  # Angstrom^-2

kF = np.sqrt(2 * np.pi * ns_A)

EF = B * kF**2 / 2


#Calculate density of states



gA_A = 1 / (np.pi * B)  # eV^-1 Angstrom^-2

gA_m = gA_A * 1e20  # eV^-1 m^-2

#mean kinetic energy


mean_energy = EF / 2


# Integrate DOS



ns_DOS = gA_m * EF


energy_grid = np.linspace(0, EF, 10001)
DOS_grid = np.full_like(energy_grid, gA_m)

ns_numerical = np.trapz(DOS_grid, energy_grid)



print("2D DENSITY OF STATES")
print("------------------------------")

print(f"kF = {kF:.8f} Angstrom^-1")
print(f"EF = {EF:.8f} eV")

print(f"\nDOS = {gA_A:.8f} states/(eV Angstrom^2)")
print(f"DOS = {gA_m:.8e} states/(eV m^2)")

print(f"\nMean kinetic energy = {mean_energy:.8f} eV")

print("\nDENSITY VERIFICATION")
print("------------------------------")

print(f"Specified density = {ns_m:.8e} m^-2")
print(f"Analytical DOS density = {ns_DOS:.8e} m^-2")
print(f"Numerical DOS density = {ns_numerical:.8e} m^-2")

print(f"Relative error = {abs(ns_numerical-ns_m)/ns_m:.3e}")

assert np.isclose(ns_DOS, ns_m, rtol=1e-10)
assert np.isclose(ns_numerical, ns_m, rtol=1e-8)

print("\nDOS VERIFICATION PASSED.")
