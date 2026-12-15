
import numpy as np


# Problem 2(c)


# constants
e = 1.602176634e-19       # C
hbar = 6.582119569e-16    # eV s


a = 3.00                 # Angstrom
t = -1.00                # eV
delta_k = 0.0200         # Angstrom^-1


nu = 1.0



kF = np.pi * nu / (2 * a)

print("1D PERIODIC CHAIN")
print("------------------------------")
print(f"Filling nu = {nu:.4f}")
print(f"kF = {kF:.8f} Angstrom^-1")



def velocity(k):
    """
    Group velocity in Angstrom/s.
    k is in inverse Angstroms.
    """
    return -(2 * t * a / hbar) * np.sin(k * a)




I_analytical = (
    4 * e * t / (np.pi * hbar)
    * np.sin(np.pi * nu / 2)
    * np.sin(delta_k * a)
)

print("\nANALYTICAL CURRENT")
print("------------------------------")
print(f"I = {I_analytical:.12e} A")
print(f"I = {I_analytical * 1e6:.8f} microA")



# Midpoint numerical integration


def midpoint_current(N):

    dk = 2 * kF / N


    k = -kF + (np.arange(N) + 0.5) * dk


    shifted_k = k + delta_k

  
    v = velocity(shifted_k)


    integral = np.sum(v) * dk

  
    I = -e / np.pi * integral

    return I




print("\nMIDPOINT INTEGRATION")
print("---------------------------------------------")
print("Points       Current (A)       Error (%)")

for N in [1000, 2000, 4000]:

    I_num = midpoint_current(N)

    error = abs(I_num - I_analytical) / abs(I_analytical) * 100

    print(
        f"{N:5d}   {I_num: .12e}   {error:.8e}"
    )


assert I_analytical < 0

for N in [1000, 2000, 4000]:

    I_num = midpoint_current(N)

    assert np.isclose(
        I_num,
        I_analytical,
        rtol=1e-5,
        atol=1e-12
    )

print("\nMIDPOINT INTEGRATION VERIFICATION PASSED.")
