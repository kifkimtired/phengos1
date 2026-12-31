"""
Light from an outside source -> membrane -> cytosol -> detector at the cell centre.
Single collimated ray, head-on. Requires: pip install numpy matplotlib tmm
"""
import numpy as np
import matplotlib.pyplot as plt
from tmm import coh_tmm

# ============================================================
#  >>> ENTER YOUR VALUES HERE <<<
# (intensity in W/cm^2, vacuum wavelength in nm from 200 to 1300)
# Currently using the lowest intensity at every wavelength.
SOURCES = [(1.53e-20, float(w)) for w in range(200, 1301, 50)]
# ============================================================

# Model settings (change if needed)
CELL_RADIUS = 10e-6           # m (membrane to detector)
SOURCE_DISTANCE = 100e-6      # m (source to membrane)
MEMBRANE_THICKNESS = 5.0      # nm
N_MEMBRANE = 1.46             # lipid bilayer (held constant, approximate)
SALT_OUTSIDE = 0.002          # added to water's index for the outside solution
SALT_CYTOSOL = 0.004          # added to water's index for the cytosol

# Pure water absorption (wavelength in nm, coefficient in 1/cm)
# 350-750 nm: Pope & Fry and others (375 nm interpolated), NASA table
# https://oceancolor.sci.gsfc.nasa.gov/resources/docs/technical/volivch1err1.pdf
# Other values: Hale & Querry 1973, https://omlc.org/spectra/water/data/hale73.dat
WATER_ABS = [
    (200, 0.069), (225, 0.0274), (250, 0.0168), (275, 0.0107), (300, 0.0067),
    (325, 0.00418), (350, 0.000204), (375, 0.000107), (400, 0.0000663),
    (425, 0.0000478), (450, 0.0000922), (475, 0.000114), (500, 0.000204),
    (525, 0.000417), (550, 0.000565), (575, 0.000772), (600, 0.002224),
    (625, 0.002834), (650, 0.0034), (675, 0.00448), (700, 0.00624),
    (725, 0.01539), (750, 0.02857), (775, 0.024), (800, 0.02), (825, 0.028),
    (850, 0.043), (875, 0.056), (900, 0.068), (925, 0.144), (950, 0.39),
    (975, 0.45), (1000, 0.36), (1020, 0.27), (1040, 0.16), (1060, 0.12),
    (1080, 0.13), (1100, 0.17), (1120, 0.52), (1140, 0.66), (1160, 0.89),
    (1180, 1.04), (1200, 1.04), (1220, 0.95), (1240, 0.88), (1260, 0.89),
    (1280, 0.98), (1300, 1.11),
]
WL_TABLE = [w for w, a in WATER_ABS]
ABS_TABLE = [a * 100 for w, a in WATER_ABS]    # converted to 1/m

# Refractive index of water, rounded from the same study
N_WL = [200, 225, 250, 300, 350, 400, 500, 600, 700, 800, 900, 1000, 1200, 1400]
N_WATER = [1.396, 1.373, 1.362, 1.349, 1.343, 1.339, 1.335, 1.332, 1.331,
           1.329, 1.328, 1.327, 1.324, 1.321]

# Membrane absorption (same values as the spreadsheet)
# 200 nm: DMPC vesicles, Kocheril et al. 2023 (upper estimate)
#         https://doi.org/10.1063/5.0102149
# 225-500 nm: lipid PC 22:1 in methanol, Collins et al. 2017
#         https://doi.org/10.1594/PANGAEA.879580
LIPID_EPS = [                     # (nm, L/mol/cm)
    (200, 1100), (225, 77.12), (250, 4.26), (275, 2.50), (300, 1.47),
    (325, 1.10), (350, 0.84), (375, 0.79), (400, 0.66), (425, 0.62),
    (450, 0.54), (475, 0.55), (500, 0.46),
]
# 525-1075 nm: pig fat as a stand-in, van Veen et al. 2004, https://omlc.org/spectra/fat/
# 1100-1300 nm: lard as a stand-in, Watt et al. 2026 preprint
#   https://github.com/BohndiekLab/SWIR-tissue-chromophore-characterisations
FAT_MUA = [                       # (nm, 1/cm)
    (525, 0.01132), (550, 0.00773), (575, 0.00589), (600, 0.00466),
    (625, 0.00432), (650, 0.00471), (675, 0.00457), (700, 0.00323),
    (725, 0.00415), (750, 0.00972), (775, 0.00553), (800, 0.00403),
    (825, 0.00775), (850, 0.00637), (875, 0.01198), (900, 0.04633),
    (925, 0.1231), (950, 0.03799), (975, 0.01413), (1000, 0.02654),
    (1025, 0.0579), (1050, 0.06504), (1075, 0.04947), (1100, 0.05558),
    (1125, 0.07544), (1150, 0.273), (1175, 0.7309), (1200, 1.496),
    (1225, 1.271), (1250, 0.3508), (1275, 0.1838), (1300, 0.1438),
]
LIPID_CONC = 1.0                  # mol/L inside the bilayer (estimate)
MEM_WL = [w for w, e in LIPID_EPS] + [w for w, a in FAT_MUA]
MEM_MUA = ([np.log(10) * e * LIPID_CONC for w, e in LIPID_EPS]
           + [a for w, a in FAT_MUA])     # 1/cm

H = 6.62607015e-34            # Planck constant, J s
C = 2.99792458e8              # speed of light, m/s


def simulate(intensity, wavelength):
    """Follow the light stage by stage and return the results."""
    if intensity < 0:
        raise ValueError("Intensity cannot be negative.")
    if not WL_TABLE[0] <= wavelength <= WL_TABLE[-1]:
        raise ValueError("Wavelength must be between 200 and 1300 nm.")

    alpha = np.interp(wavelength, WL_TABLE, ABS_TABLE)

    n_water = np.interp(wavelength, N_WL, N_WATER)
    n_outside = n_water + SALT_OUTSIDE
    n_cytosol = n_water + SALT_CYTOSOL

    # 1. Outside medium (Beer-Lambert law)
    at_membrane = intensity * np.exp(-alpha * SOURCE_DISTANCE)

    # 2. Membrane (thin-film interference, head-on)
    film = coh_tmm("s",
                   [n_outside, N_MEMBRANE, n_cytosol],
                   [np.inf, MEMBRANE_THICKNESS, np.inf],
                   0, wavelength)
    reflected = at_membrane * film["R"]
    mu_membrane = np.interp(wavelength, MEM_WL, MEM_MUA)    # 1/cm
    membrane_fraction = 1 - np.exp(-mu_membrane * MEMBRANE_THICKNESS * 1e-7)
    absorbed = at_membrane * film["T"] * membrane_fraction
    transmitted = at_membrane * film["T"] - absorbed

    # 3. Cytosol, from membrane to centre
    at_detector = transmitted * np.exp(-alpha * CELL_RADIUS)

    photon_energy = H * C / (wavelength * 1e-9)

    return {
        "at_membrane": at_membrane,
        "reflected": reflected,
        "lost_outside": intensity - at_membrane,
        "lost_membrane": absorbed,
        "lost_cytosol": transmitted - at_detector,
        "transmitted": transmitted,
        "at_detector": at_detector,
        "photon_flux": at_detector / photon_energy,
        "wavelength_cytosol": wavelength / n_cytosol,
    }


def main():
    total = 0.0
    for intensity, wavelength in SOURCES:
        r = simulate(intensity, wavelength)
        total += r["at_detector"]

        print(f"\n=== {intensity} W/cm^2 at {wavelength} nm ===")
        print(f"Arriving at membrane:    {r['at_membrane']:.6e} W/cm^2")
        print(f"Reflected by membrane:   {r['reflected']:.6e} W/cm^2")
        print("Loss as % of source light:")
        for name, key in [("outside water", "lost_outside"),
                          ("membrane reflection", "reflected"),
                          ("membrane absorption", "lost_membrane"),
                          ("cytosol water", "lost_cytosol")]:
            print(f"   {name:22s}{100 * r[key] / intensity:.6f} %")
        cell_loss = r["reflected"] + r["lost_membrane"] + r["lost_cytosol"]
        print(f"   {'TOTAL LOSS BY CELL':22s}{100 * cell_loss / intensity:.6f} %")
        print(f"Entering the cell:       {r['transmitted']:.6e} W/cm^2")
        print(f"At central detector:     {r['at_detector']:.6e} W/cm^2")
        print(f"Photon flux:             {r['photon_flux']:.4e} photons/cm^2/s")
        print(f"Wavelength in cytosol:   {r['wavelength_cytosol']:.1f} nm")

    print(f"\nTotal intensity at detector: {total:.6e} W/cm^2")

    # One graph: wavelength from the source vs wavelength at the detector,
    # coloured by how much light gets through the membrane and cytosol
    wavelengths = np.linspace(200, 1300, 551)
    results = [simulate(1.0, w) for w in wavelengths]
    in_cytosol = [r["wavelength_cytosol"] for r in results]
    percent = [100 * r["at_detector"] / r["at_membrane"] for r in results]

    plt.plot(wavelengths, wavelengths, "k--", label="Vacuum value (same as source)")
    points = plt.scatter(wavelengths, in_cytosol, c=percent, s=14,
                         label="Inside cytosol (wavelength / n)")
    plt.colorbar(points, format="%.2f",
                 label="Gets through membrane and cytosol (%)")
    plt.xlabel("Wavelength from source (nm)")
    plt.ylabel("Wavelength at detector (nm)")
    plt.title("Source vs detected wavelength")
    plt.legend()
    plt.grid(True)

    # Intensity graph: your SOURCES on top, percentage reaching the detector below
    ordered = sorted(SOURCES, key=lambda item: item[1])
    source_wl = [w for i, w in ordered]
    source_i = [i for i, w in ordered]
    detector_i = [simulate(i, w)["at_detector"] for i, w in ordered]
    reaching = [100 * r["at_detector"] for r in results]   # source set to 1.0

    fig, (top, bottom) = plt.subplots(2, 1, sharex=True)
    top.plot(source_wl, source_i, "o", mfc="none", ms=9, label="At source")
    top.plot(source_wl, detector_i, "x", label="At detector")
    if max(source_i) > 10 * min(source_i):
        top.set_yscale("log")
    top.set_ylabel("Intensity (W/cm^2)")
    top.set_title("Intensity at source and detector")
    top.legend()
    top.grid(True)

    bottom.plot(wavelengths, reaching)
    bottom.set_xlabel("Wavelength from source (nm)")
    bottom.set_ylabel("Reaching detector (%)")
    bottom.grid(True)

    plt.show()


if __name__ == "__main__":
    main()
