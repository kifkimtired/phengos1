"""
Gaussian beam -> spherical cell (cytosol + thin membrane) -> disc detector at the centre.
Full Mie solution (diffraction and interference included) using scattnlay.
Keep this file in the same folder as cell_light_simulation.py.
Run:  py -3.12 mie_beam_simulation.py
"""
import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial.laguerre import laggauss
from numpy.polynomial.legendre import leggauss
from scattnlay import fieldnlay
from tmm import coh_tmm
from cell_light_simulation import (
    CELL_RADIUS, SOURCE_DISTANCE, MEMBRANE_THICKNESS, N_MEMBRANE,
    SALT_OUTSIDE, SALT_CYTOSOL, N_WL, N_WATER, WL_TABLE, ABS_TABLE,
    MEM_WL, MEM_MUA, SOURCES, simulate)

# >>> ENTER YOUR VALUES HERE <<<
BEAM_RADIUS = 15e-6       # m, Gaussian 1/e^2 intensity radius at the cell centre
DETECTOR_RADIUS = 0.5e-6  # m, disc facing the beam

# Accuracy settings (raise them to test convergence)
BEAM_ANGLES = (4, 8)      # (tilt angles, directions around the axis)
DISC_POINTS = (60, 8)     # (radial, around the axis)
CHECK_CONVERGENCE = True  # repeat the first wavelength with finer settings


def disc_points(n_r, n_phi):
    """Sample points and area-average weights on the detector disc."""
    x, w = leggauss(n_r)
    r = DETECTOR_RADIUS * (x + 1) / 2
    wr = w * r / np.sum(w * r)
    phi = 2 * np.pi * (np.arange(n_phi) + 0.5) / n_phi
    points = np.array([(ri * np.cos(p), ri * np.sin(p), 0.0) for ri in r for p in phi])
    return points, np.repeat(wr, n_phi) / n_phi


def beam_directions(k, n_theta, n_phi):
    """A Gaussian beam as a sum of tilted plane waves: (rotation matrix, weight)."""
    t, wt = laggauss(n_theta)
    out = []
    for ti, wi in zip(t, wt):
        theta = np.arcsin(2 * np.sqrt(ti) / (k * BEAM_RADIUS))
        for phi in 2 * np.pi * (np.arange(n_phi) + 0.5) / n_phi:
            c, s = np.cos(phi), np.sin(phi)
            rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            ry = np.array([[np.cos(theta), 0, np.sin(theta)], [0, 1, 0],
                           [-np.sin(theta), 0, np.cos(theta)]])
            out.append((rz @ ry @ rz.T, wi / n_phi))
    return out


def fields(x, m, points):
    """E and H at points given in size-parameter units (wavenumber times position)."""
    _, E, H = fieldnlay(x, m, points[:, 0].copy(), points[:, 1].copy(), points[:, 2].copy())
    return np.array(E).reshape(-1, 3), np.array(H).reshape(-1, 3)


def flux_z(E, H):
    return 0.5 * np.real(E[:, 0] * np.conj(H[:, 1]) - E[:, 1] * np.conj(H[:, 0]))


def detector_ratio(wavelength, angles=BEAM_ANGLES, disc=DISC_POINTS, membrane=True):
    """Mean detector intensity divided by the source's peak intensity."""
    d = MEMBRANE_THICKNESS * 1e-9
    if not 0 < DETECTOR_RADIUS < CELL_RADIUS - d:
        raise ValueError("The detector must fit inside the cytosol.")
    lam = wavelength * 1e-9
    if BEAM_RADIUS < 2 * lam:
        raise ValueError("BEAM_RADIUS must be at least two wavelengths.")

    n_water = np.interp(wavelength, N_WL, N_WATER)
    n_out, n_cyt = n_water + SALT_OUTSIDE, n_water + SALT_CYTOSOL
    alpha = np.interp(wavelength, WL_TABLE, ABS_TABLE)              # water, 1/m
    mu_mem = 100 * np.interp(wavelength, MEM_WL, MEM_MUA)           # membrane, 1/m

    # Absorption enters as the imaginary part of each refractive index
    k_cyt = alpha * lam / (4 * np.pi)
    k_mem = mu_mem * lam / (4 * np.pi)
    k = 2 * np.pi * n_out / lam                                     # outside wavenumber
    x = np.array([k * (CELL_RADIUS - d), k * CELL_RADIUS])          # core, then membrane
    m = np.array([(n_cyt + 1j * k_cyt) / n_out, (N_MEMBRANE + 1j * k_mem) / n_out])

    if not membrane:
        m[1] = m[0]                         # replace the membrane with cytosol
    pts, weights = disc_points(*disc)
    directions = beam_directions(k, *angles)
    rotated = np.vstack([(k * pts) @ R for R, _ in directions])     # one call for all
    E_all, H_all = fields(x, m, rotated)

    E = np.zeros((len(pts), 3), dtype=complex)
    H = np.zeros_like(E)
    for i, (R, w) in enumerate(directions):
        part = slice(i * len(pts), (i + 1) * len(pts))
        E += w * E_all[part] @ R.T
        H += w * H_all[part] @ R.T

    # Reference: the same code with no cell (index ratio 1) gives the incident wave
    E0, H0 = fields(x, np.ones(2, dtype=complex), k * pts[:1])
    ratio = np.sum(weights * flux_z(E, H)) / flux_z(E0, H0)[0]

    # Water between the source and the cell
    ratio *= np.exp(-alpha * SOURCE_DISTANCE)
    if not 0.5 < ratio < 1.5:
        print(f"WARNING: unusual result at {wavelength} nm ({ratio:.3f}). "
              "Check settings and numerical stability.")
    return ratio


def stage_values(intensity, wavelength, full_ratio, bare_ratio):
    """Intensity (W/cm^2) and wavelength (nm) before and after each part of the cell."""
    n_water = np.interp(wavelength, N_WL, N_WATER)
    n_out, n_cyt = n_water + SALT_OUTSIDE, n_water + SALT_CYTOSOL
    alpha = np.interp(wavelength, WL_TABLE, ABS_TABLE)
    mu = np.interp(wavelength, MEM_WL, MEM_MUA)                     # 1/cm
    T = coh_tmm("s", [n_out, N_MEMBRANE, n_cyt],
                [np.inf, MEMBRANE_THICKNESS, np.inf], 0, wavelength)["T"]
    T *= np.exp(-mu * MEMBRANE_THICKNESS * 1e-7)

    # Average of the Gaussian beam over the detector-sized spot
    q = 2 * (DETECTOR_RADIUS / BEAM_RADIUS) ** 2
    arriving = intensity * np.exp(-alpha * SOURCE_DISTANCE) * (1 - np.exp(-q)) / q
    lam_out, lam_mem, lam_cyt = (wavelength / n for n in (n_out, N_MEMBRANE, n_cyt))
    return {
        "membrane": (arriving, arriving * T, lam_out, lam_cyt, lam_mem),
        "after": (arriving * T, intensity * full_ratio, lam_cyt, lam_cyt, None),
        "direct": (arriving, intensity * bare_ratio, lam_out, lam_cyt, None),
    }


def stage_figure(title, wl, rows, before_label, after_label):
    """Four panels: intensity, power, change and wavelength."""
    before, after, lam_before, lam_after = (np.array([r[i] for r in rows]) for i in range(4))
    area = np.pi * (DETECTOR_RADIUS * 100) ** 2                     # cm^2
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(8, 11))
    for ax, scale, name in ((axes[0], 1, "Intensity (W/cm^2)"),
                            (axes[1], area, "Power on spot (W)")):
        ax.plot(wl, before * scale, "o", mfc="none", label=before_label)
        ax.plot(wl, after * scale, "x", label=after_label)
        ax.set_ylabel(name)
        if before.max() > 10 * before.min():
            ax.set_yscale("log")
        ax.legend()
    axes[2].plot(wl, 100 * (after / before - 1), "o-")
    axes[2].set_ylabel("Change (%)")
    axes[3].plot(wl, lam_before, label=before_label)
    axes[3].plot(wl, lam_after, "--", label=after_label)
    if rows[0][4] is not None:
        axes[3].plot(wl, [r[4] for r in rows], ":", label="Inside membrane")
    axes[3].set_ylabel("Wavelength (nm)")
    axes[3].set_xlabel("Vacuum wavelength from source (nm)")
    axes[3].legend()
    for ax in axes:
        ax.grid(True)
    axes[0].set_title(title)
    fig.tight_layout()


def main():
    beam_area_cm2 = np.pi * (BEAM_RADIUS * 100) ** 2 / 2            # Gaussian beam
    detector_area_cm2 = np.pi * (DETECTOR_RADIUS * 100) ** 2

    if CHECK_CONVERGENCE:
        w = SOURCES[0][1]
        normal = detector_ratio(w)
        fine = detector_ratio(w, (8, 16), (120, 16))
        print(f"Convergence at {w:.0f} nm: normal {100 * normal:.5f} %, "
              f"fine {100 * fine:.5f} %\n")

    results = {}
    for intensity, wavelength in SOURCES:
        if wavelength not in results:
            print(f"Calculating {wavelength:.0f} nm ...", flush=True)
            results[wavelength] = detector_ratio(wavelength)
        detector = intensity * results[wavelength]
        print(f"  source {intensity:.3e} W/cm^2 | detector {detector:.6e} W/cm^2 "
              f"({100 * results[wavelength]:.5f} %)\n"
              f"  beam power {intensity * beam_area_cm2:.3e} W | "
              f"detector power {detector * detector_area_cm2:.3e} W")

    # Second Mie run without the membrane: cytosol acting directly on the source beam
    print("Calculating the no-membrane case ...", flush=True)
    bare = {w: detector_ratio(w, membrane=False) for w in results}
    ordered = sorted(SOURCES, key=lambda item: item[1])
    stages = [stage_values(i, w, results[w], bare[w]) for i, w in ordered]
    source_wl = [w for _, w in ordered]
    for key, title, a, b in (
            ("membrane", "1) What the membrane does", "Before membrane", "After membrane"),
            ("after", "2) Cytosol, after the membrane", "After membrane", "At detector"),
            ("direct", "3) Cytosol only, no membrane", "From source", "At detector")):
        stage_figure(title, source_wl, [s[key] for s in stages], a, b)

    plt.figure()
    wl = sorted(results)
    plt.plot(wl, [100 * simulate(1.0, w)["at_detector"] for w in wl], "o-", label="Single ray")
    plt.plot(wl, [100 * results[w] for w in wl], "x-", label="Gaussian beam, Mie")
    plt.xlabel("Wavelength from source (nm)")
    plt.ylabel("Detector intensity / source intensity (%)")
    plt.title("Single ray vs full Mie calculation")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()
