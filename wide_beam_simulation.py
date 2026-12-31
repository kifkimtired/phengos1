"""
Phase 2, step 1: wide parallel beam, spherical cell, disc detector at the centre.
Ray optics only (Snell + thin-film Fresnel); diffraction is not included.
Keep this file in the same folder as cell_light_simulation.py.
"""
import numpy as np
import matplotlib.pyplot as plt
from tmm import coh_tmm
from cell_light_simulation import (
    CELL_RADIUS, SOURCE_DISTANCE, MEMBRANE_THICKNESS, N_MEMBRANE,
    SALT_OUTSIDE, SALT_CYTOSOL, N_WL, N_WATER, WL_TABLE, ABS_TABLE,
    MEM_WL, MEM_MUA, SOURCES, simulate)

# >>> ENTER YOUR VALUES HERE <<<
BEAM_RADIUS = 15e-6       # m
DETECTOR_RADIUS = 0.5e-6  # m (disc facing the beam, smaller than the cell)
N_RAYS = 100


def offset_at_detector(b, n1, n2):
    """Distance from the axis where a ray entering at height b crosses the detector plane."""
    theta_i = np.arcsin(b / CELL_RADIUS)
    theta_t = np.arcsin(n1 * np.sin(theta_i) / n2)
    return b - CELL_RADIUS * np.cos(theta_i) * np.tan(theta_i - theta_t)


def largest_collected_height(n1, n2):
    """Bisection: the outermost ray that still hits the detector (and is in the beam)."""
    low, high = 0.0, min(BEAM_RADIUS, CELL_RADIUS * (1 - 1e-9))
    if offset_at_detector(high, n1, n2) <= DETECTOR_RADIUS:
        return high
    for _ in range(60):
        mid = (low + high) / 2
        if offset_at_detector(mid, n1, n2) <= DETECTOR_RADIUS:
            low = mid
        else:
            high = mid
    return low


def ray_transmission(b, wavelength, n1, n2, alpha):
    """Fraction of one ray's power that survives from the source to the detector."""
    theta_i = np.arcsin(b / CELL_RADIUS)
    theta_t = np.arcsin(n1 * np.sin(theta_i) / n2)
    theta_m = np.arcsin(n1 * np.sin(theta_i) / N_MEMBRANE)

    # Membrane: average of the two polarisations (unpolarised light)
    T = np.mean([coh_tmm(pol, [n1, N_MEMBRANE, n2],
                         [np.inf, MEMBRANE_THICKNESS, np.inf],
                         theta_i, wavelength)["T"] for pol in ("s", "p")])
    mu = np.interp(wavelength, MEM_WL, MEM_MUA)                  # 1/cm
    T *= np.exp(-mu * MEMBRANE_THICKNESS * 1e-7 / np.cos(theta_m))

    outside = SOURCE_DISTANCE + CELL_RADIUS * (1 - np.cos(theta_i))
    inside = CELL_RADIUS * np.cos(theta_i) / np.cos(theta_i - theta_t)
    return T * np.exp(-alpha * (outside + inside))


def wide_beam(intensity, wavelength):
    """Return (power on detector in W, mean intensity on detector in W/cm^2)."""
    if not 0 < DETECTOR_RADIUS < CELL_RADIUS:
        raise ValueError("Detector radius must be between 0 and the cell radius.")
    n_water = np.interp(wavelength, N_WL, N_WATER)
    n1, n2 = n_water + SALT_OUTSIDE, n_water + SALT_CYTOSOL
    if n2 < n1:
        raise ValueError("This script assumes the cytosol index is not below the outside index.")
    alpha = np.interp(wavelength, WL_TABLE, ABS_TABLE)           # 1/m

    # Split the collected part of the beam into rings of equal area
    b_max = largest_collected_height(n1, n2)
    heights = b_max * np.sqrt((np.arange(N_RAYS) + 0.5) / N_RAYS)
    ring_area_cm2 = np.pi * (b_max * 100) ** 2 / N_RAYS

    power = sum(intensity * ring_area_cm2 *
                ray_transmission(b, wavelength, n1, n2, alpha) for b in heights)
    detector_area_cm2 = np.pi * (DETECTOR_RADIUS * 100) ** 2
    return power, power / detector_area_cm2


def main():
    beam_area_cm2 = np.pi * (BEAM_RADIUS * 100) ** 2
    print(f"Beam radius: {BEAM_RADIUS * 1e6:g} um (source intensity does not depend on it)")

    for intensity, wavelength in SOURCES:
        power, mean_intensity = wide_beam(intensity, wavelength)
        single = simulate(intensity, wavelength)["at_detector"]
        print(f"{wavelength:6.0f} nm | source {intensity:.3e} W/cm^2 | "
              f"total beam power {intensity * beam_area_cm2:.4e} W")
        print(f"{wavelength:6.0f} nm | single ray {single:.6e} W/cm^2 | "
              f"wide beam {mean_intensity:.6e} W/cm^2 | power {power:.4e} W")

    wavelengths = np.linspace(200, 1300, 111)
    single = [100 * simulate(1.0, w)["at_detector"] for w in wavelengths]
    wide = [100 * wide_beam(1.0, w)[1] for w in wavelengths]
    plt.plot(wavelengths, single, label="Single ray")
    plt.plot(wavelengths, wide, label="Wide beam, disc detector")
    plt.xlabel("Wavelength from source (nm)")
    plt.ylabel("Detector intensity / source intensity (%)")
    plt.title("Single ray vs wide beam")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()
