"""
Web interface for the cell light model. Keep in the same folder as your scripts.
Run:  py -3.12 -m streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
import cell_light_simulation as base
import wide_beam_simulation as wide

try:                                  # may be blocked on some computers
    import mie_beam_simulation as mie
except Exception as error:
    mie, mie_error = None, str(error)

st.set_page_config(page_title="Light into a simplified cell", layout="wide")
st.title("Phengos 1")
st.caption("A simplified scenario of biophotons (UPE) passing through cell membrane and cytosol ")
st.caption("The role of biophotons, or ultraweak photon emission (UPE), in cell-to-cell communication remains a subject of debate. Authors such as Laager (2015) have presented various hypotheses and perspectives in its favour. To understand and ultimately settle this debate, it is necessary to characterise the properties of UPE, the path along which it travels and the structures with which it interacts. A UPE beam travelling towards and entering a cell, for instance, would interact with two of the cell's major components: the cell membrane and the cytosol. Phegnos 1 provides a computational environment for modelling this scenario, using Mie theory, with intensity expressed in W/cm² and wavelength in nm. It does not yet account for the dynamic nature of the cell membrane or for the different types of metabolites, electron carriers and proteins within the cell. As the dataset is still at a preliminary stage, contributions are welcome, particularly experimental data, which would be especially valuable. Prospective contributors may get in touch at mahad.shahidd@gmail.com. ")

side = st.sidebar
side.header("Parameters")
intensity = side.number_input("Source intensity (W/cm²)", min_value=0.0,
                              value=1.53e-20, format="%.3e")
wavelength = side.slider("Wavelength (nm)", 200, 1300, 550)
radius = side.slider("Cell radius (µm)", 5.0, 20.0, 10.0) * 1e-6
distance = side.slider("source to membrane (µm)", 0.0, 500.0, 100.0) * 1e-6
thickness = side.slider("Membrane thickness (nm)", 3.0, 10.0, 5.0)
beam = side.slider("UPE Beam radius (µm)", 3.0, 30.0, 15.0) * 1e-6
detector = side.slider("Detector radius (µm)", 0.1, 3.0, 0.5) * 1e-6

# Pass the chosen values to the existing scripts
modules = [base, wide] + ([mie] if mie else [])
for module in modules:
    module.CELL_RADIUS = radius
    module.SOURCE_DISTANCE = distance
    module.MEMBRANE_THICKNESS = thickness
for module in modules[1:]:
    module.BEAM_RADIUS = beam
    module.DETECTOR_RADIUS = detector

single_tab, wide_tab, mie_tab = st.tabs(["Single ray", "Wide beam", "Mie (diffraction)"])

with single_tab:
    r = base.simulate(intensity, wavelength)
    a, b, c = st.columns(3)
    a.metric("Intensity at detector (W/cm²)", f"{r['at_detector']:.6e}")
    b.metric("Photon flux (photons/cm²/s)", f"{r['photon_flux']:.4e}")
    c.metric("Wavelength in cytosol (nm)", f"{r['wavelength_cytosol']:.1f}")

    fraction = base.simulate(1.0, wavelength)
    st.subheader("Loss (% of source light)")
    st.table(pd.DataFrame({
        "Stage": ["Outside water", "Membrane reflection",
                  "Membrane absorption", "Cytosol water"],
        "Loss (%)": [f"{100 * fraction[key]:.6f}" for key in
                     ("lost_outside", "reflected", "lost_membrane", "lost_cytosol")]}))

    wl = np.arange(200, 1301, 10)
    results = [base.simulate(1.0, w) for w in wl]
    left, right = st.columns(2)
    left.subheader("Reaching detector (%)")
    left.line_chart(pd.DataFrame(
        {"percent": [100 * x["at_detector"] for x in results]}, index=wl))
    right.subheader("Wavelength (nm)")
    right.line_chart(pd.DataFrame(
        {"source": wl, "in cytosol": [x["wavelength_cytosol"] for x in results]}, index=wl))

with wide_tab:
    power, mean = wide.wide_beam(intensity, wavelength)
    a, b = st.columns(2)
    a.metric("Mean intensity on detector (W/cm²)", f"{mean:.6e}")
    b.metric("Power on detector (W)", f"{power:.4e}")
    st.write(f"Total beam power: {intensity * np.pi * (beam * 100) ** 2:.4e} W "
             "(uniform beam)")

with mie_tab:
    if mie is None:
        st.warning(f"The Mie calculation is unavailable on this computer: {mie_error}")
    elif st.button("Run Mie calculation"):
        try:
            with st.spinner("Calculating..."):
                ratio = mie.detector_ratio(wavelength)
            st.metric("Intensity on detector (W/cm²)", f"{intensity * ratio:.6e}")
            st.write(f"{100 * ratio:.5f} % of the source's peak intensity. Total beam "
                     f"power (Gaussian): {intensity * np.pi * (beam * 100) ** 2 / 2:.4e} W")
        except ValueError as problem:
            st.error(str(problem))