"""
Microstrip Patch Antenna Design Equations
-------------------------------------------
These are the standard analytical formulas (Balanis' "Antenna Theory")
used to design a rectangular microstrip patch antenna.

Given: target resonant frequency (fr), substrate dielectric constant (er),
        substrate height (h)
We compute: patch Width (W) and Length (L)

This is the FORWARD problem (dimensions -> frequency is easy).
The REVERSE problem (frequency -> dimensions) normally takes engineers
several iterations of calculate -> simulate -> adjust. That's the problem
our ML model will learn to solve instantly.
"""

import numpy as np

C = 3e8  # speed of light (m/s)


def patch_width(fr, er):
    """Calculate patch width (W) for a target resonant frequency (Hz)."""
    return C / (2 * fr) * np.sqrt(2 / (er + 1))


def effective_dielectric_constant(er, h, W):
    """Effective dielectric constant, accounting for fringing fields."""
    return (er + 1) / 2 + (er - 1) / 2 * (1 + 12 * h / W) ** -0.5


def length_extension(h, er_eff, W):
    """Extra electrical length caused by fringing fields at the patch edges."""
    num = (er_eff + 0.3) * (W / h + 0.264)
    den = (er_eff - 0.258) * (W / h + 0.8)
    return 0.412 * h * (num / den)


def patch_length(fr, er, h):
    """Calculate the physical patch length (L) for a target frequency."""
    W = patch_width(fr, er)
    er_eff = effective_dielectric_constant(er, h, W)
    dL = length_extension(h, er_eff, W)
    L_eff = C / (2 * fr * np.sqrt(er_eff))
    L = L_eff - 2 * dL
    return L, W, er_eff


def resonant_frequency_from_dims(L, W, er, h):
    """FORWARD calculation: given dimensions, compute actual resonant frequency.
    Used to verify our design equations and to simulate 'real world' behaviour
    with small manufacturing tolerances added later.
    """
    er_eff = effective_dielectric_constant(er, h, W)
    dL = length_extension(h, er_eff, W)
    L_eff = L + 2 * dL
    fr = C / (2 * L_eff * np.sqrt(er_eff))
    return fr


def approx_bandwidth_percent(h, er, W, L):
    """Simple approximate impedance bandwidth (%) using a common empirical
    relation based on substrate height / wavelength and Q factor trends.
    Good enough for realistic *relative* training signal, not a lab-grade tool.
    """
    er_eff = effective_dielectric_constant(er, h, W)
    fr = resonant_frequency_from_dims(L, W, er, h)
    wavelength = C / fr
    bw = 3.771 * (h / wavelength) * (W / L) * (er - 1) / (er_eff ** 2)
    return bw * 100  # percent
