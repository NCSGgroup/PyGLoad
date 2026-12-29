"""
Seasonal geocentre motion of ITRF2020 (Altamimi et al., 2023, J. Geod. 97:47, Table 3; Rebischung et al., 2024).

ITRF2020 gives seasonal station motions relative to the centre of mass (CM), as sensed by satellite laser ranging. NGL's
IGS20 series carry this seasonal translation, and only this one: they contain no day-to-day geocentre motion. Subtracting
the motion of the centre of figure (CF) relative to CM therefore places them in the CF frame. The values are those of NGL's
CM:CF files (loadpredictions/cmcf), here for any station and epoch.
"""
import numpy as np

# motion of CF relative to CM: amplitude [mm] and phase [deg] of x(t) = sum_i A_i cos(2 pi i t - phi_i), t in years
ITRF2020_CF_CM = {'X': ((1.23, -123.2), (0.49, 107.2)),
                  'Y': ((3.48, 152.9), (0.22, 1.6)),
                  'Z': ((2.76, -139.5), (1.19, 30.5))}


def itrf2020_translation(t, average=0.0):
    """
    :param t: decimal years
    :param average: length of the averaging interval centred on t [years], e.g. 1/12 for monthly means
    :return: (n, 3) motion of CF relative to CM in Earth-fixed X, Y, Z [m]; a displacement in CM minus this translation
             (projected on the station's up, north or east) is the displacement in CF
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    T = np.zeros((t.size, 3))
    for k, axis in enumerate('XYZ'):
        for i, (amplitude, phase) in enumerate(ITRF2020_CF_CM[axis], start=1):
            T[:, k] += 1e-3 * amplitude * np.sinc(i * average) * np.cos(2 * np.pi * i * t - np.radians(phase))
    return T
