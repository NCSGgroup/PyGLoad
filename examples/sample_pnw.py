"""
Walk-through with the sample data (Zenodo, see doc/sample_data.md): monthly GNSS water storage over the Pacific Northwest
in about a minute, from a preprocessed GNSS data set to the comparison with GRACE.

    python examples/sample_pnw.py            # vertical only
    python examples/sample_pnw.py UNE        # vertical and horizontal, with a monthly common mode for N and E

Inputs, under <data root>/input/ (the sample data package unpacks into this layout):
    sample/PNW_dataset_UNE.npz                        508 NGL stations, monthly 2006-2022, U, N, E [m]; already
                                                      cleaned, corrected for NTAL + NTOL, and converted from CM to CF
                                                      (studies/GNSS_GRACE/run.py, step 1)
    mascon/CSR_RL0603_mascons_PNW_sample.nc           CSR RL06.3 mascons, 29-62 N, 137-104 W
    LLN/Wang.dat                                      load Love numbers (Wang et al., 2012)
    land_mask/land_mask_res0.1.h5                     0.1-degree land mask
Outputs in <data root>/output/sample_PNW/: series.csv (regional EWH, formal 1-sigma, mass, GRACE), summary.txt.
Expected: vertical r = 0.89, NSE = 0.79 (detrended), formal 1-sigma about 7 mm, in about a minute;
UNE r = 0.90, NSE = 0.81.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root, so that `src` is importable
import src as pgw
from src.config import FileTool
from src.preprocessing import GNSSDataset
from src.inversion.workflow import MonthlyInversion
from src.observations.grace import Mascon, remove_far_field, compare
from src.mesh.land import land_fraction

BOX = (41.0, 50.0, -125.0, -116.0)          # stations and comparison region (lat_min, lat_max, lon_min, lon_max)
RES, BUFFER = 0.5, 2.0                      # cell size; cells extend this far beyond the box [deg]
REFERENCE = ('2006-01', '2022-12')          # anomalies of GNSS and GRACE relative to the same months


def main(components='U'):
    t0 = time.time()
    out = FileTool.get_output_dir('sample_PNW')
    out.mkdir(parents=True, exist_ok=True)
    ds = GNSSDataset.load(FileTool.get_input_dir('sample/PNW_dataset_UNE.npz'))
    ds.components = tuple(components)
    print('%d stations, %d months, components %s' % (len(ds.names), len(ds.months), components))

    # 1. Earth model: PREM-based Love numbers of Wang et al. (2012), centre-of-figure frame (as the series)
    lln = pgw.LoveNumber().config(lmax=13000, method=pgw.LLN_Data.Wang).get_Love_number()
    lln.convert(pgw.Frame.CF)

    # 2. far field: the GRACE land load outside the cells (the ocean load is in NTOL, already removed). The sample grid
    # reaches 12 degrees beyond the box; the full study also adds the rest of the globe (0.2 mm RMS at the stations)
    b = BUFFER
    cells_box = (BOX[0] - b, BOX[1] + b, BOX[2] - b, BOX[3] + b)
    grace = Mascon.read(FileTool.get_input_dir('mascon/CSR_RL0603_mascons_PNW_sample.nc')).anomalies(REFERENCE)
    ds = remove_far_field(ds, grace, lln, exclude=cells_box, land=True)

    # 3. basis: one disk per 0.5-degree land cell (D-LGF); any other basis works the same way
    lat1 = np.arange(BOX[0] - b + RES / 2, BOX[1] + b, RES)
    lon1 = np.arange(BOX[2] - b + RES / 2, BOX[3] + b, RES)
    cells = pgw.GreenFunctionBasis.from_grid(lat1, lon1, RES, mask=land_fraction(lat1, lon1, RES) >= 0.3, kernel='disk')

    # 4. monthly regularised inversion (curvature), one alpha by GCV; horizontals get a monthly common mode
    inv = MonthlyInversion(cells, lln, ds, components=tuple(components),
                           R=pgw.regularization.curvature(cells.lat, cells.lon, RES), common_mode=('N', 'E'))
    res = inv.run(inv.choose_alpha(method='gcv'))

    # 5. regional series over the land in the box, its formal uncertainty, and the comparison with GRACE
    glat, glon = np.arange(BOX[0] + 0.125, BOX[1], 0.25), np.arange(BOX[2] + 0.125, BOX[3], 0.25)
    inside = land_fraction(glat, glon, 0.25) >= 0.5
    gnss = res.regional_series(glat, glon, inside)
    sigma = inv.regional_sigma(res, glat, glon, inside)
    mass = res.regional_mass(glat, glon, inside)
    gs = grace.regional_series(glat, glon, inside)
    stats = compare(res.months, gnss, grace.months, gs, detrend=True)
    summary = ('GNSS vs GRACE over the land in %s, %d common months, both detrended: r = %.2f, RMS = %.1f mm, '
               'NSE = %.2f, amplitude ratio = %.2f; formal 1-sigma of the GNSS series: median %.1f mm'
               % (BOX, stats['n'], stats['r'], 1e3 * stats['rms'], stats['nse'], stats['amplitude_ratio'],
                  1e3 * np.median(sigma)))
    g = dict(zip(grace.months, gs))
    rows = ['month,gnss_ewh_mm,gnss_sigma_mm,gnss_mass_gt,grace_ewh_mm'] + \
        ['%s,%.2f,%.2f,%.2f,%s' % (m, 1e3 * e, 1e3 * s, ms, '%.2f' % (1e3 * g[m]) if m in g else '')
         for m, e, s, ms in zip(res.months, gnss, sigma, mass)]
    (out / 'series.csv').write_text('\n'.join(rows) + '\n')
    (out / 'summary.txt').write_text(summary + '\n')
    print(summary)
    print('done in %.0f s; results in %s' % (time.time() - t0, out))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'U')
