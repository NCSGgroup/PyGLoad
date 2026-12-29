"""
Earth-model sensitivity of forward loading (paper Sect. 3, Fig. 2c, d, i-l).

Load   : CSR RL06.3 mascon, January 2020, on the 2-deg grid of basis_comparison.py, kept over China only
         (cells whose centre lies in <data root>/input/shp/China/China.shp)
Points : the 1-deg grid nodes inside China (as basis_comparison.py)
Basis  : D-LGF (one disk per 2-deg cell), Love numbers to N = 13 000, CE frame
Models : PREM (reference), iasp91, ak135, PREM-hard, PREM-soft (Wang et al., 2012)
Also   : vertical displacement around one disk with the area of a 0.25-deg cell at 30 N (1 m EWH), relative to PREM,
         at 0-100 km from its centre.

Run from any folder:  python studies/China/earth_models.py
Results: <data root>/output/China_basis_comparison/earth_models.npz and earth_models.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root, so that `src` is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import FileTool
from src.utils.enums import LLN_Data, Displacement
from src.earth.love_numbers import LoveNumber
from src.basis.green.gf_basis import GreenFunctionBasis
from src.utils.geomath import GeoMathKit
from basis_comparison import load_mascon, china_mask, RES_LOAD, RES_PTS

MODELS = ('PREM', 'iasp91', 'ak135', 'PREMhard', 'PREMsoft')
N = 13000


def run():
    warnings.simplefilter('ignore', UserWarning)
    out_dir = FileTool.get_output_dir('China_basis_comparison')
    out_dir.mkdir(parents=True, exist_ok=True)
    ewh, lat, lon = load_mascon()
    lo2, la2 = np.meshgrid(lon, lat)
    ewh = np.where(china_mask(la2, lo2), ewh, 0.0)                       # load over China only
    plat1, plon1 = GeoMathKit.global_equal_distance_grid(RES_PTS)
    plo2, pla2 = np.meshgrid(plon1, plat1)
    inside = china_mask(pla2, plo2)
    plat, plon = pla2[inside], plo2[inside]
    dk = GreenFunctionBasis.from_grid(lat, lon, RES_LOAD, kernel='disk')
    x = dk.load_parameters(ewh, lat, lon)
    keep = x != 0
    dk = GreenFunctionBasis.from_grid(lat, lon, RES_LOAD, kernel='disk', mask=(ewh != 0))
    x = x[keep]
    # one disk with the area of a 0.25-deg cell at 30 N, points east of its centre
    one = GreenFunctionBasis.from_grid(np.array([30.0]), np.array([0.0]), 0.25, kernel='disk')
    dist_km = np.linspace(0, 100, 101)
    elat, elon = np.full(dist_km.size, 30.0), np.degrees(dist_km / 6371.0) / np.cos(np.radians(30.0))
    disp, near = {}, {}
    for m in MODELS:
        ln = LoveNumber().config(lmax=N, method=getattr(LLN_Data, m)).get_Love_number()
        disp[m] = np.array([dk.design_matrix(plat, plon, ln, c) @ x for c in (Displacement.Vertical, Displacement.North)])
        near[m] = one.design_matrix(elat, elon, ln, Displacement.Vertical)[:, 0]
        print(m, 'done', flush=True)
    ref = disp['PREM']
    radius_km = 6371.0 * np.radians(np.sqrt(0.25 * 0.25 * np.cos(np.radians(30.0)) / np.pi))
    lines = ['model,vertical_rms_mm,vertical_rms_pct,vertical_max_mm,north_rms_mm,near_disk_centre_pct,'
             'near_disk_max_pct_within_30km']
    print('signal: vertical RMS %.2f mm, north %.2f mm; %d points; disk radius %.1f km'
          % (1e3 * np.sqrt(np.mean(ref[0] ** 2)), 1e3 * np.sqrt(np.mean(ref[1] ** 2)), plat.size, radius_km))
    for m in MODELS[1:]:
        dv, dn = disp[m][0] - ref[0], disp[m][1] - ref[1]
        rel = 100 * (near[m] / near['PREM'] - 1)
        w = dist_km <= 30
        k = np.argmax(np.abs(rel[w]))
        lines.append('%s,%.3f,%.1f,%.2f,%.3f,%.1f,%.1f' % (
            m, 1e3 * np.sqrt(np.mean(dv ** 2)), 100 * np.sqrt(np.mean(dv ** 2)) / np.sqrt(np.mean(ref[0] ** 2)),
            1e3 * np.abs(dv).max(), 1e3 * np.sqrt(np.mean(dn ** 2)), rel[0], rel[w][k]))
        print(lines[-1], '(largest at %.0f km)' % dist_km[w][k])
    (out_dir / 'earth_models.csv').write_text('\n'.join(lines) + '\n')
    np.savez(out_dir / 'earth_models.npz', lat=plat, lon=plon, models=np.array(MODELS),
             disp=np.array([disp[m] for m in MODELS]), near_km=dist_km, near=np.array([near[m] for m in MODELS]),
             radius_km=radius_km)


if __name__ == '__main__':
    run()
