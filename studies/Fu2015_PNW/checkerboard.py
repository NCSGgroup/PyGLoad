"""
Checkerboard test of the configuration checks (paper Fig. 3): what the GNSS network of Fu et al. (2015) resolves, for a
cell basis finer than the network and for Slepian functions below and above the degree limit.

Setup (as synthetic.py): 201 stations digitised from Fu et al. (2015), land cells of 0.25 deg over 39.5-51.5 N, coast
to 114.5 W; 1.5-deg checkerboard of 0 and 500 mm over Washington and Oregon, displacements from one disk per cell (PREM),
noise 1 mm vertical and 0.33 mm horizontal (seed 7). Cells are regularised by curvature, Slepian coefficients by
damping (option: the cells' curvature penalty, S^T R S); the regularisation parameter by GCV.

Cases: D-LGF 0.25 deg, U and U+N+E; Slepian L = 240 (below 180/s = 271 for the whole network), U and U+N+E; Slepian
L = 480 (above the limits), U; cluster disks (CD-LGF, 0.125-deg sub-disks) and point masses with Love numbers to the Nyquist
degree of the cells (720) and to degree 13 000 (aliased), U and U+N+E. Scores over Washington and Oregon, west and east of 121 W.

The configuration checks are reported too: station spacing s, the degree limit 180/s, and the share of the network
area farther than one cell from any station.

Run from any folder:  python studies/Fu2015_PNW/checkerboard.py [curvature]   (about 12 min, mostly the point masses to degree 13 000; the L = 480 case needs about 4 GB)
                      python studies/Fu2015_PNW/checkerboard.py example       (the monthly example's configuration; needs
                                                                               the dataset of studies/GNSS_GRACE, region PNW)
Results: <data root>/output/inversion_PNW_Fu2015/checkerboard.npz and checkerboard.csv
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root, so that `src` is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import FileTool
from src.utils.enums import Displacement
from src.basis.green.gf_basis import GreenFunctionBasis
from src.basis.slepian import SlepianBasis
from src.inversion.solver import RegularizedLeastSquares
from src.inversion.regularization import curvature
from src.observations.synthetic import add_noise
from synthetic import setup, checker, RES, WA_OR, H_RATIO

BLOCK = 1.5
SIGMA = 1e-3
SEED = 7
REG = 'damping'         # Slepian regulariser: 'damping' (identity on the coefficients, the usual choice: the band limit
                        # does most of the work) or 'curvature' (the cells' roughness penalty on the EWH, S^T R S)
UNE = (Displacement.Vertical, Displacement.North, Displacement.East)
CASES = [('D-LGF 0.25', None, 'U'), ('D-LGF 0.25', None, 'UNE'), ('Slepian L=240', 240, 'U'),
         ('Slepian L=240', 240, 'UNE'), ('Slepian L=480', 480, 'U'),
         ('CD-LGF 0.125', None, 'U'), ('CD-LGF 0.125', None, 'UNE'),
         ('Point masses N=720', None, 'U'), ('Point masses N=720', None, 'UNE'),
         ('Point masses N=13000', None, 'U'), ('Point masses N=13000', None, 'UNE')]
# other cell bases: kernel, options, degree of the Love numbers (point masses: 180/0.25 = 720 is correct, 13 000 is aliased)
CELLS = {'CD-LGF 0.125': ('cluster_disk', dict(subgrid=0.125), 13000), 'Point masses N=720': ('point_mass', {}, 720),
         'Point masses N=13000': ('point_mass', {}, 13000)}


def coverage(slat, slon, cell):
    """station spacing s = 2.5 x median distance of a 0.1-deg grid over the bounding box to the nearest station,
    and the share of that area farther than one cell from any station (as MonthlyInversion._check_resolution)"""
    g1 = np.arange(slat.min(), slat.max() + 1e-9, 0.1)
    g2 = np.arange(slon.min(), slon.max() + 1e-9, 0.1)
    G2, G1 = np.meshgrid(g2, g1)
    p, q, x, y = np.radians(G1.ravel()), np.radians(G2.ravel()), np.radians(slat), np.radians(slon)
    c = np.sin(p)[:, None] * np.sin(x)[None] + np.cos(p)[:, None] * np.cos(x)[None] * np.cos(y[None] - q[:, None])
    d = np.degrees(np.arccos(np.clip(c.max(axis=1), -1, 1)))
    return 2.5 * float(np.median(d)), float(np.mean(d > cell))


def run(lmax_list=(240, 480)):
    warnings.simplefilter('ignore', UserWarning)
    out_dir = FileTool.get_output_dir('inversion_PNW_Fu2015')
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lat1, lon1, land, clat, clon, slat, slon, lln = setup()
    ns = slat.size
    s, frac = coverage(slat, slon, RES)
    east = slon > -121.0
    s_e, _ = coverage(slat[east], slon[east], RES)
    print('%d stations, %d cells: s = %.2f deg (east of 121 W: %.2f deg), 180/s = %d (east %d); %.0f%% of the area '
          'farther than one %.2f-deg cell' % (ns, clat.size, s, s_e, int(180 / s), int(180 / s_e), 100 * frac, RES))
    dlgf = GreenFunctionBasis.from_grid(lat1, lon1, RES, mask=land, kernel='disk')
    G = {c: dlgf.design_matrix(slat, slon, lln[13000], c) for c in UNE}
    x_true = checker(clat, clon, BLOCK)
    sig = {c: SIGMA * (1 if c == Displacement.Vertical else H_RATIO) for c in UNE}
    data = {c: add_noise(G[c] @ x_true, sig[c], seed=SEED + k) for k, c in enumerate(UNE)}
    R = curvature(clat, clon, RES)
    west = clon < -121.0
    waor = (clat >= WA_OR[0]) & (clat < WA_OR[1]) & (clon < WA_OR[3])
    alphas = np.logspace(-8, 5, 40)
    lo2, la2 = np.meshgrid(lon1, lat1)
    rows, est = [], {}
    for name, L, comps in CASES:
        if L is not None and L not in lmax_list:
            continue
        t = time.time()
        cs = (Displacement.Vertical,) if comps == 'U' else UNE
        if L is None:
            if name in CELLS:
                kernel, opts, n = CELLS[name]
                other = GreenFunctionBasis.from_grid(lat1, lon1, RES, mask=land, kernel=kernel, **opts)
                A = {c: other.design_matrix(slat, slon, lln[n], c) for c in cs}
            else:
                A = {c: G[c] for c in cs}
            S, Rx = None, R
        else:
            sb = SlepianBasis(L).configure(land.astype(float), la2, lo2, RES, method='svd').truncate(shannon=True)
            sb.G = np.ascontiguousarray(sb.G[:, :sb.Lc])
            S = np.vstack([sb.Ymatrix(clat[b], clon[b]) @ sb.G for b in sb._blocks(clat.size)])
            A = {c: sb.design_matrix(slat, slon, lln[720], c) for c in cs}
            Rx = np.eye(S.shape[1]) if REG == 'damping' else S.T @ R @ S
            print('Slepian L=%d: Shannon %.1f -> %d functions' % (L, sb.shannon, sb.Lc))
            del sb
        Am = np.vstack([A[c] for c in cs])
        w = np.concatenate([np.full(ns, sig[c]) for c in cs])
        d = np.concatenate([data[c] for c in cs])
        solver = RegularizedLeastSquares(Am, w, Rx)
        alpha = solver.choose_alpha(d, alphas=alphas, method='gcv')[0]
        sol = solver.solve(d, alpha)
        rec = sol.x if S is None else S @ sol.x
        e = rec - x_true
        fit = 1e3 * np.sqrt(np.mean(((Am @ sol.x - d) / w * SIGMA) ** 2))
        row = dict(case=name, comps=comps, alpha=alpha, fit_rms_mm=fit)
        for k, m in {'all': waor, 'W': waor & west, 'E': waor & ~west}.items():
            row['r_' + k] = float(np.corrcoef(rec[m], x_true[m])[0, 1])
            row['rms_' + k + '_mm'] = 1e3 * float(np.sqrt(np.mean(e[m] ** 2)))
        rows.append(row)
        est['%s|%s' % (name, comps)] = rec
        print('%-14s %-3s alpha %.2g | r west %.2f east %.2f | RMS error east %.0f mm | data misfit %.2f mm (%.0f s)'
              % (name, comps, alpha, row['r_W'], row['r_E'], row['rms_E_mm'], fit, time.time() - t), flush=True)
    tag = ('' if tuple(lmax_list) == (240, 480) else '_L' + '_'.join(map(str, lmax_list))) + ('' if REG == 'damping' else '_' + REG)
    np.savez(out_dir / ('checkerboard%s.npz' % tag), cell_lat=clat, cell_lon=clon, station_lat=slat, station_lon=slon,
             truth=x_true, keys=np.array(list(est)), est=np.array([est[k] for k in est]), spacing=s, spacing_east=s_e,
             uncovered=frac)
    cols = list(rows[0])
    (out_dir / ('checkerboard%s.csv' % tag)).write_text(','.join(cols) + '\n' + '\n'.join(
        ','.join(('%.4g' % r[c]) if isinstance(r[c], float) else str(r[c]) for c in cols) for r in rows) + '\n')
    print('total %.0f s' % (time.time() - t0))
    return rows


def example_configuration(dataset=None):
    """the same 1.5-deg checkerboard on the configuration of the monthly example (GNSS_GRACE, Pacific Northwest):
    its stations, one disk per 0.5-deg land cell extending 2 deg beyond the network, curvature, GCV"""
    from src.earth.love_numbers import LoveNumber
    from src.utils.enums import LLN_Data
    from src.mesh.land import land_fraction
    warnings.simplefilter('ignore', UserWarning)
    ds = np.load(dataset or FileTool.get_output_dir('GNSS_GRACE/PNW') / 'dataset.npz')
    slat, slon = np.asarray(ds['lat'], float), np.asarray(ds['lon'], float)
    box, r, b = (41.0, 50.0, -125.0, -116.0), 0.5, 2.0
    lat1 = np.arange(box[0] - b + r / 2, box[1] + b, r)
    lon1 = np.arange(box[2] - b + r / 2, box[3] + b, r)
    cells = GreenFunctionBasis.from_grid(lat1, lon1, r, mask=land_fraction(lat1, lon1, r) >= 0.3, kernel='disk')
    lln = LoveNumber().config(lmax=13000, method=LLN_Data.Wang).get_Love_number()
    G = {c: cells.design_matrix(slat, slon, lln, c) for c in UNE}
    x_true = checker(cells.lat, cells.lon, BLOCK)
    sig = {c: SIGMA * (1 if c == Displacement.Vertical else H_RATIO) for c in UNE}
    data = {c: add_noise(G[c] @ x_true, sig[c], seed=SEED + k) for k, c in enumerate(UNE)}
    R = curvature(cells.lat, cells.lon, r)
    waor = (cells.lat >= WA_OR[0]) & (cells.lat < WA_OR[1]) & (cells.lon < WA_OR[3])
    s, frac = coverage(slat, slon, r)
    out = {}
    for comps in ('U', 'UNE'):
        cs = (Displacement.Vertical,) if comps == 'U' else UNE
        solver = RegularizedLeastSquares(np.vstack([G[c] for c in cs]),
                                         np.concatenate([np.full(slat.size, sig[c]) for c in cs]), R)
        d = np.concatenate([data[c] for c in cs])
        alpha = solver.choose_alpha(d, alphas=np.logspace(-8, 5, 40), method='gcv')[0]
        rec = solver.solve(d, alpha).x
        out[comps] = float(np.corrcoef(rec[waor], x_true[waor])[0, 1])
    print('example configuration: %d stations, %d cells of %.1f deg, s = %.2f deg, %.0f%% of the area farther than one '
          'cell; checkerboard r = %.2f (U), %.2f (U+N+E)' % (slat.size, cells.n_param, r, s, 100 * frac, out['U'],
                                                             out['UNE']))
    return out


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a.isdigit()]
    if 'curvature' in sys.argv[1:]:
        REG = 'curvature'
    if 'example' in sys.argv[1:]:
        example_configuration()
    else:
        run(tuple(int(a) for a in args) or (240, 480))
