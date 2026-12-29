# PyGLoad — user guide

> **PyGLoad**: a multi-basis toolbox for modelling the elastic response of the Earth to surface loading
> (displacement, geoid, gravity, InSAR line of sight) and for estimating terrestrial water storage from geodetic
> deformation.
> Version 1.0.0.
> References: Yang, F., Shen, Y., Zhang, W., & Forootan, E. (2025). On the choice of basis functions for modeling
> Earth's elastic deformation due to surface loading. *Journal of Geophysical Research: Solid Earth*, 130,
> e2025JB031662. https://doi.org/10.1029/2025JB031662 — and the PyGLoad paper in *GPS Solutions* (submitted).
> In this guide, "the paper" and equation or section numbers refer to Yang et al. (2025) unless stated otherwise.

---

## Table of Contents

1. [Concept](#1-concept)
2. [Installation and data](#2-installation-and-data)
3. [Conventions](#3-conventions)
4. [Load Love numbers](#4-load-love-numbers)
5. [Observables](#5-observables)
6. [Basis functions](#6-basis-functions)
   - 6.1 [Spherical harmonics](#61-spherical-harmonics)
   - 6.2 [Finite point-mass Green's function (finite LGF)](#62-finite-point-mass-greens-function-finite-lgf)
   - 6.3 [Point-load kernels with Kummer's transformation](#63-point-load-kernels-with-kummers-transformation)
   - 6.4 [Disk-load Green's function (D-LGF)](#64-disk-load-greens-function-d-lgf)
   - 6.5 [Clustered disk-load Green's function (CD-LGF)](#65-clustered-disk-load-greens-function-cd-lgf)
   - 6.6 [Slepian functions](#66-slepian-functions)
   - 6.7 [Common interface and ForwardModel](#67-common-interface-and-forwardmodel)
7. [Choosing a basis function](#7-choosing-a-basis-function)
8. [InSAR line of sight](#8-insar-line-of-sight)
9. [Inversion](#9-inversion)
   - 9.1 [GNSS preprocessing](#91-gnss-preprocessing-srcpreprocessing)
   - 9.2 [Monthly inversion and comparison with GRACE](#92-monthly-inversion-and-comparison-with-grace)
   - 9.3 [Load outside the inverted region (far field)](#93-load-outside-the-inverted-region-far-field)
   - 9.4 [Daily inversions and the common mode](#94-daily-inversions-and-the-common-mode)
   - 9.5 [Degree 1: reference frames and geocentre motion](#95-degree-1-reference-frames-and-geocentre-motion)
10. [Regional masks](#10-regional-masks)
11. [Physical constants](#11-physical-constants)
12. [Tests and demos](#12-tests-and-demos)
13. [Known limitations](#13-known-limitations)
14. [References](#14-references)

---

## 1. Concept

Every quantity in PyGLoad is a linear response of a spherically symmetric, non-rotating, elastic, isotropic
(SNREI) Earth to a thin surface load, described by the load Love numbers h_n, l_n, k_n. With the load given as
equivalent water height (EWH) E and F_n = 3 rho_w / (rho_e (2n+1)), the response is, degree by degree,

| Observable | Factor per degree | Evaluated with |
|---|---|---|
| Vertical displacement | F_n h_n | Y_nm |
| Horizontal displacement (north, east) | F_n l_n | surface gradient of Y_nm |
| Geoid height | F_n (1 + k_n) | Y_nm |
| Surface gravity (gravimeter) | (g/a) F_n [N_n + (n+1) k_n - 2 h_n] | Y_nm |
| Gravity disturbance at height H | (g/a) F_n (n+1)(1 + k_n)(a/(a+H))^(n+2) | Y_nm |

(N_n is the Newtonian term, see [Section 5](#5-observables).)

The same physics can be represented with different **basis functions**: spherical harmonics, Green's functions
(point mass, disk, clustered disks) and Slepian functions. Yang et al. (2025) show that the choice and configuration
of the basis can cause errors as large as those from the assumed Earth structure. PyGLoad implements these bases
with **identical constants and Love numbers**, so they can be compared and swapped.

```
          src.earth: Love numbers (love_numbers.py) + observable table (observables.py)
                                      |
   src.basis: one interface (base.Basis: design_matrix, predict, load_synthesis, load_parameters)
     +--------------------------------+-------------------------------+
     |                                |                               |
 SphericalHarmonic                GreenFunction                     Slepian
 (SaGEA-style analysis/synthesis, (point-load and disk-load        (regional, truncated;
  SphericalHarmonicBasis)          kernels, GreenFunctionBasis)     SlepianBasis)
     |                                |                               |
     +--------------------------------+-------------------------------+
                                      |
   src.forward: ForwardModel (any basis -> any observable at any point; stacked operators for inversion)
                + grid convolutions (point mass, disk, clustered disk) for large global grids
```

---

## 2. Installation and data

See [installation.md](installation.md) for the environment, the external data (Love numbers in `<data root>/input/LLN/`,
data root set in `installation/pygload_paths.cfg` or by `PYGLOAD_DATA`) and how to run the code.

As in PyGLDA v2, the library (folder `src/`) is imported from the repository folder: scripts put that folder on the
path (`sys.path.insert(0, <repository>)`, see `examples/`), then import `src`. The main classes are available at
the top level (`import src as pgl`: `pgl.LoveNumber`, `pgl.GreenFunctionBasis`, `pgl.SlepianBasis`,
`pgl.ForwardModel`, `pgl.RegularizedLeastSquares`, `pgl.Displacement`, `pgl.MonthlyInversion`, ...); the subpackages are:

| Package (folder) | Content |
|---|---|
| `src.config` (`src/config.py`) | data root: `FileTool.get_input_dir()`, `get_cache_dir()`, `get_output_dir()`, ... |
| `src.earth` | load Love numbers (`love_numbers.py`) and observable definitions (`observables.py`) |
| `src.basis` | common interface `base.py` (class `Basis`); `slepian.py` (class `SlepianBasis`) |
| `src.basis.spherical_harmonic` | `data_class.py` (SHC, GRID), `harmonic.py`, `convert_shc.py`, `sh_basis.py` |
| `src.basis.green` | Legendre polynomials, point-load (`kernel_point.py`) and disk-load (`kernel_disk.py`) kernels, `gf_basis.py` |
| `src.forward` | `model.py` (`ForwardModel`, any basis) and grid convolutions `conv_point_mass.py`, `conv_disk.py`, `conv_cluster_disk.py` |
| `src.preprocessing` | `ngl.py` (NGL catalogue, download, load predictions), `series.py` (tenv3 and steps readers), `trajectory.py`, `network.py` (`GNSSNetwork`, `GNSSDataset`) |
| `src.inversion` | `solver.py` (`RegularizedLeastSquares`), `regularization.py`, `workflow.py` (`MonthlyInversion`, `InversionResult`) |
| `src.observations` | `grace.py` (`Mascon`, far field, geocentre motion, CM to CF, `compare`), `synthetic.py` (networks, noise, checkerboards) |
| `src.mesh` | `regular_grid.py`, `shape_mask.py`, `land.py` (land fraction from the W3RA land mask) |
| `src.utils` | `constants.py`, `enums.py`, `geomath.py`, `mathtool.py`, `h5_structure.py` |

Scripts outside the library: `examples/` (one feature each) and `studies/` (reproducible studies, e.g.
`studies/GNSS_GRACE/` for GNSS-derived water storage compared with GRACE).

---

## 3. Conventions

- **Grids.** Global regular grids are cell-centred: latitudes `-90 + res/2 ... 90 - res/2` (south to north),
  longitudes `-180 + res/2 ... 180 - res/2`, as returned by `GeoMathKit.global_equal_distance_grid(res)`.
  Spherical-harmonic analysis expects this layout. Masks written by `src.mesh` run north to south; the Slepian
  module accepts any ordering.
- **Units.** SI throughout: displacement and geoid in metres, gravity in m/s^2 (1 microGal = 1e-8 m/s^2), angles in
  degrees, areas in m^2, loads in metres of EWH unless a function says otherwise.
- **Time series.** Loads may carry a time dimension: `(ntime, nlat, nlon)` grids, `(ntime, L+1, L+1)`
  coefficients, `(Ncell, Ntime)` in the Green's-function forward models.
- **Signs.** Up, north and east are positive. Horizontal kernels (`getHorizental`) are positive *away* from the load
  (Farrell, 1972); geographic components are obtained with `Displacement.North` / `Displacement.East`. Gravity is
  positive for an increase of gravity. Line of sight is positive towards the satellite.
- **Reference frame.** The Love-number files are in the CE frame; use `LoveNumber.convert()` for CM or CF
  ([Section 4](#4-load-love-numbers)). Degree 1 matters for geocentre-sensitive comparisons such as GNSS.

---

## 4. Load Love numbers

```python
from src.earth.love_numbers import LoveNumber
from src.utils.enums import LLN_Data, LLN_variable, Frame

lln = LoveNumber().config(lmax=1000, method=LLN_Data.PREM).get_Love_number()
h = lln.LLN[LLN_variable.h]          # h_0 ... h_1000 (numpy array)
lln.convert(target=Frame.CF)         # degree-1 numbers in the CF frame (also CE, CM)
```

| Option | Values | Notes |
|---|---|---|
| `config(lmax=...)` | int | Wang: <= 13 000; complete files: <= 46 000; REF: <= 40 000 |
| `config(method=...)` | `LLN_Data.Wang` (default), `PREM`, `iasp91`, `ak135`, `PREMhard`, `PREMsoft`, `iasp91hard`, `ak135hard`, `REF` | Earth model |
| `convert(target=...)` | `Frame.CE`, `Frame.CM`, `Frame.CF` | Blewitt (2003): CM: x_1 - 1; CF: x_1 - (h_1 + 2 l_1)/3, using the degree-1 numbers of the loaded model |

Data are read on `get_Love_number()` or on first access to `.LLN`. Degree 0: h_0 = -0.13205 (PREM), l_0 = k_0 = 0.

---

## 5. Observables

Observables are members of `src.utils.enums.Displacement` (alias `Observables.Observable`). Their
definitions live in **one** table, `src/earth/observables.py`, which spherical harmonics and Slepian functions
read. Green's-function kernels implement each observable individually.

| `variable` | Quantity | Unit | Extra options | SH | Slepian | Point LGF | D-LGF / CD-LGF |
|---|---|---|---|---|---|---|---|
| `Vertical` | vertical displacement | m | | yes | yes | yes | yes |
| `North`, `East` | horizontal displacement | m | | yes | yes | yes | yes |
| `Horizontal` | horizontal displacement along the great circle, positive away from the load (kernel level) | m | | | | yes | yes |
| `Geoheight` | geoid height | m | | yes | yes | yes | yes |
| `Gravity` | surface gravity change at the deforming surface | m/s^2 | `newtonian` | yes | yes | yes | not implemented |
| `GravityDisturbance` | gravity disturbance at height H above the sphere (satellite, airborne) | m/s^2 | `height` (m) | yes | yes | | |

**Surface gravity** (Farrell, 1972) = Newtonian attraction of the load + attraction of the deformed Earth
((n+1) k_n) + free-air effect of the vertical displacement (-2 h_n):

| `newtonian=` | Newtonian term N_n | Use |
|---|---|---|
| `'below'` (default) | -n | sensor beneath the load (e.g. atmosphere); Farrell's and Wang et al.'s convention |
| `'above'` | n + 1 | sensor on top of the load (e.g. groundwater, soil moisture underneath) |
| `'none'` | 0 | elastic/deformation part only |

`'below'` and `'above'` differ only at the sensor, by 4 pi G rho_w E (about 83.9 microGal per metre of water).
Away from the load, Green's functions are identical for both. The factor g/a is evaluated with g = GM/a^2 of the
model Earth, so that (g/a) F_n = 4 pi G rho_w/(2n+1) exactly.

Low-level access:

```python
from src.earth import observables as Observables
Observables.love_factor(variable, lln, n, newtonian='below', height=0.0)   # per-degree factor X_n
Observables.kind(variable)                                                  # 'value' | 'north' | 'east'
Observables.sh_synthesis(load_cqlm, load_sqlm, lln, variable, lat, lon, **kwargs)
```

---

## 6. Basis functions

### 6.1 Spherical harmonics

Analysis of the **load** grid, then synthesis of any observable (synthesis only; observables are never analysed):

```python
import numpy as np
from src.basis.spherical_harmonic.data_class import GRID
from src.utils.enums import PhysicalDimensions, Displacement
from src.utils.geomath import GeoMathKit

res = 2.0
lat, lon = GeoMathKit.global_equal_distance_grid(res)      # cell centres, south->north, -180->180
ewh = np.zeros((len(lat), len(lon)))                       # load in metres of equivalent water height
ewh[np.ix_((lat > 40) & (lat < 50), (lon > 0) & (lon < 10))] = 0.1   # a 10 cm water load in Europe

lln = LoveNumber().config(lmax=90, method=LLN_Data.PREM).get_Love_number()
shc = GRID(grid=ewh, lat=lat, lon=lon).analysis(lmax=90, from_type=PhysicalDimensions.EWH,
                                                to_type=PhysicalDimensions.EWH, LLN=lln)   # method='auto'

up = shc.synthesis_observable(res, Displacement.Vertical).value          # metre
north = shc.synthesis_observable(res, Displacement.North).value
geoid = shc.synthesis_observable(res, Displacement.Geoheight).value
grav = shc.synthesis_observable(res, Displacement.Gravity, newtonian='above').value       # m/s^2
grav_sat = shc.synthesis_observable(res, Displacement.GravityDisturbance, height=450e3).value
```

`synthesis_observable(grid_space, variable, lln=None, **kwargs)` uses the Love numbers attached at analysis time
(`LLN=` argument) unless `lln` is given; `.value` has shape `(ntime, nlat, nlon)`.

**Analysis methods** (`GRID.analysis(..., method=)`, `GRID.to_SHC(..., method=)`, `Harmonic.analysis(grid, method=)`):

| `method` | Scheme | Exact for band-limited fields when | Use |
|---|---|---|---|
| `'auto'` (default) | `'dh'` if lmax <= nlat/2 - 1, otherwise `'midpoint'` | as the chosen scheme | general use |
| `'dh'` | SaGEA scheme: longitude sums / nlon, Driscoll-Healy latitude weights | lmax <= nlat/2 - 1 (44 on 2 deg, 89 on 1 deg); warns beyond | accurate analysis within the sampling limit |
| `'midpoint'` (alias `'quadrature'`) | two-step quadrature of Sneeuw (1994), Eqs. 3-5 of Yang et al. (2025) | never exactly (zonal terms biased) | block-mean grids analysed up to Nmax = pi/dlambda; equivalent to the finite LGF (Sect. 4.2 of the paper) |
| `'least_squares'` | longitude sums, per-order least squares in latitude | lmax < nlat | point-type grid values that must be reproduced exactly |

The term of the Nyquist order (delta_{m,Nmax} in Eq. 5) is applied in all schemes. Truncation: on a grid of spacing
dlambda, choose `lmax = 180/dlambda` (Eq. 6 of the paper); higher values alias, lower values over-smooth.

The original unit-conversion route is still available: `shc.synthesis(grid_space, from_type=PhysicalDimensions.EWH,
to_type=PhysicalDimensions.VerticalDisplacement | Geoid | HorizontalDisplacementNorth | HorizontalDisplacementEast)`.

### 6.2 Finite point-mass Green's function (finite LGF)

Truncated series G(alpha) = a/M sum_{n<=N} h_n P_n(cos alpha) (Eq. 7). Equivalent to spherical harmonics if N
matches the load resolution (N = 180/res); larger N aliases (Sect. 4 of the paper).

```python
from src.forward.conv_point_mass import GFA_displacement, Grids_generation
from src.utils.constants import EarthConstant

grids = Grids_generation.Equal_angular_distance(resolution=res)       # 'lat', 'lon', 'area' (m^2), flattened
grids['EWH'] = ewh.reshape(-1, 1) * EarthConstant.rhow                # kg/m^2 !  shape (Ncell, Ntime)
lln90 = LoveNumber().config(lmax=90, method=LLN_Data.PREM).get_Love_number()   # lmax = 180/res (Eq. 6)
fm = GFA_displacement(lln90)
fm.configure(grids=grids)
stations = {'lat': np.array([45.0, 52.0]), 'lon': np.array([5.0, 10.0])}
u = fm.evaluation(points=stations, variable=Displacement.Vertical)      # (Nstation, Ntime), metre
g = fm.evaluation(points=stations, variable=Displacement.Gravity)       # m/s^2
```

> **Note.** In the point-mass forward models `grids['EWH']` is a surface **mass density** (kg/m^2), i.e. EWH times
> `EarthConstant.rhow`.

| Class / method | Options |
|---|---|
| `GFA_displacement(lln, verbose=False)` | general: any sources, any evaluation points |
| `.configure(grids)` | `grids = {'lat', 'lon', 'area', 'EWH'}` |
| `.evaluation(points, variable)` | `points = {'lat', 'lon'}`; `variable`: `Vertical`, `North`, `East`, `Horizontal`, `Geoheight`, `Gravity` |
| `GFA_regular_grid(lln, verbose=False)` | fast version: one kernel per latitude row, shifted in longitude; sources **and** points must be the same global grid |
| `.evaluation(points, variable, resolution=2)` | `resolution` = grid spacing in degrees |

```python
from src.forward.conv_point_mass import GFA_regular_grid
lo2, la2 = np.meshgrid(lon, lat)
fm = GFA_regular_grid(lln90)
fm.configure(grids=grids)
u_grid = fm.evaluation(points={'lat': la2.ravel(), 'lon': lo2.ravel()},
                       variable=Displacement.Vertical, resolution=res)   # points must be the same global grid
```

### 6.3 Point-load kernels with Kummer's transformation

Kernels per kg of load as a function of angular distance (degrees). `LGF_truncation` is the plain truncated series;
`LGF_Kummer` adds the closed-form asymptotic part (Eq. 14), which converges for any N (Fig. 3 of the paper).

```python
from src.basis.green.kernel_point import LGF_Kummer, LGF_truncation
lln10k = LoveNumber().config(lmax=10000, method=LLN_Data.PREM).get_Love_number()
k = LGF_Kummer(lln10k).configure(residence=np.array([0.1, 1.0, 10.0]))   # angular distance, degree
print(k.getVertical(), k.getHorizental(), k.getGeoidheight(), k.getGravity())  # per kg of load
```

| Method | Returns (per kg) | Options |
|---|---|---|
| `getVertical()` | vertical displacement, degree 0 included | `LGF_Kummer.getVertical_exclude_d0()` |
| `getHorizental()` | horizontal displacement, positive away from the load | |
| `getGeoidheight()` | geoid height (`LGF_Kummer`: degree 0 excluded) | |
| `getGravity(newtonian='below', include_degree0=True)` | surface gravity | with `include_degree0=False`, `LGF_Kummer` reproduces the gravity Green's function of Wang et al. (2012) to 0.1 % |

Distances below 1e-5 deg and above 180 - 1e-5 deg are clipped to avoid singularities. `GeoMathKit.kernel_at_points(obj,
load_lat, load_lon, points_lat, points_lon, variable)` evaluates any kernel for a load at a position, including the
north/east projection u_N = -v cos(az), u_E = -v sin(az) (az = azimuth from the point to the load).

### 6.4 Disk-load Green's function (D-LGF)

A uniform disk of thickness 1 m EWH (Eqs. 16-21). The expansion must satisfy Eq. 24:
N >= max(2 x 360/radius, 10 000) (`DiskLoad.required_lmax(radius)`); a `UserWarning` is issued otherwise.

```python
from src.basis.green.kernel_disk import DiskLoad
from src.forward.conv_disk import GFA_displacement as DiskForward, grid2radius
print(DiskLoad.required_lmax(0.5))
radius = grid2radius(lat_center=grids['lat'], grid_size=res)[0]           # equal-area disk radius, degree
dgrid = {'lat': grids['lat'], 'lon': grids['lon'], 'radius': radius, 'EWH': ewh.reshape(-1, 1)}  # EWH in metre
lln2k = LoveNumber().config(lmax=2000, method=LLN_Data.PREM).get_Love_number()   # (Eq. 24 wants 10 000)
dfm = DiskForward(lln2k)
dfm.configure(grids=dgrid)                                              # cf=None: no far-field truncation
u_north = dfm.evaluation(points=stations, variable=Displacement.North)
```

| Class / method | Options |
|---|---|
| `DiskLoad(lln, radius, thickness=1, check_lmax=True)` | `.configure(residence)`, `.getVertical()`, `.getHorizental()`, `.getGeoidheight()`, `.release()` |
| `DiskLoad_constrain(lln, radius, thickness=1, constrain_factor=10)` | sets the response beyond `constrain_factor x radius` to **zero** (approximation) |
| `conv_disk.GFA_displacement(lln, verbose=False)` | `.configure(grids={'lat','lon','radius','EWH'}, cf=None)` (`EWH` in metres); `cf=K` uses `DiskLoad_constrain`. `.evaluation(points, variable)` |
| `conv_disk.GFA_regular_grid(lln)` | as 6.2, `.evaluation(points, variable, resolution=2)` |
| `grid2radius(lat_center, grid_size)` | equal-area disk radius of a cell (degree, metre) |

### 6.5 Clustered disk-load Green's function (CD-LGF)

Each cell is split into sub-cells, each represented by a small disk (Sect. 7 of the paper). Two routes:

**At any points (recommended):** `GreenFunctionBasis` with `kernel='cluster_disk'` (see 6.7). The D-LGF of every
distinct sub-disk radius is computed once on a dense grid of distances (`DiskLoadTable` in `kernel_disk.py`: one Legendre
series per radius, step radius/200 across the disk and its edge) and interpolated; the interpolation error is about
1e-5 of the kernel peak (vertical, geoid) and 3e-5 (horizontal), and no far-field truncation is applied. A regional
2-deg mascon grid of 25 cells with 0.1-deg sub-cells (N = 13 000) takes about 4 s for 200 stations.

```python
from src.basis.green.gf_basis import GreenFunctionBasis
lln13k = LoveNumber().config(lmax=13000, method=LLN_Data.PREM).get_Love_number()      # Eq. 24 for 0.1-deg sub-cells
lat, lon = GeoMathKit.global_equal_distance_grid(2.0)
lo2, la2 = np.meshgrid(lon, lat)
cells = (la2 > 40) & (la2 < 50) & (lo2 > 0) & (lo2 < 10)                                # 25 mascons of 2 deg
cd = GreenFunctionBasis.from_grid(lat, lon, 2.0, mask=cells, kernel='cluster_disk', subgrid=0.1)
sta_lat, sta_lon = np.array([44.0, 47.5, 52.0]), np.array([3.0, 6.5, 12.0])
A = cd.design_matrix(sta_lat, sta_lon, lln13k, Displacement.Vertical)                  # (N_sta, N_cell)
u = A @ cd.load_parameters(np.where(cells, 0.1, 0.0), lat, lon)                       # 10 cm load -> m
```

Supported observables: Vertical, North, East, Geoheight (no surface gravity, as for the D-LGF). `cd.sub_cells(j)`
returns the sub-disk centres and radii of cell j.

**Templates on a fixed set of points** (as used for the figures of the paper): response templates are computed once
per latitude row, saved, and reused by rolling along longitude on a regular grid.

```python
from src.forward.conv_cluster_disk import cluster_disk, GFA_displacement_from_template
cd = cluster_disk(lln2k)
cd.configure(grid={'lat': 45.0, 'lon': 5.0, 'delta_lat': 2.0, 'delta_lon': 2.0}, small_disk=0.5)
tpl = cd.template(points=stations, variable=Displacement.Vertical, postfix='demo')   # -> <data root>/cache/LGD_template
```

| Class / method | Options |
|---|---|
| `cluster_disk(lln, verbose=False)` | `.configure(grid={'lat','lon','delta_lat','delta_lon'}, small_disk=0.1)`; `small_disk` is the **sub-grid size** in degrees (radius ~ small_disk/sqrt(pi) at the equator). The paper recommends 0.1 (<= 0.2). |
| `.template(points, variable, postfix, out_dir=None)` | response to 1 m EWH over the cell; saved as `LGD_<postfix>.npy` (Vertical) or `LGD_<Variable>_<postfix>.npy` |
| `cluster_disk_fast` | approximates the far field (> 8 deg) by the response of ONE sub-disk (index 100, so the cell needs > 100 sub-cells) for every sub-disk; prefer `cluster_disk` or the basis above |
| `GFA_displacement_from_template(template_dir)` | `.evaluation_general(grids={'EWH','Template'}, variable)`; `.evaluation_regular_grid(grids, dim=nlat, variable)`; `EWH` in metres |

Templates for the 0.1 deg sub-grid need lmax >= ~12 800 at the equator (Eq. 24), more poleward.

### 6.6 Slepian functions

Band-limited functions concentrated in a region (Sect. 8 of the paper). Built from any 0/1 (or fractional) mask on a
regular grid of at most 90/L degrees (the construction integrates products of two harmonics, which reach degree 2L;
`configure` warns otherwise).

```python
from src.basis.slepian import SlepianBasis
L = 30
lo2, la2 = np.meshgrid(*GeoMathKit.global_equal_distance_grid(0.5)[::-1])
mask = (la2 > 35) & (la2 < 70) & (lo2 > -10) & (lo2 < 40)                 # any 0/1 (or fractional) mask
sb = SlepianBasis(L).configure(mask=mask, lat=la2, lon=lo2, resolution=0.5)
print(sb.shannon, (sb.beta > 0.1).sum())
sb.truncate(beta_min=0.1)                                                  # or Lc=..., or shannon=True
llnL = LoveNumber().config(lmax=L, method=LLN_Data.PREM).get_Love_number()
shcL = GRID(grid=ewh, lat=lat, lon=lon).analysis(lmax=L, from_type=PhysicalDimensions.EWH,
                                                 to_type=PhysicalDimensions.EWH, LLN=llnL)
c, s = shcL.get_cs2d()
u_sl = sb.forward(c, s, llnL, stations['lat'], stations['lon'], variable=Displacement.Vertical)   # (ntime, Nstation)
```

| Method | Purpose |
|---|---|
| `SlepianBasis(lmax)` | band limit L; coefficients ordered by degree, then cos m = 0..n, then sin m = 1..n |
| `.configure(mask, lat, lon, resolution=None)` | concentration matrix (Eq. 28) and eigen-decomposition; `.beta` (descending), `.G` |
| `SlepianBasis.from_mask_h5(lmax, h5file, dataset='basin')` | build from a `src.mesh` mask file |
| `.shannon` | Shannon number (L+1)^2 A/(4 pi) |
| `.truncate(Lc=None, beta_min=None, shannon=False)` | number of retained functions (exactly one option) |
| `.forward(load_c, load_s, lln, lat, lon, variable, **kw)` | any observable of Section 5 at points (Eqs. 29-31) |
| `.displacement_coefficients(...)`, `.synthesis(S, lat, lon, component)` | the two steps of `forward` |
| `.design_matrix(lat, lon, lln, variable, **kw)` | inversion operator A (Section 9) |
| `.design_matrix_los(lat, lon, lln, look)` | A for InSAR line of sight |
| `.cs2d_to_vec`, `.vec_to_cs2d`, `.Ymatrix(lat, lon, component)` | helpers |

With all (L+1)^2 functions retained, the Slepian solution equals the spherical-harmonic one exactly (Eq. 30).
The concentration matrix has (L+1)^4 entries: practical up to L ~ 80-100.

### 6.7 Common interface and ForwardModel

Every basis is a linear parameterisation of the load, EWH(Omega) = sum_j x_j phi_j(Omega), with the operator that maps
x to any observable at any point: d = A x. All bases derive from `src.basis.base.Basis`:

| Method | Returns |
|---|---|
| `n_param` | number of parameters |
| `design_matrix(lat, lon, lln, variable, **kw)` | A, shape (N, n_param), observable per metre EWH |
| `predict(x, lat, lon, lln, variable, **kw)` | A x, shape (N,) or (ntime, N) |
| `design_matrix_los(lat, lon, lln, look)` | A for InSAR line of sight |
| `load_synthesis(x, lat, lon)` | EWH [m] at points |
| `load_parameters(ewh, lat, lon)` | x of a gridded EWH load (nlat, nlon) or (ntime, nlat, nlon) |

| Basis | Parameters x | Constructor |
|---|---|---|
| `SphericalHarmonicBasis(lmax)` | SH coefficients of EWH, (L+1)^2 (ordering: degree, cosine m=0..n, sine m=1..n) | `src/basis/spherical_harmonic/sh_basis.py` |
| `SlepianBasis(lmax).configure(mask, lat, lon).truncate(...)` | Slepian coefficients of EWH, Lc | `src/basis/slepian.py` |
| `GreenFunctionBasis.from_grid(lat, lon, res, mask=None, kernel='point_mass' \| 'disk' \| 'cluster_disk', subgrid=0.1)` | EWH per cell | `src/basis/green/gf_basis.py` |

`load_parameters` performs SH analysis (`method='auto'`, see 6.1) for the SH basis, SH analysis followed by projection
onto the retained Slepian functions for the Slepian basis, and samples the grid at the cell centres for the
Green's-function basis. `GreenFunctionBasis.load_synthesis` is piecewise constant (value of the containing cell,
0 outside). The disk kernel is evaluated from a `DiskLoadTable` by default (`tabulate=True`, ~1e-5 of the peak;
`tabulate=False` sums the series directly). For the disk kernel the Love numbers must satisfy Eq. 24, and gravity is not available (6.4).

`src.forward.model` wraps any basis:

```python
from src.basis.spherical_harmonic.sh_basis import SphericalHarmonicBasis
from src.basis.green.gf_basis import GreenFunctionBasis
from src.forward.model import ForwardModel

basis = GreenFunctionBasis.from_grid(lat, lon, res, mask=ewh > 0, kernel='point_mass')   # or SphericalHarmonicBasis(90)
fm = ForwardModel(basis, lln)
x = fm.parameterize(ewh, lat, lon)
d = fm.run(x, sta_lat, sta_lon, observables=(Displacement.Vertical, Displacement.North, Displacement.East))
A = fm.design_matrix(sta_lat, sta_lon, observables=(Displacement.Vertical, 'LOS'), look=look)  # stacked rows
```

`run` returns a dict {observable: values}; `design_matrix` stacks the observables row-wise (observable by
observable). The grid convolutions in `src/forward/conv_point_mass.py`, `conv_disk.py` and `conv_cluster_disk.py` remain the faster
choice for global grids; `conv_cluster_disk.py` keeps the template route of the CD-LGF.

---

## 7. Choosing a basis function

Following Yang et al. (2025), first decide what a grid value represents:

| Grid value represents | Typical data | Recommended basis | Configuration |
|---|---|---|---|
| I. block mean | reanalysis, hydrological models | spherical harmonics (global); finite LGF (regional) | Nmax = 180/res |
| II. point value | in-situ gauges | infinite LGF (not implemented in PyGLoad) | |
| III. uniform value per cell (mascon) | GRACE mascons, constrained GNSS inversion | CD-LGF (sub-grid 0.1-0.2 deg); D-LGF only for cells <= ~0.1 deg | N >= max(720/radius, 10 000) |

Slepian functions are a regional alternative to spherical harmonics; their truncation (Lc) adds an approximation
error of several millimetres for vertical displacement (Sect. 8.3).

---

## 8. InSAR line of sight

```python
from src.earth import observables as Observables
look = Observables.look_vector(incidence=39.0, heading=-12.0)        # Sentinel-1 ascending, right-looking
east = shc.synthesis_observable(res, Displacement.East).value
los = Observables.line_of_sight(east, north, up, look)                # positive = towards the satellite
```

| Function | Options |
|---|---|
| `look_vector(incidence, heading, right_looking=True)` | degrees; returns the ground-to-satellite unit vector (E, N, U); arrays give (3, N) |
| `line_of_sight(east, north, up, look)` | projection of a displacement field |
| `<any basis>.design_matrix_los(lat, lon, lln, look)` | LOS design matrix |

---

## 9. Inversion

Forward models are linear, d = A x, and every basis provides A through the common interface (6.7).
`src.inversion` solves the regularised weighted least-squares problem

    min_x  || W (A x - d) ||^2 + alpha x^T R x ,     W = diag(1 / sigma)

```python
from src.basis.green.gf_basis import GreenFunctionBasis
from src.forward.model import ForwardModel
from src.inversion.solver import RegularizedLeastSquares
from src.inversion.regularization import smoothness

basis = GreenFunctionBasis.from_grid(lat, lon, 2.0, mask=domain, kernel='cluster_disk', subgrid=0.2)   # mascons
A = ForwardModel(basis, lln13k).design_matrix(sta_lat, sta_lon, observables=(Displacement.Vertical,
                                              Displacement.North, Displacement.East))                    # stacked U, N, E
sigma = np.concatenate([np.full(n_sta, 2e-3), np.full(2 * n_sta, 0.7e-3)])                              # [m]
solver = RegularizedLeastSquares(A, sigma, R=smoothness(basis.lat, basis.lon, 2.0))
alpha, curve = solver.choose_alpha(d, method='gcv')          # 'gcv' | 'wgcv' (omega=...) | 'lcurve' | 'discrepancy'
sol = solver.solve(d, alpha)                                 # d: (N_obs,) or (ntime, N_obs): many epochs at once
ewh = basis.load_synthesis(sol.x, grid_lat, grid_lon)        # EWH [m]
Rm, Cx = solver.resolution_matrix(alpha), solver.covariance(alpha)
```

| Item | Options |
|---|---|
| `RegularizedLeastSquares(A, sigma, R=None)` | `sigma` scalar or per observation; `R` default identity. `alpha` is relative: the matrix used is alpha * trace(N)/trace(R) * R |
| `.solve(d, alpha)` | returns `Solution(x, alpha, residual_norm, seminorm, dof, sigma0)` |
| `.choose_alpha(d, alphas=None, method='gcv', omega=1.0, plausible=None)` | GCV (Golub et al., 1979), weighted GCV (`'wgcv'`, Chung et al., 2008), L-curve corner (`'lcurve'`, Hansen, 1992), discrepancy principle (`'discrepancy'`); default grid 1e-6 ... 1e2 |
| `.resolution_matrix(alpha)`, `.covariance(alpha)` | (N + alpha R)^-1 N and the formal noise covariance |
| `regularization.identity(n)` | damping; Slepian / SH coefficients |
| `regularization.smoothness(lat, lon, res)` | first differences between neighbouring cells (gradient), mascon bases |
| `regularization.curvature(lat, lon, res)` | second differences between neighbouring cells, mascon bases; used by the example studies |
| `regularization.area_weighted_identity(lat)` | mean-square EWH over the cells |

`src/observations/synthetic.py` provides `synthetic_network` (Poisson-disk station positions inside a region), `add_noise`
and `checkerboard` for closed-loop tests; `studies/China/inversion.py` runs closed-loop and checkerboard
tests over China for CD-LGF, point-mass and Slepian bases.

GCV can under-regularise when the inversion basis does not match the data-generating physics (correlated modelling
error), e.g. point masses inverting uniform-mascon data with three components at very low noise. Pass a physical
plausibility test, which removes implausible candidates before the choice:

```python
plausible = lambda x: np.sqrt(np.mean(basis.load_synthesis(x, cell_lat, cell_lon) ** 2)) < 0.3   # EWH RMS < 30 cm
alpha, curve = solver.choose_alpha(d, method='gcv', plausible=plausible)
```

### 9.1 GNSS preprocessing (`src.preprocessing`)

From daily NGL series to a monthly data set, following the data selection of Schumacher et al. (2018):

```python
from src.preprocessing import GNSSNetwork, read_ngl_steps
net = GNSSNetwork.from_files(tenv3_files).select(box=(41, 50, -125, -116))
net.clean(steps=read_ngl_steps('steps.txt', as_events=True), min_years=4)   # offsets, trajectory, QC
net.monthly().spatial_filter(radius_km=500)                                # monthly means, neighbour test
ds = net.to_dataset(components=('U',), reference=('2006-01', '2015-12'))   # GNSSDataset
net.save_qc('qc.csv')                                                      # why each station was kept or rejected
```

| Step | What it does |
|---|---|
| `ngl.select_stations`, `ngl.download_series` | stations of a region and period from the NGL catalogue; download (needs internet) |
| `clean(...)` | known offsets (equipment, earthquakes; offsets < 14 days apart merged), detection of unreported offsets, trajectory model (bias, rate, offsets, optional seasonal and post-seismic terms), 5 x MAD outliers; stations rejected with < `min_years` x 365 daily solutions, low completeness or large residuals; segments shorter than 0.5 yr dropped; optional loading-model corrections (`corrections=`) |
| `monthly(sigma='rms')` | calendar-month means; sigma from the residual scatter (Khan et al., 2016) or the standard error (`'sem'`) |
| `spatial_filter(radius_km=500)` | rejects stations moving against their neighbours (e.g. poroelastic) or far from them |
| `to_dataset(components, reference)` | monthly anomalies over a common reference period (default: the months shared by all stations) |

Frame: NGL series (IGS14/IGS20) are in the centre-of-mass frame (CM), also for seasonal loading. Use Love numbers in
the CF frame (`LoveNumber.convert(Frame.CF)`) and convert the series first; [Section 9.5](#95-degree-1-reference-frames-and-geocentre-motion)
describes the whole process.

Load-model corrections: `ngl.load_corrections(folder, sites, models=('NTAL', 'NTOL'), frame=...)` returns the NGL/ESMGFZ
predictions to subtract in `clean(corrections=...)`. `frame` is `'cf'`, `'cm'`, or one frame per model, e.g.
`{'NTAL': 'cm', 'NTOL': 'cf'}`; default `'cf'`. In `studies/GNSS_GRACE` it is the setting `load_frame` (default `'cf'`), chosen
with the environment variable `GNSS_GRACE_LOAD_FRAME` = `cf` | `cm` | `mixed` (NTAL in CM, NTOL in CF); runs other than `cf` write to `<name>_lpcm` or
`<name>_lpmixed`. `download.py` fetches NTAL and NTOL in both frames into `loadpred/<model>.<frame>/<site>` (e.g.
`loadpred/ntal.cm/p059`); NGL's older combined files `loadpred/SITE.tenv3` hold the CF predictions and are still read when all
frames are `'cf'`. See
[Section 9.5](#95-degree-1-reference-frames-and-geocentre-motion) for the choice.

### 9.2 Monthly inversion and comparison with GRACE

```python
from src.inversion.workflow import MonthlyInversion
from src.observations.grace import Mascon, compare
inv = MonthlyInversion(basis, lln, ds, components=('U',), R=regularization.curvature(lat, lon, res))
res = inv.run(inv.choose_alpha(method='gcv'))              # one alpha: median of the monthly GCV choices
s = res.regional_series(glat, glon, inside)                # area-weighted mean EWH [m]; regional_mass() in Gt
g = Mascon.read(path).anomalies(ds.reference)              # CSR mascons, same reference period
stats = compare(res.months, s, g.months, g.regional_series(glat, glon, inside))   # r, RMS, NSE, amplitude ratio
```

The design matrix is computed once; months with the same stations share one decomposition, so a 15-year series
takes seconds. Any basis works. The whole chain, with settings in one file, is `studies/GNSS_GRACE/`
(`download.py` once, then `run.py`).

**Recommended configuration.** The data fit does not reveal an unsuitable basis, so ask for a theoretically reasonable
starting point before the inversion (rules of Yang et al., 2025, combined with the coverage of the network):

```python
from src.inversion.workflow import recommend_configuration
recommend_configuration(ds.lat, ds.lon)                                 # the 508 stations of the sample data
# station_spacing 0.48, lmax 373, region_grid 0.24, min_resolution 0.30, resolution 0.30, love_lmax 10000
recommend_configuration(ds.lat, ds.lon, resolution=0.5, subgrid=0.125)  # love_lmax 12719 for these cluster disks
```

| Key | Meaning |
|---|---|
| `station_spacing` | s = 2.5 x the median distance from the points of the network's bounding box to the nearest station [deg] |
| `lmax` | highest degree the stations resolve, 180/s, for spherical harmonics and Slepian functions |
| `region_grid` | coarsest grid that may define the Slepian region at that degree, 90/lmax [deg] |
| `min_resolution` | smallest cell for which 75 % of the network area lies within one cell of a station [deg] |
| `love_lmax` | Love-number degree required by the smallest disk of size `resolution` or `subgrid` |

It is a recommendation; the choice is yours. PyGLoad only warns, and continues, when the Love numbers are too short for
the disks, a degree exceeds 180/s (stations), 180/resolution (load grid, spherical harmonics) or 90/resolution (region
grid, Slepian), more than 25 % of the network area lies farther than one cell from a station, or stations lie outside the
cells (`inv.stations_outside` gives their indices). Extend the cells 1-2 degrees beyond the network and confirm the
choice with a checkerboard test.

**Formal uncertainty.** `inv.regional_sigma(res, glat, glon, inside)` gives the 1-sigma of the regional mean of each
epoch: the data noise propagated through the regularised solution and scaled by the a-posteriori unit weight. It
does not contain the regularisation bias (use checkerboard tests) or errors of the corrections; in the example
studies it is about 7 mm, far below the 44-59 mm differences from hydrological models, which are therefore dominated
by systematic errors. `studies/GNSS_GRACE/run.py` writes it to `series.csv` (`gnss_sigma_mm`).

### 9.3 Load outside the inverted region (far field)

Water outside the inverted cells deforms the stations too, and with no stations there to separate it, the inversion
maps it into the cells (+16 to +19 % regional annual amplitude in the example studies). It is predicted and removed
before the inversion:

```python
from src.observations.grace import Mascon, remove_far_field
g = Mascon.read(path).anomalies(ds.reference)                       # global CSR mascons
ds = remove_far_field(ds, g, lln, exclude=cells_box, land=True, near=12.0)
# GRACE-independent: a hydrological model (land storage, mm per land area), e.g. the WaterGAP 2.2e open loop
w = Mascon.read_model('OL_monthly_*.nc', variable='tws_mean')
ds = remove_far_field(ds, w.anomalies(('2006-01', '2016-12')), lln, exclude=cells_box, land=True, near=12.0)
```

| Option | Meaning |
|---|---|
| `land=True` | predict the land load only (land fraction from the 0.1° W3RA land mask in `input/land_mask`). Use it when the non-tidal ocean loading (NTOL) was removed from the series: CSR, JPL and GSFC mascons restore the de-aliasing product over the ocean, so predicting the ocean mascons would remove ocean loading twice. Always use it for model fields. |
| `near=12.0`, `coarse=2.0` | 0.5-degree cells within `near` degrees of the region and 2-degree cells over the rest of the globe (0.004 mm RMS from 0.5-degree cells everywhere at the PNW stations); `near=None` uses every cell of the grid given |
| `exclude=None` | predict the whole load (e.g. to compare stations with GRACE) |

Months without data are interpolated (gaps up to 3 months) or, in longer gaps and outside the period of the field,
taken from a fit of mean, trend, annual and semi-annual terms. In `studies/GNSS_GRACE/config.py`: `far_field`,
`far_field_global` and `far_field_model`.

### 9.4 Daily inversions and the common mode

Daily series use the same chain with daily epochs (Pacific Northwest and Hurricane Harvey examples of the GPS Solutions
paper):

```python
net.daily()                                                         # instead of net.monthly()
ds = net.to_dataset(components=('U', 'N', 'E'), reference=('2017-08-01', '2017-08-24'))
ds = ds.event_qc(window=('2017-08-01', '2017-10-10'))               # event quality control (Milliner et al., 2018)
ds = ds.remove_common_mode(reference=(31.0, 33.5, -99.0, -97.0))    # stack of stations assumed to be unloaded
inv = MonthlyInversion(basis, lln, ds, components=('U', 'N', 'E'), R=regularization.curvature(lat, lon, res))
res = inv.run(inv.choose_alpha(method='gcv', months=inv.months()[::10])).running_mean(3)   # 3-day means
```

| Item | Meaning |
|---|---|
| `GNSSNetwork.daily()` | daily epochs; the sigma of a day is the day-to-day scatter of the station about its monthly mean |
| `GNSSDataset.event_qc(window, min_fraction=0.7, max_noise_ratio=3.0)` | keeps stations with at least 70 % of the days in the window and day-to-day noise at most 3 times the network median; then `clean(min_years=1)` suffices |
| `GNSSDataset.remove_common_mode(reference)` | subtracts, per epoch and component, the mean of the reference stations (a box, a mask or a list of names; Wdowinski et al., 1997) |
| `MonthlyInversion(..., common_mode=('N', 'E'))` | estimates one offset per epoch and component with the load instead (monthly horizontals); monthly vertical inversions use none |
| `InversionResult.running_mean(n=3)` | averages n consecutive epochs |

The regional level of a daily inversion depends on which stations are assumed unloaded: for Hurricane Harvey it changes
by a factor of about 2 between stations north-west of the rain and a distant ring. Report the range; the reference is
the argument of `remove_common_mode`. The `HARVEY` settings in `studies/GNSS_GRACE/config.py` (`step='day'`,
`cme_reference`, event quality control; the ring as `cme_reference=dict(center=..., min_km=700, max_km=1300)`) give a
complete daily setup.

### 9.5 Degree 1: reference frames and geocentre motion

The GNSS series and the Love numbers must be in the same frame. NGL series are in the centre-of-mass frame (CM): besides the
deformation they contain the geocentre motion, the shift of CM relative to the centre of figure (CF) that water, ocean and
atmosphere cause together. PyGLoad converts everything to CF. The process in `studies/GNSS_GRACE`:

| Step | What happens | Function |
|---|---|---|
| 1 | read the NGL series (CM, IGS20) | `preprocessing.ngl` |
| 2 | subtract the atmospheric and ocean loading predictions (NTAL, NTOL; CF by default), then remove offsets, trend, outliers | `ngl.load_corrections`, `GNSSNetwork.clean` |
| 3 | monthly means or daily epochs | `monthly()`, `daily()` |
| 4 | geocentre motion T(X, Y, Z) from the global mascons: the displacement of the global load at 400 evenly spread points with CM minus CF Love numbers, fitted by a translation | `observations.grace.geocentre` |
| 5 | keep the mean, annual and semi-annual terms of T, project them on up, north and east of each station, detrend, subtract: CM to CF | `observations.grace.cm_to_cf` |
| 6 | degree-1 Love numbers to CF: h1, l1 and k1 minus (h1 + 2 l1)/3 (Blewitt, 2003); higher degrees do not depend on the frame | `LoveNumber.convert(Frame.CF)` |
| 7 | far field and inversion with these Love numbers | `remove_far_field`, `MonthlyInversion` |

Settings in `config.py`:

| `cm_to_cf` | Geocentre motion | Contains | Consistent `load_frame` |
|---|---|---|---|
| `'grace'` (default) | seasonal degree 1 of the global mascon solution | land water and ocean, not the atmosphere over land (removed in the GRACE processing) | `{'NTAL': 'cm', 'NTOL': 'cf'}`; the default `'cf'` is an approximation for the atmosphere |
| `'ngl'` | NGL's translation: the ITRF2020 seasonal model (Altamimi et al., 2023), based on satellite laser ranging; subtracted in step 2 with the load predictions (`load_corrections(..., cmcf_folder=...)`), replaces steps 4 and 5 | the total annual and semi-annual motion | `'cf'` |
| `False` | none: series in CM, Love numbers in CF | -- | only to test the size of the correction (+54 % and +57 % in annual amplitude) |

**Which one?** `'ngl'` is complete and independent of GRACE. `'grace'` uses the same degree 1 as the GRACE product that the
result is compared with. Neither is known to be more accurate: recent estimates of the annual motion agree within about 2.5 mm
per axis (Argus et al., 2026). In the example studies (Pacific Northwest, California; detrended, against LISFLOOD):

| Setting | NSE | Amplitude ratio GNSS/LISFLOOD |
|---|---|---|
| `'grace'`, NTAL and NTOL in CF (default) | 0.80, 0.59 | 0.93, 1.30 |
| `'grace'`, NTAL in CM, NTOL in CF | 0.77, 0.58 | |
| `'ngl'`, NTAL and NTOL in CF | 0.81, 0.58 | 1.02, 1.41 |

Report both when the amplitude matters, and prefer `'ngl'` (with `far_field_model`) when the result must be independent of GRACE,
e.g. to validate or assimilate it together with GRACE. Both options correct seasonal motion only: non-seasonal geocentre motion
stays in the series (in daily studies the common-mode removal takes out much of it), and trends are removed station by station.

---

## 10. Regional masks

`src/mesh/shape_mask.py` (requires geopandas and shapely):

| Class / function | Purpose |
|---|---|
| `basinMask(mask_resolution, new_mask_name, save_dir)` | `.load_shp(shp)`, `.shp_to_mask_global()`, `.shp_to_mask_crop(crop_box=None)`; writes an HDF5 file with `basin`, `sub_basin_<id>`, `lat`, `lon`, `resolution` |
| `basin2grid_shp(grid=(3, 3))` | splits a region into coarse cells; `.delete_tiny_grids()`, `.delete_ocean_grid()` |
| `getMask_flow(basin_name, coarse_cell=3, small_cell=0.1, is_ocean_removed=False)` | coarse cells plus fine masks in one go |
| `box2shp(box_area)` | rectangle to shapefile |

---

## 11. Physical constants

`src/utils/constants.py` is the single source of truth, used by every basis:

| Constant | Value | Note |
|---|---|---|
| `radiusm` | 6 378 136.3 m | |
| `rhoear` | 5517 kg/m^3 | |
| `Mass` | 4/3 pi a^3 rho_e | consistent with `rhoear` and `radiusm` (required for basis equivalence) |
| `rhow` | 1000 kg/m^3 | fresh water, as in Yang et al. (2025); change here only |
| `ggg` | 6.67384e-11 | |
| `GM` | G x Mass | |
| `grav` | 9.80665 m/s^2 | used for pressure conversion; gravity observables use GM/a^2 |

---

## 12. Tests and demos

```bash
python -m pytest tests -q       # 63 tests (those needing <data root>/input/LLN are skipped without it)
python examples/sample_pnw.py   # the sample data chain (doc/sample_data.md), about 1 min
python examples/slepian_truncation.py # Slepian truncation error over a regional mask
python studies/China/basis_comparison.py   # all bases over China, CSR mascon load (~10 min)
python studies/China/inversion.py           # closed-loop and checkerboard inversion tests (~2 min)
```

`tests/test_basis.py` checks the common interface: point-wise SH basis against grid synthesis, Slepian (all
functions retained) against SH, the Green's-function basis against the grid convolutions of `src.forward`, agreement
of SH and point-mass forward models, LOS and load synthesis. `tests/test_consistency.py` checks the constants, Love-number frames, kernel shapes, north/east projection, the
spherical-harmonic schemes, Slepian equivalence for every observable, the gravity kernel against Wang et al. (2012)
and the above/below gravity relation. `tests/test_preprocessing.py`, `test_gnss.py`, `test_inversion.py` and
`test_workflow.py` cover the NGL readers and load predictions, the cleaning and quality control, the solver and the
choice of the regularisation, the far field, the frame conversion and an end-to-end run on synthetic NGL files.

---

## 13. Known limitations

- The infinite LGF of Sect. 5 of the paper is not implemented (the paper's reference solution was computed with
  LoadVCD).
- Surface gravity is not available for D-LGF / CD-LGF (`DiskLoad.getGravity` raises).
- `LGF_Kummer.getGeoidheight` excludes degree 0 while the truncated and disk kernels include it.
- Tilt, strain and deflection of the vertical are not implemented.
- Spherical-harmonic analysis and the point/disk kernels store full Legendre arrays; memory grows as
  nlat x (L+1)^2 (about 375 MB at 0.5 deg, 3 GB at 0.25 deg).
- Earth-rotation excitation and geocentre motion belong to SAGEA-fluid; spectral unit conversions to SaGEA.

---

## 14. References

- Altamimi, Z., Rebischung, P., Collilieux, X., Métivier, L., & Chanard, K. (2023). ITRF2020: an augmented reference frame
  refining the modeling of nonlinear station motions. *Journal of Geodesy*, 97, 47. https://doi.org/10.1007/s00190-023-01738-w
- Argus, D. F., Gaastra, K. M., Haines, B. J., et al. (2026). Estimation and cause of the seasonal oscillation between
  Earth's centre of mass and centre of figure. *Geophysical Journal International*, 247(2), ggag314.
- Bevis, M., Melini, D., & Spada, G. (2016). On computing the geoelastic response to a disk load. *Geophysical
  Journal International*, 205(3), 1804-1812. https://doi.org/10.1093/gji/ggw115
- Blewitt, G., Hammond, W. C., & Kreemer, C. (2018). Harnessing the GPS data explosion for interdisciplinary science.
  *Eos*, 99. https://doi.org/10.1029/2018EO104623
- Blewitt, G. (2003). Self-consistency in reference frames, geocenter definition, and surface loading of the solid
  Earth. *Journal of Geophysical Research*, 108(B2), 2103. https://doi.org/10.1029/2002JB002082
- Chung, J., Nagy, J. G., & O'Leary, D. P. (2008). A weighted-GCV method for Lanczos-hybrid regularization.
  *Electronic Transactions on Numerical Analysis*, 28, 149-167.
- Dill, R., & Dobslaw, H. (2013). Numerical simulations of global-scale high-resolution hydrological crustal
  deformations. *Journal of Geophysical Research: Solid Earth*, 118, 5008-5017. https://doi.org/10.1002/jgrb.50353
- Farrell, W. E. (1972). Deformation of the Earth by surface loads. *Reviews of Geophysics*, 10(3), 761-797.
  https://doi.org/10.1029/RG010i003p00761
- Golub, G. H., Heath, M., & Wahba, G. (1979). Generalized cross-validation as a method for choosing a good ridge
  parameter. *Technometrics*, 21(2), 215-223. https://doi.org/10.1080/00401706.1979.10489751
- Hansen, P. C. (1992). Analysis of discrete ill-posed problems by means of the L-curve. *SIAM Review*, 34(4), 561-580.
  https://doi.org/10.1137/1034115
- Khan, S. A., et al. (2016). Geodetic measurements reveal similarities between post-Last Glacial Maximum and
  present-day mass loss from the Greenland ice sheet. *Science Advances*, 2(9), e1600931.
  https://doi.org/10.1126/sciadv.1600931
- Milliner, C., et al. (2018). Tracking the weight of Hurricane Harvey's stormwater using GPS data. *Science Advances*,
  4, eaau2477. https://doi.org/10.1126/sciadv.aau2477
- Schumacher, M., King, M. A., Rougier, J., Sha, Z., Khan, S. A., & Bamber, J. L. (2018). A new global GPS data set for
  testing and improving modelled GIA uplift rates. *Geophysical Journal International*, 214, 2164-2176.
  https://doi.org/10.1093/gji/ggy235
- Simons, F. J., Dahlen, F. A., & Wieczorek, M. A. (2006). Spatiospectral concentration on a sphere. *SIAM Review*,
  48(3), 504-536. https://doi.org/10.1137/S0036144504445765
- Sneeuw, N. (1994). Global spherical harmonic analysis by least-squares and numerical quadrature methods in
  historical perspective. *Geophysical Journal International*, 118(3), 707-716.
  https://doi.org/10.1111/j.1365-246X.1994.tb03995.x
- van Dijk, A. I. J. M., Peña-Arancibia, J. L., Wood, E. F., Sheffield, J., & Beck, H. E. (2013). Global analysis of
  seasonal streamflow predictability using an ensemble prediction system and observations from 6192 small catchments
  worldwide. *Water Resources Research*, 49, 2729-2746. https://doi.org/10.1002/wrcr.20251 (W3RA; source of the land mask)
- Wang, H., Xiang, L., Jia, L., Jiang, L., Wang, Z., Hu, B., & Gao, P. (2012). Load Love numbers and Green's functions
  for elastic Earth models PREM, iasp91, ak135, and modified models with refined crustal structure from Crust 2.0.
  *Computers & Geosciences*, 49, 190-199. https://doi.org/10.1016/j.cageo.2012.06.022
- Wdowinski, S., Bock, Y., Zhang, J., Fang, P., & Genrich, J. (1997). Southern California permanent GPS geodetic array:
  spatial filtering of daily positions for estimating coseismic and postseismic displacements induced by the 1992
  Landers earthquake. *Journal of Geophysical Research*, 102(B8), 18057-18070. https://doi.org/10.1029/97JB01378
- Yang, F., Shen, Y., Zhang, W., & Forootan, E. (2025). On the choice of basis functions for modeling Earth's elastic
  deformation due to surface loading. *Journal of Geophysical Research: Solid Earth*, 130, e2025JB031662.
  https://doi.org/10.1029/2025JB031662
