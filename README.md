# PyGLoad

**PyGLoad — a Python toolbox for GNSS loading: elastic deformation from surface loads (forward modelling) and the inversion of GNSS displacements for terrestrial water storage, with a choice of basis functions.**

PyGLoad computes how the solid Earth deforms under surface water loads and inverts GNSS displacements for the water
storage that caused them. Spherical harmonics, point-mass and disk-load Green's functions (D-LGF, CD-LGF) and Slepian
functions share one interface, so every computation can be repeated with another basis (Yang et al., 2025).

## Read this first: the reference frame of your GNSS data

**Every GNSS station has two movements that repeat every year, and only one of them is water:**

1. **Deformation**: water pushes the ground down. This gives the water storage.
2. **Shift**: the centre of mass of the whole Earth moves with the seasons, so all stations seem to move together. This is not
   water below your stations.

Some GNSS series still contain the shift, others do not. If it is left in, it is turned into water: in our two monthly examples the
annual water storage becomes about 40-50 % larger. If it is subtracted where it is not present, the error is as large. The data fit
does not reveal either mistake.

| Your series | Deformation | Shift | What to do before the inversion |
|---|---|---|---|
| NGL, IGS20 (ITRF2020) | in the series | **in the series** | subtract it: `cm_to_cf(dataset)` (the default of `studies/GNSS_GRACE`) |
| IGS14 / ITRF2014 and older | in the series | already gone | nothing; the correction would add an error |
| IGS20 from another provider, or your own processing | in the series | depends on how the network was aligned | do **not** assume that it is like NGL: read the documentation and [check your data](doc/user_guide.md#check-your-own-data) |

- **Atmospheric and ocean loading (NTAL, NTOL):** subtract the **CF** version, once, and not if your provider already did.
- **Do not mix sources** (a geocentre motion from GRACE, SLR or a model) with series that were aligned to another one: the
  difference between the two stays in your data.

The [user guide](doc/user_guide.md#read-first-the-reference-frame-of-your-gnss-data) explains this step by step, with an example and a test
for your own series.

## What it does

- **Forward modelling**: GNSS displacement (up, north, east), geoid, gravity and InSAR line of sight from a load.
- **GNSS preprocessing**: download of NGL station series, offsets, outliers, data selection, monthly means and
  quality control, following Schumacher et al. (2018).
- **Theory-based configuration, the first principle of PyGLoad**: the data fit does not reveal a wrongly configured basis, so
  the disk radius, the Love-number degree of each kernel, the degree of spectral bases and the cell size follow from theory
  (Yang et al., 2025) and from the station network. PyGLoad recommends them and warns about departures
  ([user guide, Section 7](doc/user_guide.md#7-choosing-a-basis-function)).
- **Consistency corrections**: conversion of the series to the CF frame, non-tidal atmospheric and ocean loading, removal of the load
  outside the region (from GRACE or a hydrological model) and network common modes.
- **Inversion**: regularised monthly or daily inversion of vertical and horizontal displacements for water storage,
  with formal uncertainties and the regularisation chosen automatically (GCV, L-curve or discrepancy principle).
- **Comparison**: regional water storage and mass from GNSS against GRACE mascons and gridded hydrological models.

## Getting started

```bash
git clone https://github.com/NCSGgroup/PyGLoad.git && cd PyGLoad
bash installation/setup_env.sh install --data-root /path/to/PyGLoad_external_data
conda activate pygload
```

Requires Python 3.10 or newer (tested on Linux). The script creates the Python environment, registers a data folder outside the code and checks the setup; the code
itself needs no installation (scripts import `src` from the repository). Put the load Love numbers in the input
folder of the data folder.

Step-by-step instructions are in the [installation guide](doc/installation.md).

## Where to go next

| To ... | See |
|---|---|
| run a first inversion in a minute | [sample data](doc/sample_data.md) and `examples/sample_pnw.py` |
| learn the concepts and all options | [user guide](doc/user_guide.md) |
| see where the data come from and their terms | [data sources](doc/data_sources.md) |
| try the basis functions on small cases | [examples/](examples) |
| invert GNSS for water storage and compare with GRACE | [studies/GNSS_GRACE/](studies/GNSS_GRACE) |
| validate a monthly water storage product against GNSS vertical loading | [studies/GNSS_TWS_validation/](studies/GNSS_TWS_validation) |
| reproduce published results | [studies/](studies) |

## Repository layout

| Folder | Content |
|---|---|
| [src/](src) | the core code, imported as `src` |
| [examples/](examples) | short demonstrations |
| [studies/](studies) | complete, reproducible studies: `China`, `Fu2015_PNW`, `GNSS_GRACE`, `GNSS_TWS_validation` |
| [tests/](tests) | automated tests |
| [doc/](doc) | installation guide, user guide, sample data, data sources |
| [installation/](installation) | environment and data-path settings |

Data never live in the code folder: inputs, caches and results all go to the data folder chosen at installation.

## Citation

Please cite the software release and the papers:

> Yang, F., Schumacher, M., Mehrnegar, N., Zhang, W., & Forootan, E. (2026). PyGLoad: terrestrial water storage from
> GNSS loading with interchangeable and verified basis functions (v1.0.0) [Software]. Zenodo.
> https://doi.org/10.5281/zenodo.XXXXXXX *(DOI added at release)*

> Yang, F., Schumacher, M., Mehrnegar, N., Zhang, W., & Forootan, E. PyGLoad: terrestrial water storage from GNSS loading with
> interchangeable and verified basis functions. *GPS Solutions* (submitted).

> Yang, F., Shen, Y., Zhang, W., & Forootan, E. (2025). On the choice of basis functions for modeling Earth's elastic
> deformation due to surface loading. *Journal of Geophysical Research: Solid Earth*, 130, e2025JB031662.
> https://doi.org/10.1029/2025JB031662

When you use GNSS series from the Nevada Geodetic Laboratory, please also cite Blewitt, Hammond & Kreemer (2018),
*Eos*, 99. See [CITATION.cff](CITATION.cff).

PyGLoad belongs to the GravityPython toolboxes, with [PyHawk](https://github.com/NCSGgroup/PyHawk),
[SaGEA](https://github.com/NCSGgroup/SaGEA), [PyGLDA](https://github.com/AAUGeodesyGroup/PyGLDA) and
[SAGEA-fluid](https://github.com/NCSGgroup/SAGEA-fluid).

## License

[MIT](LICENSE). The load Love numbers (Wang et al., 2012; Bevis et al., 2016) are third-party data.

Contact: Fan Yang, Aalborg University — [fany@plan.aau.dk](mailto:fany@plan.aau.dk)
