# PyGLoad

**PyGLoad — a Python toolbox for GNSS loading: elastic deformation from surface loads (forward modelling) and the inversion of GNSS displacements for terrestrial water storage, with a choice of basis functions.**

PyGLoad computes how the solid Earth deforms under surface water loads and inverts GNSS displacements for the water
storage that caused them. Spherical harmonics, point-mass and disk-load Green's functions (D-LGF, CD-LGF) and Slepian
functions share one interface, so every computation can be repeated with another basis (Yang et al., 2025).

## Read this first: the reference frame of your GNSS data

**Know which frame your GNSS series are in before you invert them.** Series from different providers, and even from the same
provider in different releases, carry a different seasonal motion of the whole network. It is as large as the hydrological
signal, the data fit does not reveal it, and with the wrong correction it is turned into water: in our two monthly examples the
annual water storage becomes about 40-50 % too large.

PyGLoad inverts displacements in the centre-of-figure frame (CF). Bring your data there first:

| Your series | Seasonal frame | What to do |
|---|---|---|
| NGL, IGS20 (ITRF2020) | CM: they carry the seasonal translation of ITRF2020 | subtract it: `cm_to_cf(dataset)` (the default of `studies/GNSS_GRACE`) |
| ITRF2014 / IGS14 and older | CF: the frame has no seasonal motion | **no** conversion; it would add an error |
| other providers, or your own processing | depends on how the network was aligned | read the documentation, then [check your data](doc/user_guide.md#read-first-the-reference-frame-of-your-gnss-data) |

- **Atmospheric and ocean loading (NTAL, NTOL):** subtract the **CF** version, once, and not if your provider already did.
- **Do not mix sources** (a geocentre motion from GRACE, SLR or a model) with series that were aligned to another one: the
  difference between the two stays in your data.

The [user guide](doc/user_guide.md#read-first-the-reference-frame-of-your-gnss-data) explains why, and how to test your own series.

## What it does

- **Forward modelling**: GNSS displacement (up, north, east), geoid, gravity and InSAR line of sight from a load.
- **GNSS preprocessing**: download of NGL station series, offsets, outliers, data selection, monthly means and
  quality control, following Schumacher et al. (2018).
- **Configuration checks**: disk radii from the cell area, the Love-number degree each kernel needs and the degree the
  station spacing resolves are derived and checked, with warnings when a basis exceeds what the network resolves.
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

> Yang, F., Schumacher, M., Zhang, W., & Forootan, E. (2026). PyGLoad: terrestrial water storage from GNSS loading
> with interchangeable and verified basis functions (v1.0.0) [Software]. Zenodo.
> https://doi.org/10.5281/zenodo.XXXXXXX *(DOI added at release)*

> Yang, F., Schumacher, M., Zhang, W., & Forootan, E. PyGLoad: terrestrial water storage from GNSS loading with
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
