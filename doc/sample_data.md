# Sample data

A small data package lets you run the GNSS → water-storage chain without downloading NGL series or a global GRACE
solution. It reproduces the Pacific Northwest example of the GPS Solutions paper in about a minute.

**Download:** Zenodo, DOI [`10.5281/zenodo.25797040`](https://doi.org/10.5281/zenodo.25797040), file `PyGLoad_sample_data.zip`
(about 8 MB).

## Install

Unpack the archive into your data folder (the one registered with
`bash installation/setup_env.sh install --data-root ...`), or use it as a data folder of its own:

```bash
unzip PyGLoad_sample_data.zip -d /path/to          # creates /path/to/PyGLoad_sample_data/input/...
export PYGLOAD_DATA=/path/to/PyGLoad_sample_data   # or: data_root = ... in installation/pygload_paths.cfg
python examples/sample_pnw.py                      # vertical, about 1 min
python examples/sample_pnw.py UNE                  # vertical and horizontal, about 1.5 min
```

Expected output (`<data root>/output/sample_PNW/summary.txt`):

```
GNSS vs GRACE over the land in (41.0, 50.0, -125.0, -116.0), 172 common months, both detrended: r = 0.91, RMS = 40.9 mm,
NSE = 0.81, amplitude ratio = 1.05; formal 1-sigma of the GNSS series: median 7.1 mm
```

Small differences (third digit) are possible with other BLAS libraries.

## Content

| File (under `input/`) | Content | Source and terms |
|---|---|---|
| `sample/PNW_dataset_UNE.npz` | 508 NGL stations in 41–50° N, 125–116° W; monthly displacement anomalies 2006–2022 (U, N, E) and their sigmas [m] (`GNSSDataset.load`) | Derived from NGL IGS20 daily series (Blewitt et al., 2018) with `studies/GNSS_GRACE/run.py`, step 1: offsets and trajectory removed, ESMGFZ non-tidal atmospheric and ocean loading (Dill and Dobslaw, 2013, CF frame) removed, converted from CM to CF with the seasonal translation of ITRF2020 (Altamimi et al., 2023). Cite NGL and ESMGFZ when you use it |
| `mascon/CSR_RL0603_mascons_PNW_sample.nc` | CSR GRACE/GRACE-FO RL06.3 mascons, 29–62° N, 137–104° W, all months to the release date | Subset of Save (2020), doi:10.15781/cgq9-nh24; Save et al. (2016) |
| `LLN/Wang.dat` | Load Love numbers to degree 13 000 (PREM, Wang et al., 2012) | Wang et al. (2012), Computers & Geosciences 49, 190–199 |
| `land_mask/land_mask_res0.1.h5` | Global 0.1° land mask (1 = land) | Land mask of the W3RA hydrological model (van Dijk et al., 2013) at 0.1°, as used in PyGLDA (Yang et al., 2025b) |

The sample replaces two steps of the full study by their results: the GNSS preprocessing (which needs the NGL series)
and the global part of the far field (the grid reaches 12° beyond the region; the rest of the globe adds 0.2 mm RMS at
the stations). Everything else (far-field removal, basis, inversion, regularisation choice, formal uncertainty,
comparison with GRACE) runs as in `studies/GNSS_GRACE/`.

## References

- Blewitt, G., Hammond, W. C., & Kreemer, C. (2018). Harnessing the GPS data explosion for interdisciplinary science.
  *Eos*, 99. https://doi.org/10.1029/2018EO104623
- Dill, R., & Dobslaw, H. (2013). Numerical simulations of global-scale high-resolution hydrological crustal
  deformations. *J. Geophys. Res. Solid Earth*, 118, 5008–5017. https://doi.org/10.1002/jgrb.50353
- Save, H. (2020). CSR GRACE and GRACE-FO RL06 Mascon Solutions v02. https://doi.org/10.15781/cgq9-nh24
- Save, H., Bettadpur, S., & Tapley, B. D. (2016). High-resolution CSR GRACE RL05 mascons. *J. Geophys. Res. Solid
  Earth*, 121, 7547–7569. https://doi.org/10.1002/2016JB013007
- van Dijk, A. I. J. M., Peña-Arancibia, J. L., Wood, E. F., Sheffield, J., & Beck, H. E. (2013). Global analysis of
  seasonal streamflow predictability using an ensemble prediction system and observations from 6192 small catchments
  worldwide. *Water Resources Research*, 49, 2729–2746. https://doi.org/10.1002/wrcr.20251
- Wang, H., Xiang, L., Jia, L., et al. (2012). Load Love numbers and Green's functions for elastic Earth models PREM,
  iasp91, ak135, and modified models with refined crustal structure from Crust 2.0. *Computers & Geosciences*, 49,
  190–199. https://doi.org/10.1016/j.cageo.2012.06.022
- Yang, F., Schumacher, M., Retegui-Schiettekatte, L., van Dijk, A. I. J. M., & Forootan, E. (2025b). PyGLDA: a
  fine-scale python-based global land data assimilation system for integrating satellite gravity data into
  hydrological models. *Geosci. Model Dev.*, 18, 6195–6217. https://doi.org/10.5194/gmd-18-6195-2025
