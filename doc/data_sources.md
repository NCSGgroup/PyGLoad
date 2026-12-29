# Data sources and licences

PyGLoad (the code) is released under the MIT licence. It reads, but does not redistribute, the data below; the
sample data package (see [sample_data.md](sample_data.md)) contains only the items marked "in sample".

| Data | Used for | Source | Terms | Cite |
|---|---|---|---|---|
| GNSS daily position series (tenv3, IGS20) and steps file | preprocessing | Nevada Geodetic Laboratory (NGL), geodesy.unr.edu; downloaded by `studies/GNSS_GRACE/download.py` | free use with citation (NGL terms of use) | Blewitt et al. (2018) |
| Non-tidal atmospheric (NTAL) and ocean (NTOL) loading predictions per station | corrections | ESMGFZ products, distributed by NGL at `geodesy.unr.edu/gps_timeseries/loadpredictions/{ntal,ntol}.{cm,cf}/<site>` (both frames; stored in `input/gnss/NGL/loadpred/<model>.<frame>/`; PyGLoad uses CF by default); the older combined files `tenv3_loadpredictions/SITE.tenv3` (CF) were withdrawn by NGL in 2026 | free use with citation | Dill and Dobslaw (2013) |
| CM → CF translation per station (optional) | frame conversion | NGL (`loadpredictions/cmcf`); not needed, PyGLoad computes the same ITRF2020 translation (`src/earth/geocentre.py`) | as NGL | Blewitt et al. (2018) |
| CSR GRACE/GRACE-FO RL06.3 mascons | far field, geocentre motion, comparison (subset in sample) | Center for Space Research, University of Texas at Austin | free use with citation | Save (2020), doi:10.15781/cgq9-nh24; Save et al. (2016) |
| JPL RL06.3 mascons (optional) | comparison | NASA JPL / PO.DAAC | free use with citation | Watkins et al. (2015); Wiese et al. (2016) |
| Load Love numbers (PREM, iasp91, ak135 and crustal variants) | all bases (Wang.dat in sample) | Wang et al. (2012), supplementary tables | academic use with citation | Wang et al. (2012) |
| Load Love numbers to high degree (optional) | kernels | Bevis et al. (2016) | academic use with citation | Bevis et al. (2016) |
| 0.1° land mask (in sample) | land cells, land-only far field | land mask of the W3RA hydrological model at 0.1°, as used in PyGLDA | redistributed with the sample data | van Dijk et al. (2013); Yang et al. (2025b) |
| LISFLOOD run lisfHR3a (daily, 0.5°, 2007–2020; regional extracts) | evaluation of the example studies | L. Jensen, GFZ Helmholtz Centre for Geosciences (OS LISFLOOD, ERA5 forcing, water use on) | CC BY 4.0 | Jensen et al. (2025); van der Knijff et al. (2010) |
| WaterGAP 2.2e open loop (monthly, 0.5°, 2002–2016) | GRACE-independent far field, evaluation | computed by the authors with PyGLDA v2 and the reprogrammed WaterGAP 2.2e (30-member ensemble mean, GSWP3-W5E5 forcing) | available from the authors on request | Müller Schmied et al. (2024); Nyenah et al. (2025); Yang et al. (2025b) |
| HydroSHEDS / shapefiles (optional) | regional masks | HydroSHEDS | HydroSHEDS licence | Lehner and Grill (2013) |

When you publish results obtained with PyGLoad, cite the data you used and PyGLoad itself (see
[CITATION.cff](../CITATION.cff)).

## References

- Bevis, M., Melini, D., & Spada, G. (2016). On computing the geoelastic response to a disk load. *Geophys. J. Int.*,
  205, 1804–1812. https://doi.org/10.1093/gji/ggw115
- Blewitt, G., Hammond, W. C., & Kreemer, C. (2018). Harnessing the GPS data explosion for interdisciplinary science.
  *Eos*, 99. https://doi.org/10.1029/2018EO104623
- Dill, R., & Dobslaw, H. (2013). Numerical simulations of global-scale high-resolution hydrological crustal
  deformations. *J. Geophys. Res. Solid Earth*, 118, 5008–5017. https://doi.org/10.1002/jgrb.50353
- Jensen, L., Dill, R., Balidakis, K., Grimaldi, S., Salamon, P., & Dobslaw, H. (2025). Global 0.05° water storage
  simulations with the OS LISFLOOD hydrological model for geodetic applications. *Geophys. J. Int.*, 241, 1840–1852.
  https://doi.org/10.1093/gji/ggaf129
- Lehner, B., & Grill, G. (2013). Global river hydrography and network routing: baseline data and new approaches to
  study the world's large river systems. *Hydrol. Process.*, 27, 2171–2186. https://doi.org/10.1002/hyp.9740
- Müller Schmied, H., et al. (2024). The global water resources and use model WaterGAP v2.2e: description and
  evaluation of modifications and new features. *Geosci. Model Dev.*, 17, 8817–8852.
  https://doi.org/10.5194/gmd-17-8817-2024
- Nyenah, E., et al. (2025). The process and value of reprogramming a legacy global hydrological model. *Geosci. Model
  Dev.*, 18, 5635–5653. https://doi.org/10.5194/gmd-18-5635-2025
- Save, H. (2020). CSR GRACE and GRACE-FO RL06 Mascon Solutions v02. https://doi.org/10.15781/cgq9-nh24
- Save, H., Bettadpur, S., & Tapley, B. D. (2016). High-resolution CSR GRACE RL05 mascons. *J. Geophys. Res. Solid
  Earth*, 121, 7547–7569. https://doi.org/10.1002/2016JB013007
- van der Knijff, J. M., Younis, J., & De Roo, A. P. J. (2010). LISFLOOD: a GIS-based distributed model for river basin
  scale water balance and flood simulation. *Int. J. Geogr. Inf. Sci.*, 24, 189–212.
  https://doi.org/10.1080/13658810802549154
- van Dijk, A. I. J. M., Peña-Arancibia, J. L., Wood, E. F., Sheffield, J., & Beck, H. E. (2013). Global analysis of
  seasonal streamflow predictability using an ensemble prediction system and observations from 6192 small catchments
  worldwide. *Water Resour. Res.*, 49, 2729–2746. https://doi.org/10.1002/wrcr.20251
- Wang, H., et al. (2012). Load Love numbers and Green's functions for elastic Earth models PREM, iasp91, ak135, and
  modified models with refined crustal structure from Crust 2.0. *Computers & Geosciences*, 49, 190–199.
  https://doi.org/10.1016/j.cageo.2012.06.022
- Watkins, M. M., et al. (2015). Improved methods for observing Earth's time variable mass distribution with GRACE
  using spherical cap mascons. *J. Geophys. Res. Solid Earth*, 120, 2648–2671. https://doi.org/10.1002/2014JB011547
- Wiese, D. N., Landerer, F. W., & Watkins, M. M. (2016). Quantifying and reducing leakage errors in the JPL RL05M GRACE
  mascon solution. *Water Resour. Res.*, 52, 7490–7502. https://doi.org/10.1002/2016WR019344
- Yang, F., Schumacher, M., Retegui-Schiettekatte, L., van Dijk, A. I. J. M., & Forootan, E. (2025b). PyGLDA: a
  fine-scale python-based global land data assimilation system for integrating satellite gravity data into
  hydrological models. *Geosci. Model Dev.*, 18, 6195–6217. https://doi.org/10.5194/gmd-18-6195-2025
