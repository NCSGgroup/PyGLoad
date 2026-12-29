"""
Settings of the GNSS-GRACE study; edit here, then run download.py (once, with internet), run.py and verify.py.
The region is chosen with the environment variable GNSS_GRACE_REGION (default PNW), e.g.

    GNSS_GRACE_REGION=CA python studies/GNSS_GRACE/run.py

The settings load_models, load_frame and cm_to_cf below are for NGL IGS20 series. Other GNSS series can be in another frame: read
"Read first: the reference frame of your GNSS data" in doc/user_guide.md before you use them here.
"""
import os

REGIONS = {
    # name: stations box (lat_min, lat_max, lon_min, lon_max) [deg]; output in <data root>/output/GNSS_GRACE/<name>/
    'PNW': (41.0, 50.0, -125.0, -116.0),        # Washington and Oregon (Fu et al., 2015)
    'CA': (35.0, 42.0, -124.0, -117.0),         # northern and central California (Argus et al., 2014)
    'HARVEY': (27.0, 33.0, -99.0, -91.0),       # south Texas and Louisiana, Hurricane Harvey 2017 (Milliner et al., 2018)
}
# settings that differ from the defaults below, per region
OVERRIDES = {
    'HARVEY': dict(step='day', start='2012-01', end='2021-12', resolution=0.25,
                   reference=('2012-01', '2021-12'),                  # GRACE anomalies (no GRACE in Aug-Oct 2017)
                   gnss_reference=('2017-08-01', '2017-08-24'),       # GNSS: change since the days before landfall
                   window=('2017-08-01', '2017-10-10'),               # days inverted (Milliner et al., 2018)
                   buffer=1.0,                                        # dense network, local event: cells 1 deg beyond it
                   # common mode stacked from the stations NW of the rain, as Milliner et al. (2018) did. The regional
                   # level depends on this choice (peak 32 Gt with it, 57 Gt with a ring of stations 700-1300 km away:
                   # cme_reference=dict(center=(29.8, -95.0), min_km=700, max_km=1300)), because every reference
                   # carries its own slow signal; see the paper's Harvey section
                   cme_reference=(31.0, 33.5, -99.0, -97.0),
                   common_mode=(),                                    # (stacking replaces the inversion's offsets)
                   # quality control for the event, as Milliner et al. (2018): at least 70 % of the days in the
                   # window and day-to-day noise at most 3 times the network median; then one year of data suffices
                   # for the trajectory fit (instead of 4), so stations installed shortly before the event are kept
                   min_years=1.0,
                   event_qc=dict(window=('2017-08-01', '2017-10-10'), min_fraction=0.7, max_noise_ratio=3.0)),
}
_region = os.environ.get('GNSS_GRACE_REGION', 'PNW')
_components = os.environ.get('GNSS_GRACE_COMPONENTS', 'U')         # 'U' or 'UNE'
# for tests; other values than the defaults add _cm<option> or _lp<frame> to the name of the output:
#   conversion of the series from CM to CF: 'ngl' (default), 'grace' or 'none' (see cm_to_cf below)
_cm_to_cf = os.environ.get('GNSS_GRACE_CM_TO_CF', 'ngl')
#   frame of the NTAL/NTOL predictions: 'cf' (default), 'cm' or 'mixed' (NTAL in CM, NTOL in CF)
_load_frame = os.environ.get('GNSS_GRACE_LOAD_FRAME', 'cf')
_step = os.environ.get('GNSS_GRACE_STEP', OVERRIDES.get(_region, {}).get('step', 'month'))   # 'month' or 'day'
if _region not in REGIONS:
    raise ValueError('GNSS_GRACE_REGION=%s; known regions: %s' % (_region, ', '.join(REGIONS)))

CONFIG = dict(
    name=_region + ('' if _components == 'U' else '_' + _components) + ('' if _step == 'month' else '_daily')
         + ('' if _cm_to_cf == 'ngl' else '_cm' + _cm_to_cf)
         + ('' if _load_frame == 'cf' else '_lp' + _load_frame),
                                                # output folder, e.g. PNW, PNW_UNE, PNW_daily
    box=REGIONS[_region],
    start='2006-01', end='2022-12',             # period
    min_years=4.0,                              # at least 4 years of daily data (Schumacher et al., 2018)
    frame='IGS20',                              # NGL archive
    reference=('2006-01', '2022-12'),           # common reference period of GNSS and GRACE anomalies (the whole
                                                # period, so stations installed late are kept)
    components=tuple(_components),              # ('U',) or ('U', 'N', 'E')
    step=_step,                                 # 'month' (monthly means) or 'day' (daily epochs)
    common_mode=('N', 'E'),                     # one network-wide offset per month for these components (used
                                                # only if they are in components): GNSS horizontals carry a
                                                # seasonal common mode that is not loading
    resolution=0.5,                             # cell size of the inversion [deg]
    buffer=2.0,                                 # cells extend this far beyond the station box [deg]
    min_land=0.3,                               # cells with less land are left out (0: keep ocean cells)
    far_field=12.0,                             # subtract the displacement of the GRACE load outside the cells
                                                # (0: none; needs grace_file): 0.5-degree cells within this many
                                                # degrees of the box, 2-degree cells over the rest of the globe
                                                # (far_field_global=False: nothing beyond far_field degrees). Only the
                                                # land load is predicted when load_models removes NTOL: the ocean
                                                # mascons hold the non-tidal ocean bottom pressure (GAD restored),
                                                # which NTOL already removed from the series
    far_field_global=True,
    far_field_model=None,                       # None: the far field from grace_file. Or a GRACE-independent model,
                                                # dict(files=<NetCDF file or glob, absolute or under <data root>/input/>,
                                                # variable='tws_mean'), e.g. the WaterGAP 2.2e open loop of PyGLDA v2:
                                                # dict(files='models/WaterGAP_OL_global/OL_monthly_*.nc',
                                                #      variable='tws_mean'); its land storage only (mm per land area)
    kernel='disk',                              # 'point_mass', 'disk' or 'cluster_disk'
    lmax=13000,                                 # Love numbers (Wang et al., 2012), CF frame
    alpha_method='gcv',                         # 'gcv', 'discrepancy', 'lcurve'
    nonnegative=False,                          # anomalies can be negative
    load_models=('NTAL', 'NTOL'),               # NGL/ESMGFZ load predictions removed from the series (atmosphere,
                                                # non-tidal ocean); () keeps them. Needs download.py's loadpred/ files
    load_frame={'cf': 'cf', 'cm': 'cm', 'mixed': {'NTAL': 'cm', 'NTOL': 'cf'}}[_load_frame],
                                                # frame of the load predictions: 'cf', because the IGS20 series hold no
                                                # day-to-day geocentre motion (user guide, section 9.5)
    cm_to_cf={'ngl': 'ngl', 'grace': 'grace', 'none': False}[_cm_to_cf],
                                                # NGL's IGS20 series are in CM, the Love numbers in CF. 'ngl': subtract
                                                # the ITRF2020 seasonal translation that the series carry, as in NGL's
                                                # CM:CF files (Altamimi et al., 2023; computed, no files needed).
                                                # 'grace': the seasonal geocentre motion of the global grace_file.
                                                # False: keep CM
    spatial_filter_km=500,                      # neighbour test radius (Schumacher et al., 2018)
    grace_file='mascon/CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc',   # under <data root>/input/
)
CONFIG.update({k: v for k, v in OVERRIDES.get(_region, {}).items() if k != 'step'})
