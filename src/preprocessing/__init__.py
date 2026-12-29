"""
GNSS preprocessing: from raw daily station series to monthly displacement anomalies ready for inversion.

    ngl          station list, station selection and download from the Nevada Geodetic Laboratory
    series       StationSeries, read_tenv3, read_ngl_steps (equipment changes and earthquakes)
    trajectory   trajectory model (trend, offsets, post-seismic, seasonal) with outlier rejection
    network      GNSSNetwork (clean, quality control, monthly means, common reference period) and GNSSDataset

READ FIRST - reference frame: know which frame your GNSS series are in. PyGLoad inverts displacements in the CF frame.
NGL IGS20 series carry the seasonal translation of ITRF2020 (CM) and must be converted, observations.grace.cm_to_cf(dataset);
ITRF2014/IGS14 and older series are CF at seasonal periods and must not. Subtract load predictions (NTAL, NTOL) in CF.
With the wrong choice the annual water storage is tens of per cent wrong although the data fit is good. See the user guide,
"Read first: the reference frame of your GNSS data".
"""
from src.preprocessing.series import COMPONENTS, StationSeries, Step, read_tenv3, read_ngl_steps
from src.preprocessing.trajectory import trajectory_design, fit_trajectory
from src.preprocessing.network import GNSSNetwork, GNSSDataset
