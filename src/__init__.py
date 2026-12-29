"""
PyGLoad: elastic loading deformation of the Earth (GNSS displacement, geoid, gravity) from surface water loads,
and the inversion of GNSS observations for those loads, with a choice of basis functions (Yang et al., 2025).

READ FIRST - reference frame: know which frame your GNSS series are in. PyGLoad inverts displacements in the CF frame.
NGL IGS20 series carry the seasonal translation of ITRF2020 (CM) and must be converted, observations.grace.cm_to_cf(dataset);
ITRF2014/IGS14 and older series are CF at seasonal periods and must not. Subtract load predictions (NTAL, NTOL) in CF.
With the wrong choice the annual water storage is tens of per cent wrong although the data fit is good. See the user guide,
"Read first: the reference frame of your GNSS data".

The code lives in the folder src/ of the repository and is imported from the repository folder, as in PyGLDA v2:
scripts put that folder on the path (see examples/ and studies/), then `from src.basis ... import ...` or
`import src as pgl`. The main classes are available directly:

    import src as pgl
    lln = pgl.LoveNumber().config(lmax=13000, method=pgl.LLN_Data.Wang).get_Love_number()
    basis = pgl.GreenFunctionBasis.from_grid(lat, lon, 0.25, kernel='cluster_disk')
    A = basis.design_matrix(station_lat, station_lon, lln, pgl.Displacement.Vertical)
    sol = pgl.RegularizedLeastSquares(A, sigma, R).solve(d, alpha)

Subpackages: earth (Love numbers, observables), basis (spherical harmonics, Green's functions, Slepian),
forward, preprocessing (NGL series, GNSS network), inversion, observations (GRACE and model fields, synthetic data),
mesh (grids, masks, land fraction), utils; config holds the data root.
"""
__version__ = '1.0.0'

from src.config import FileTool
from src.utils.enums import Displacement, LLN_Data, LLN_variable, Frame
from src.utils.constants import EarthConstant
from src.earth.love_numbers import LoveNumber
from src.basis.base import Basis
from src.basis.spherical_harmonic.sh_basis import SphericalHarmonicBasis
from src.basis.green.gf_basis import GreenFunctionBasis
from src.basis.slepian import SlepianBasis
from src.forward.model import ForwardModel
from src.inversion.solver import RegularizedLeastSquares
from src.inversion import regularization
from src.preprocessing import GNSSNetwork, GNSSDataset, read_tenv3, read_ngl_steps
from src.inversion.workflow import MonthlyInversion, InversionResult, recommend_configuration
from src.observations.grace import Mascon

__all__ = ['FileTool', 'Displacement', 'LLN_Data', 'LLN_variable', 'Frame', 'EarthConstant', 'LoveNumber', 'Basis',
           'SphericalHarmonicBasis', 'GreenFunctionBasis', 'SlepianBasis', 'ForwardModel', 'RegularizedLeastSquares',
           'regularization', 'GNSSNetwork', 'GNSSDataset', 'read_tenv3', 'read_ngl_steps', 'MonthlyInversion', 'InversionResult', 'Mascon',
           '__version__']
