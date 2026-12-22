"""The nine pages of the Reconstruction Lab, in sidebar order."""

from .dashboard import DashboardTab
from .dense import DenseTab
from .geometry import GeometryTab
from .matching import MatchingTab
from .overview import OverviewTab
from .robustness import RobustnessTab
from .sparse import SparseTab
from .stereo import StereoTab
from .training import TrainingTab

TAB_CLASSES = [OverviewTab, GeometryTab, MatchingTab, SparseTab, StereoTab, DenseTab, DashboardTab, RobustnessTab,
               TrainingTab]

__all__ = ["TAB_CLASSES"]
