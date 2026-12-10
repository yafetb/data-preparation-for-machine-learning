
import os

import pandas as pd
import geopandas as gpd
import shapely

from qgis.core import QgsProcessingProvider
from qgis.PyQt.QtGui import QIcon


from .terrain import TerrainProcessing
from .proximity import ProximityProcessing
from .accessibility import AccessibilityProcessing
from .road_distance import RoadDistanceProcessing
from .export_csv import CSVProcessing

class Provider(QgsProcessingProvider):

    """ The provider of our plugin. """

    def loadAlgorithms(self):
        """ Load each algorithm into the current provider. """
        #self.addAlgorithm(ExampleProcessingAlgorithm())
        self.addAlgorithm(TerrainProcessing())
        self.addAlgorithm(ProximityProcessing())
        self.addAlgorithm(AccessibilityProcessing())
        self.addAlgorithm(RoadDistanceProcessing())
        self.addAlgorithm(CSVProcessing())

        # add additional algorithms here
        # self.addAlgorithm(MyOtherAlgorithm())

    def id(self) -> str:
        """The ID of your plugin, used for identifying the provider.

        This string should be a unique, short, character only string,
        eg "qgis" or "gdal". This string should not be localised.
        """
        return 'DPML'

    def name(self) -> str:
        """The human friendly name of your plugin in Processing.

        This string should be as short as possible (e.g. "Lastools", not
        "Lastools version 1.0.1 64-bit") and localised.
        """
        return self.tr('Data Preparation for Machine Learning')

    def icon(self) -> QIcon:
        """Should return a QIcon which is used for your provider inside
        the Processing toolbox.
        """
        icon_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "icons",
            "provider.svg"
        )
        return QIcon(icon_path)