"""
***************************************************************************
 Data Preparation for Machine Learning
                                 
 CSV Export Processing Form

 Compiles required information to export raster data to CSV format.

***************************************************************************
    begin                : 2026-12-10
    copyright            : (C) 2026
    author               : Yafet Birhanu
    email                : yafet.birhanu@gmail.com

    license              : GPL-2.0-or-later
    SPDX-License-Identifier: GPL-2.0-or-later
***************************************************************************
"""
import math
import os
from typing import Any, Optional

import numpy as np
from osgeo import gdal, ogr, osr
import processing
from qgis.PyQt.QtGui import QIcon

from .algortithms.algorithm_csv import AlgorithmCSV
from qgis.core import (
    QgsProcessingParameterMultipleLayers,
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingFeedback,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterNumber,
    QgsProcessingParameterExtent,
    QgsVectorLayer, QgsProject
)



class CSVProcessing(QgsProcessingAlgorithm):

    INPUT_POINTS = "INPUT_POINTS"
    INPUT_RASTERS = "INPUT_RASTERS"
    RASTER_GRID_SAMPLE = "RASTER_GRID_SAMPLE"
    OUTPUT = "OUTPUT"

    NODATA = -9999

    def name(self) -> str:
        return "export_csv"

    def displayName(self) -> str:
        return "Export to CSV"

    def group(self) -> str:
        return "Data Preparation for Machine Learning"

    def groupId(self) -> str:
        return "ml_data_prep"

    def shortHelpString(self) -> str:
        return (
            "<p><b>Note: All input layers must be in the same unit(meters) and projected coordinate system.</b></p>"
            "<h3>Export Raster Layers to CSV</h3>"
            "<p>Raster data can be exported to a comma-delimited spreadsheet (CSV format) for further analysis or model training outside QGIS. Values can be exported along sampling points or for the entire reference raster.</p>"
            "<h2>Parameters</h2>"
            "<li><b>Choose Raster Layers: </b> Choose raster layers in the same coordinate system from which values will be exported to CSV.</li><br>"
            "<li><b>Input Feature Layers (Points): </b> Point feature layer used for sampling raster values.</li><br>"
            "<li><b>Input Raster for Grid Sampling: </b> If sampling of raster values is required along grids, all grid cell locations will be used for sampling.</li><br>"
            "<li><b>Output CSV: </b> Path where the output comma-delimited CSV file will be saved.</li><br>"

        )
  

    def initAlgorithm(
        self, config: Optional[dict[str, Any]] = None
    ):
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.INPUT_RASTERS,
                "Choose Raster Layers",
                layerType=QgsProcessing.TypeRaster,
                defaultValue=None,               
            )
        )
        
        self.addParameter(
            QgsProcessingParameterFeatureSource(
                self.INPUT_POINTS,
                "Input Feature Layer (Points)",
                defaultValue=None,  
                optional=True,  
            )
        )

        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.RASTER_GRID_SAMPLE,
                "Input Raster for Grid Sampling", 
                defaultValue=None,  
                optional=True            
            )   
        )

        self.addParameter(
            QgsProcessingParameterFileDestination(
                self.OUTPUT,
                "Output_CSV",
                fileFilter="CSV files (*.csv)"
                # defaultValue="output.csv"
            )
        )

    def processAlgorithm(
        self,
        parameters: dict[str, Any],
        context: QgsProcessingContext,
        feedback: QgsProcessingFeedback,
    ) -> dict[str, Any]:

        # ---------------------------------------------
        # 1. Load source raster
        # ---------------------------------------------
        rasters = self.parameterAsLayerList(
            parameters,
            self.INPUT_RASTERS,
            context
        )

        point_feature = self.parameterAsVectorLayer(
            parameters, self.INPUT_POINTS, context
        )

        #dataset = gdal.Open(feature.source())

        raster_grid_sample = self.parameterAsRasterLayer(
            parameters,
            self.RASTER_GRID_SAMPLE,
            context
        )
        # if raster_grid_sample is not None:
        #     AlgorithmCSV.get_ref_grid_info(raster_grid_sample)

        if not rasters:
            raise QgsProcessingException(
                "No raster layers provided."
            )

        if point_feature is None and raster_grid_sample is None:
            raise QgsProcessingException(
                "Either Input Feature Layer or Input Raster for Grid Sampling, must be provided."
            )
        rasters = [r for r in rasters if r is not None]
        # AlgorithmCSV.get_raster_csv(raster_grid_sample, rasters)
        # for raster in rasters:

        #     print(raster.name())
        #     print(raster.source())




        if point_feature is not None:

            csv_gdf = AlgorithmCSV.get_row_col(point_feature, rasters, feedback)

        elif raster_grid_sample is not None:
            # Mode 2: Use extent and grid size
            csv_gdf = AlgorithmCSV.get_raster_csv(raster_grid_sample, rasters, feedback)
        else:
            raise QgsProcessingException(
                "No valid input source provided."
            )






   


       

        # Create output raster with identical grid dimensions
        output_path = self.parameterAsFileOutput(
            parameters, self.OUTPUT, context
        )

       

        if not output_path:
            dataset = None
            raise QgsProcessingException(
                "Could not determine the output file path."
            )
        csv_gdf.to_csv(output_path, index=False)

        # Load CSV into QGIS
        csv_layer = QgsVectorLayer(
            output_path,
            "CSV Output",
            "ogr"
        )

        # Add CSV to the QGIS project
        if csv_layer.isValid():
            QgsProject.instance().addMapLayer(csv_layer)
        else:
            feedback.reportError("Could not load the output CSV into QGIS.")

        

        return {
            self.OUTPUT: output_path
        }

    def createInstance(self):
        return self.__class__()

    def icon(self):
        icon_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "icons",
            "csv.png"
        )
        return QIcon(icon_path)


