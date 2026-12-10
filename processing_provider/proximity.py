"""
***************************************************************************
 Data Preparation for Machine Learning
                                 
 Proximity Processing Form

 Compiles required information for calculating proximity.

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

from .algortithms.algorithm_proximity import AlgorithmDistanceNearest
from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingFeedback,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterNumber,
    QgsProcessingParameterExtent
)



class ProximityProcessing(QgsProcessingAlgorithm):

    INPUT = "INPUT"
    OUTPUT = "OUTPUT"

    NODATA = -9999

    def name(self) -> str:
        return "proximity"

    def displayName(self) -> str:
        return "Proximity (Air Distance)"

    def group(self) -> str:
        return "Data Preparation for Machine Learning"

    def groupId(self) -> str:
        return "ml_data_prep"

    def shortHelpString(self) -> str:
        return (
            "<p><b>Note: All input layers must be in the same unit(meters) and projected coordinate system.</b></p>"
            "<h3>Air Distance Calculation</h3>"
            "<p>Euclidean distance (straight-line or air distance) is calculated between the centre of each raster grid cell and the nearest point on a road or other line feature. The calculation measures the shortest straight-line distance, regardless of the road network connectivity or terrain conditions.</p>"
            "<h2>Parameters</h2>"
            "<li><b>Input Feature Layer (Road): </b> Line feature layer, such as a road network, used as the reference for distance calculations. The distance from each raster grid cell to the nearest point on the line features is calculated.</li><br>"
            "<li><b>Reference Raster (Grid Alignment): </b> Reference raster used to define the output extent, grid size, and georeferencing information, ensuring that the output raster grid cells are properly aligned with the reference raster.</li><br>"
            "<li><b>Reference Extent: </b> Extent of the area of interest used to define the output raster when no reference raster is provided.</li><br>"
            "<li><b>Grid Size: </b> Spatial resolution of the output raster, specified when no reference raster is provided.</li><br>"
            "<li><b>Output Proximity Raster: </b> Raster containing the calculated Euclidean distance from each grid cell to the nearest point on the input line features.</li><br>"

        )
  

    def initAlgorithm(
        self, config: Optional[dict[str, Any]] = None
    ):
        self.addParameter(
            QgsProcessingParameterFeatureSource(
                self.INPUT,
                "Input Feature Layer (Road)",
            )
        )

        self.addParameter(
            QgsProcessingParameterRasterLayer(
                "REFERENCE_RASTER",
                "Reference Raster (grid alignment)", 
                defaultValue=None,  
                optional=True            
            )   
        )

        self.addParameter(
            QgsProcessingParameterExtent(
                "REFERENCE_EXTENT",
                "Reference Extent",
                optional=True
            )
        )

        self.addParameter(
            QgsProcessingParameterNumber(
                "GRID_SIZE",
                "Gride size",
                type=QgsProcessingParameterNumber.Integer,
                minValue=10,
                optional=True
            )
        )


        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT,
                "Output Proximity Raster",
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
        feature = self.parameterAsSource(
            parameters, self.INPUT, context
        )

        if feature is None:
            raise QgsProcessingException(
                self.invalidSourceError(parameters, self.INPUT)
            )

        #dataset = gdal.Open(feature.source())

        reference_raster = self.parameterAsRasterLayer(
            parameters,
            "REFERENCE_RASTER",
            context
        )

        # Mode 2: Use extent and grid size
        extent = self.parameterAsExtent(
            parameters,
            "REFERENCE_EXTENT",
            context
        )

        if reference_raster:
            # Mode 1: Use reference raster
            reference_path = reference_raster.source()
            src = gdal.Open(reference_path)
        
            rows =  src.RasterYSize # reference_raster.height()
            cols =  src.RasterXSize # reference_raster.width()
            extent = reference_raster.extent()
            crs = reference_raster.crs()

            pixel_width = extent.width() / cols
            pixel_height = extent.height() / rows
        
            # Get geotransform
            transform = src.GetGeoTransform()
            # Get projection
            projection = src.GetProjection()
            src = None

        elif not extent.isNull():

            grid_size = self.parameterAsInt(
                parameters,
                "GRID_SIZE",
                context
            )
            if int(grid_size) == 0:
                raise QgsProcessingException(
                    "Please set the grid size"
                )

            cols = math.ceil(extent.width() / grid_size)
            rows = math.ceil(extent.height() / grid_size)

            pixel_width = grid_size
            pixel_height = grid_size

            crs = feature.sourceCrs()

            transform = (
                extent.xMinimum(),
                grid_size,
                0,
                extent.yMaximum(),
                0,
                -grid_size
            )

            projection = crs.toWkt()
   
        else:
            raise QgsProcessingException(
                "Either a reference raster or both an extent and grid size must be provided."
            )


   


        feedback.pushInfo(
            f"Input val: {cols} x {rows}, Pixel size: {pixel_width} x {pixel_height}, CRS: {crs.authid()}"
        )

        # Get input vector layer
        vector_layer = self.parameterAsVectorLayer(
            parameters,
            self.INPUT,
            context
        )

        # Create output raster with identical grid dimensions
        output_path = self.parameterAsOutputLayer(
            parameters, self.OUTPUT, context
        )

        if not output_path:
            dataset = None
            raise QgsProcessingException(
                "Could not determine the output file path."
            )
        driver = gdal.GetDriverByName("GTiff")

        out_dataset = driver.Create(
            output_path,
            cols,
            rows,
            1,
            gdal.GDT_Int32
        )

        if out_dataset is None:
            raise QgsProcessingException("Could not create output raster.")

        out_dataset.SetGeoTransform(transform)
        out_dataset.SetProjection(projection)

        band = out_dataset.GetRasterBand(1)
        band.SetNoDataValue(-9999)
        band.Fill(-9999)

        layer_full_name = vector_layer.source()

        if feedback.isCanceled():
            out_dataset = None
            raise QgsProcessingException("Processing was canceled.")
        if "|layername=" in layer_full_name:
            vector_path, layer_name = layer_full_name.split("|layername=", 1)
        else:
            vector_path = layer_full_name
            layer_name = None

        # rasterize vector layer to the output raster
        vector_ds = ogr.Open(vector_path)

        if vector_ds is None:
            out_dataset = None
            raise QgsProcessingException("Could not open vector layer.")
        
        ogr_layer = vector_ds.GetLayer()

        result =gdal.RasterizeLayer(
            out_dataset,
            [1],
            ogr_layer,
            burn_values=[1],
            options=["ALL_TOUCHED=TRUE"]
        )
        if result != gdal.CE_None:
            vector_ds = None
            out_dataset = None
            raise QgsProcessingException("Rasterization failed.")

        #Convert raster band to NumPy array
        arr = band.ReadAsArray() 
        arr = AlgorithmDistanceNearest.distance_from_feature(arr, (rows, cols), (pixel_width, pixel_height), feedback)
  

        band.WriteArray(arr)
        band.SetNoDataValue(-9999)
        band.SetDescription(
            f"Edited band {1}"
        )




        

        metadata = {
            "band_count": 1,
            "data_type": "Int32",
            "descriptions":"Air distance to the nearest line feature",
            "name": "air_distance",
            "nodata_value": -9999,
        }



        out_dataset.SetMetadata(metadata)

        # Flush and close the output before QGIS loads it.
        band.FlushCache()
        out_dataset.FlushCache()

        vector_ds = None
        out_dataset = None
      

        feedback.pushInfo(
            f"Output saved: {output_path}"
        )
        feedback.pushInfo(str(metadata))


        return {
            self.OUTPUT: output_path
        }

    def createInstance(self):
        return self.__class__()

    def icon(self):
        icon_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "icons",
            "proximity.png"
        )
        return QIcon(icon_path)


