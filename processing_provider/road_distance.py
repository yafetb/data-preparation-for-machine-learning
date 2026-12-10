"""
***************************************************************************
 Data Preparation for Machine Learning
                                 
 Road Distance Processing Form

 Compiles required information for calculating road distance.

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
import geopandas as gpd
import shapely
import pandas as pd
from .algortithms.algorithm_road_distance import AlgorithmRoadDistance
import shapely
from osgeo import gdal, ogr, osr
import processing
from qgis.PyQt.QtGui import QIcon
from .algortithms.algorithm_accessibility import AlgorithmAccessebility
from .algortithms.algorithm_proximity import AlgorithmDistanceNearest
from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingFeedback,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterNumber,
    QgsProcessingParameterExtent,
    QgsProcessingUtils,  
)



class RoadDistanceProcessing(QgsProcessingAlgorithm):

    INPUT_POINT = "INPUT_POINT"
    INPUT_LINE = "INPUT_LINE"

    OUTPUT_ROAD = "OUTPUT_ROAD"
    OUTPUT_GRID = "OUTPUT_GRID"
    NAME = "Output GeoTIFF"

    NODATA = -9999

    def name(self) -> str:
        return "road_distance"

    def displayName(self) -> str:
        return "Road Distance"


    def group(self) -> str:
        return "Data Preparation for Machine Learning"

    def groupId(self) -> str:
        return "ml_data_prep"
    

    def shortHelpString(self) -> str:
        return (
            "<p><b>Note: All input layers must be in the same unit(meters) and projected coordinate system.</b></p>"
            "<h3>Road Distance Calculation</h3>"
            "<p>Road distance is calculated both along the road network and across the entire output raster extent. A point feature is used as the source for distance calculations. The distance is measured along the road network, starting from the nearest point on the road to the source and extending to each destination location on the road.</p>"
            "<h2>Parameters</h2>"
            "<li><b>Input Point Feature Layer (Source or Destination): </b> Point feature used as the source for distance calculations. This vector layer must contain exactly one point feature.</li><br>"
            "<li><b>Input Line Feature Layer (Road): </b> Topologically correct and valid line features representing the road network.</li><br>"
            "<li><b>Reference Raster (Grid Alignment): </b> Reference raster used to define the output extent, grid size, and georeferencing information, ensuring that the output raster is properly aligned with the reference raster.</li><br>"
            "<li><b>Reference Extent: </b> Extent of the area of interest used to define the output raster when no reference raster is provided.</li><br>"
            "<li><b>Grid Size: </b> Spatial resolution of the output raster, specified when no reference raster is provided.</li><br>"
            "<li><b>Distance Along Road: </b> Raster output containing distance values along the road network only. Each grid cell represents the calculated distance along the road from the source.</li><br>"
            "<li><b>Distance from Nearest Road: </b> Raster output containing the distance from each grid cell to the nearest point on the road network, measured from the source along the road network.</li><br>"
                
        )
  

    def initAlgorithm(
        self, config: Optional[dict[str, Any]] = None
    ):
        self.addParameter(
            QgsProcessingParameterFeatureSource(
                self.INPUT_POINT,
                "Input Point Feature Layer (Source or Destination) - should be a single point feature",
            )
        )
                
        self.addParameter(
            QgsProcessingParameterFeatureSource(
                self.INPUT_LINE,
                "Input Line Feature Layer (Road)",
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
        
        parameter = QgsProcessingParameterRasterDestination(
                self.OUTPUT_ROAD,
                "distance along road",
                #defaultValue="road_dist_road_only.tif"
            )        
        parameter.setHelp("Calculates distance along connected road segments, excluding off-road distance.")
        self.addParameter(parameter)

        parameter = QgsProcessingParameterRasterDestination(
                self.OUTPUT_GRID,
                "distance from nearest road",
                #defaultValue="road_dist_cover.tif"
            )
        parameter.setHelp("Calculates distance for the entire area from source to nearest road for every grid.")
        self.addParameter(parameter)    

    def processAlgorithm(
        self,
        parameters: dict[str, Any],
        context: QgsProcessingContext,
        feedback: QgsProcessingFeedback,
    ) -> dict[str, Any]:

        # ---------------------------------------------
        # 1. Load source raster
        # ---------------------------------------------
        pont_feature = self.parameterAsSource(
            parameters, self.INPUT_POINT, context
        )

        if pont_feature is None:
            raise QgsProcessingException(
                self.invalidSourceError(parameters, self.INPUT_POINT)
            )

        line_feature = self.parameterAsSource(
            parameters, self.INPUT_LINE, context
        )

        if line_feature is None:
            raise QgsProcessingException(
                self.invalidSourceError(parameters, self.INPUT_LINE)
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

            crs = line_feature.sourceCrs()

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

        # Get input point vector layer
        point_vector_layer = self.parameterAsVectorLayer(
            parameters,
            self.INPUT_POINT,
            context
        )

        # Get input line vector layer
        line_vector_layer = self.parameterAsVectorLayer(
            parameters,
            self.INPUT_LINE,
            context
        )

        # Create output raster with identical grid dimensions
        output_road_path = self.parameterAsOutputLayer(
            parameters, self.OUTPUT_ROAD, context
        )

        # Create output raster with identical grid dimensions
        output_grid_path = self.parameterAsOutputLayer(
            parameters, self.OUTPUT_GRID, context
        )

        if not (output_road_path and output_grid_path):
            dataset = None
            raise QgsProcessingException(
                "Could not determine the output file path."
            )
        driver = gdal.GetDriverByName("GTiff")

        out_road_dataset = driver.Create(
            output_road_path,
            cols,
            rows,
            1,
            gdal.GDT_Float64
        )

        out_grid_dataset = driver.Create(
            output_grid_path,
            cols,
            rows,
            1,
            gdal.GDT_Float64
        )

        if (out_road_dataset is None) and (out_grid_dataset is None):
            raise QgsProcessingException("Could not create output raster.")

        out_road_dataset.SetGeoTransform(transform)
        out_road_dataset.SetProjection(projection)

        out_grid_dataset.SetGeoTransform(transform)
        out_grid_dataset.SetProjection(projection)



        road_band = out_road_dataset.GetRasterBand(1)
        road_band.SetNoDataValue(np.nan)
        road_band.Fill(np.nan)

        grid_band = out_grid_dataset.GetRasterBand(1)
        grid_band.SetNoDataValue(np.nan)
        grid_band.Fill(np.nan)

        if feedback.isCanceled():
            out_road_dataset = None
            out_grid_dataset = None
            raise QgsProcessingException("Processing was canceled.")




        # # Read the road file as a geodataframe
        # line_source = line_vector_layer.source()
        # point_source = point_vector_layer.source()

        line_layer_full_name = line_vector_layer.source()
        point_layer_full_name = point_vector_layer.source()

        if "|layername=" in line_layer_full_name:
            line_vector_path, line_layer_name = line_layer_full_name.split("|layername=", 1)
        else:
            line_vector_path = line_layer_full_name
            line_layer_name = None

        if "|layername=" in point_layer_full_name:
            point_vector_path, point_layer_name = point_layer_full_name.split("|layername=", 1)
        else:
            point_vector_path = point_layer_full_name
            point_layer_name = None


        feedback.pushInfo(
            f"line_source: {line_vector_path} point_source: {point_vector_path} crs: {crs}"
        )

        process_result = AlgorithmRoadDistance.get_road_area_dist(line_vector_path, point_vector_path, (rows, cols), crs.authid(), transform, feedback)
        road_band.WriteArray(process_result[0])
        grid_band.WriteArray(process_result[1])
 
        road_metadata = {
            "band_count": 1,
            "data_type": "Float64",
            "descriptions":"Distance from source along road",
            "name": "road_distance", 
            "nodata_value": {np.nan},
        }
        grid_metadata = {
            "band_count": 1,
            "data_type": "Float64",
            "descriptions":"Distance from source along road for the entire grid",
            "name": "grid_road_distance", 
            "nodata_value": {np.nan},
        }

        out_road_dataset.SetMetadata(road_metadata)
        out_grid_dataset.SetMetadata(grid_metadata)
        

        # Flush and close the output before QGIS loads it.
        road_band.FlushCache()
        out_road_dataset.FlushCache()
        grid_band.FlushCache()
        out_grid_dataset.FlushCache()

        out_road_dataset = None
        out_grid_dataset = None
      

        feedback.pushInfo(
            f"Output saved: {output_road_path}"
        )
        feedback.pushInfo("Output data type: Float")
        feedback.pushInfo("Output band count: 1")
        feedback.pushInfo(f"NoData value: {np.nan}")

        return {
            self.OUTPUT_ROAD: output_road_path,
            self.OUTPUT_GRID: output_grid_path
        }

    def createInstance(self):
        return self.__class__()

    def icon(self):
        icon_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "icons",
            "road.png"
        )
        return QIcon(icon_path)
