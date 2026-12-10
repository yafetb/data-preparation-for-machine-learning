"""
***************************************************************************
 Data Preparation for Machine Learning
                                 
 Accessibility Processing Form

 Compiles required information for calculating accessibility.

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
from qgis.PyQt.QtGui import QIcon

import processing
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



class AccessibilityProcessing(QgsProcessingAlgorithm):

    INPUT_FEATURE = "INPUT_FEATURE"
    INPUT_RASTER = "INPUT_RASTER"

    OUTPUT = "OUTPUT"
    NAME = "Output Accessibility GeoTIF"

    NODATA = -9999

    def name(self) -> str:
        return "accessibility"

    def displayName(self) -> str:
        return "Accessibility"


    def group(self) -> str:
        return "Data Preparation for Machine Learning"

    def groupId(self) -> str:
        return "ml_data_prep"
    

    def shortHelpString(self) -> str:
        return (
            "<p><b>Note: All input layers must be in the same unit(meters) and projected coordinate system.</b></p>"
            "<h3>Accessibility Calculation</h3>"
            "<p>Accessibility within an area of interest is influenced by terrain topography. On flat terrain, where there are no significant elevation differences or obstacles, accessibility is primarily determined by the straight-line distance to the nearest road. However, when elevation differences are present, an access road may need to follow a longer, winding route to reach a destination while maintaining an acceptable gradient. By specifying a maximum allowable gradient, the additional road distance required to reach each destination can be estimated. The number of iterations conceptually represents the number of adjustments or optimal turns considered when identifying a suitable access route for each destination.</p>"
            "<h2>Parameters</h2>"
            "<li><b>Input Feature Layer (Road): </b> Road network provided in vector format, used as the starting point for accessibility calculations.</li><br>"
            "<li><b>Input Raster Layer (DEM): </b> Digital Elevation Model (DEM) of the project area, provided in raster format (e.g., GeoTIFF).</li><br>"
            "<li><b>Gradient: </b> Maximum allowable gradient for an access road. The default value is 8%, meaning that a road can climb a maximum of 1 meter vertically for every 12.5 meters of horizontal distance. This threshold can be adjusted depending on the intended purpose and vehicle requirements.</li><br>"
            "<li><b>Iterations: </b> Number of times the calculation is repeated to refine the accessibility results. In each iteration, results are divided into acceptable and unacceptable areas using a threshold defined by the quantile parameter. Areas below the threshold are retained, while the remaining areas are processed in subsequent iterations. The results from all iterations are eventually combined.</li><br>"
            "<li><b>Quantiles: </b> Threshold value used to divide the results of each iteration into acceptable and unacceptable areas. Areas exceeding the threshold are excluded from the current iteration and considered for further processing. As the number of iterations increases, progressively lower quantile thresholds can be applied to refine the results.</li><br>"
            "<li><b>Samples: </b> Number of sample points used to extract the elevation profile along a straight line connecting the source road location and a destination. These samples are used to evaluate elevation changes and determine whether the maximum allowable gradient is exceeded.</li><br>"
            "<li><b>Output GeoTIFF: </b> Output raster containing the calculated accessibility values for the project area.</li><br>"
                
        )
  

    def initAlgorithm(
        self, config: Optional[dict[str, Any]] = None
    ):
        self.addParameter(
            QgsProcessingParameterFeatureSource(
                self.INPUT_FEATURE,
                "Input Feature Layer (Road)",
            )
        )

        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.INPUT_RASTER,
                "Input Raster Layer (DEM)",
            )
        )

        self.addParameter(
            QgsProcessingParameterNumber(
                "GRADIENT",
                "Gradient: Access road gradient (< 1.0 ususally around 0.08)",
                type=QgsProcessingParameterNumber.Double,
                minValue=0.01,
                maxValue=1.0,
                defaultValue=0.08,
                optional=False
            )
        )

        
        self.addParameter(
            QgsProcessingParameterNumber(
                "ITERATIONS",
                "Iterations: Number of iterations",
                type=QgsProcessingParameterNumber.Integer,
                minValue=1,
                maxValue=100,
                defaultValue=3,
                optional=False
            )
        )

        self.addParameter(
            QgsProcessingParameterNumber(
                "QUANTILES",
                "Quantiles: Portion of nearest data in quantiles to preserve before the next iteration (0.1 - 0.5)",
                type=QgsProcessingParameterNumber.Double,
                minValue=0.1,
                maxValue=0.5,
                defaultValue=0.3,
                optional=False
            )
        )

        self.addParameter(
            QgsProcessingParameterNumber(
                "SAMPLES",
                "Samples: Number of samples used to get the vertical profile between source and destination",
                type=QgsProcessingParameterNumber.Integer,
                minValue=10,               
                defaultValue=10,
                optional=False
            )
        )


        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT,
                self.NAME,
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
            parameters, self.INPUT_FEATURE, context
        )
        raster = self.parameterAsRasterLayer(
            parameters, self.INPUT_RASTER, context
        )
        gradient = self.parameterAsDouble(
            parameters, "GRADIENT", context
        )
        iterations = self.parameterAsInt(
            parameters, "ITERATIONS", context
        )
        samples = self.parameterAsInt(
            parameters, "SAMPLES", context
        )
        quantiles = self.parameterAsDouble(
            parameters, "QUANTILES", context
        )

        if feature is None:
            raise QgsProcessingException(
                self.invalidSourceError(parameters, self.INPUT_FEATURE)
            )

        if raster is None:
            raise QgsProcessingException(
                self.invalidSourceError(parameters, self.INPUT_RASTER)
            )



     
        # Mode 1: Use reference raster
        raster_path = raster.source()
        src = gdal.Open(raster_path)
        dem_data = src.ReadAsArray()
    
        rows =  src.RasterYSize # reference_raster.height()
        cols =  src.RasterXSize # reference_raster.width()
        extent = raster.extent()
        crs = raster.crs()

        pixel_width = extent.width() / cols
        pixel_height = extent.height() / rows
    
        # Get geotransform
        transform = src.GetGeoTransform()
        # Get projection
        projection = src.GetProjection()
        src = None


        # feedback.pushInfo(str(dem_data.shape))  

        # feedback.pushInfo(
        #     f"Input val: {cols} x {rows}, Pixel size: {pixel_width} x {pixel_height}, CRS: {crs.authid()}"
        # )

        # Get input vector layer
        vector_layer = self.parameterAsVectorLayer(
            parameters,
            self.INPUT_FEATURE,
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
            gdal.GDT_Float64
        )

        if out_dataset is None:
            raise QgsProcessingException("Could not create output raster.")

        out_dataset.SetGeoTransform(transform)
        out_dataset.SetProjection(projection)

        band = out_dataset.GetRasterBand(1)
        band.SetNoDataValue(np.nan)
        band.Fill(np.nan)

        if feedback.isCanceled():
            out_dataset = None
            raise QgsProcessingException("Processing was canceled.")

        layer_full_name = vector_layer.source()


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
        burned = band.ReadAsArray() 
       

        accessebility = AlgorithmAccessebility.accessebility_algthm(burned, dem_data, (rows, cols), (pixel_width, pixel_height), gradient, iterations, samples, quantiles, feedback)

        #arr = AlgorithmDistanceNearest.distance_from_feature(arr, (rows, cols), (pixel_width, pixel_height), feedback)
  

        band.WriteArray(accessebility)
        band.SetNoDataValue(-9999)
        band.SetDescription(
            f"Edited band {1}"
        )



        # getting file names for metadata only
        feature_layer = self.parameterAsVectorLayer(
            parameters, "INPUT_FEATURE", context
        )

        raster_layer = self.parameterAsRasterLayer(
            parameters, "INPUT_RASTER", context
        )

        metadata = {
            "band_count": 1,
            "data_type": "Int32",
            "nodata_value": -9999,
            "Input_feature": feature_layer.name() if feature_layer else "Unknown",
            "Input_raster": raster_layer.name() if raster_layer else "Unknown",
            "Gradient": gradient,
            "Iterations": iterations,
            "Quantiles": quantiles,
            "Samples": samples,
            "name":"Accessibility"            
        }

        out_dataset.SetMetadataItem("metadata", str(metadata))

        # Flush and close the output before QGIS loads it.
        band.FlushCache()
        out_dataset.FlushCache()

        vector_ds = None
        out_dataset = None
      

        feedback.pushInfo(
            f"Output saved: {output_path}"
        )
        feedback.pushInfo("Output data type: Int32")
        feedback.pushInfo("Output band count: 4")
        feedback.pushInfo(f"NoData value: -9999")

        return {
            self.OUTPUT: output_path
        }

    def createInstance(self):
        return self.__class__()


    def icon(self):
        icon_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "icons",
            "accessibility.png"
        )
        return QIcon(icon_path)