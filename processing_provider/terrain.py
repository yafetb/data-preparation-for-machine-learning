"""
***************************************************************************
 Data Preparation for Machine Learning
                                 
 Terrain Property Processing Form

 Compiles required information for calculating terrain properties.

***************************************************************************
    begin                : 2026-12-10
    copyright            : (C) 2026
    author               : Yafet Birhanu
    email                : yafet.birhanu@gmail.com

    license              : GPL-2.0-or-later
    SPDX-License-Identifier: GPL-2.0-or-later
***************************************************************************
"""
import os
from typing import Any, Optional

import numpy as np
from osgeo import gdal
from qgis.PyQt.QtGui import QIcon

import processing
from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingFeedback,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterNumber,
)

from .algortithms.algorithm_terrain_shape import AlgorithmTerrainShape

class TerrainProcessing(QgsProcessingAlgorithm):

    INPUT = "INPUT"
    OUTPUT_ED = "OUTPUT_ED"
    OUTPUT_SD = "OUTPUT_SD"
    OUTPUT_AZ = "OUTPUT_AZ"

    NODATA = -9999

    def name(self) -> str:
        return "terrain"

    def displayName(self) -> str:
        return "Terrain Property"

    def group(self) -> str:
        return "Data Preparation for Machine Learning"

    def groupId(self) -> str:
        return "ml_data_prep"

    def shortHelpString(self) -> str:
        return (
                "<p><b>Note: All input layers must be in the same unit(meters) and projected coordinate system.</b></p>"
                "<h3>Terrain Property Calculation</h3>"
                "<p>This is a type of neighbourhood analysis that calculates the relationship between a specific grid cell and its surroundings using configurable parameters. A defined number of sample points, located at a specified distance from each grid cell, are used to calculate descriptive statistics of the surrounding terrain.</p>"
                "<h2>Parameters</h2>"
                "<li><b>Input Raster (DEM): </b> Digital Elevation Model used as the input for terrain property calculations.</li><br>"
                "<li><b>Sample Size: </b> Number of sample points considered at a specified distance from each grid cell.</li><br>"
                "<li><b>Scale: </b> Distance from each grid cell at which neighbouring sample points are considered for the calculation.</li><br>"
                "<li><b>Output Elevation Difference: </b> Difference between the elevation of each raster grid cell and the average elevation of the sample points located at the specified distance. Useful for identifying whether a location is relatively elevated or lies in a depression.</li><br>"
                "<li><b>Output Standard Deviation: </b> Standard deviation of the elevations of the sample points located at the specified distance. Useful for assessing terrain variability and identifying rugged areas.</li><br>"
                "<li><b>Output Slope Azimuth: </b> Direction of the steepest terrain gradient. Useful for identifying the aspect or orientation of the slope.</li><br>"
                )
  

    def initAlgorithm(
        self, config: Optional[dict[str, Any]] = None
    ):
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.INPUT,
                "Input Raster (DEM)",
            )
        )

        self.addParameter(
        QgsProcessingParameterNumber(
            "SAMPLE_SIZE",
            "Sample Size",
            type=QgsProcessingParameterNumber.Integer,
            defaultValue=12,
            minValue=1,
            )
        )

        self.addParameter(
            QgsProcessingParameterNumber(
                "SCALE",
                "Scale",
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=100,
                minValue=1,
            )
        )


        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT_ED,
                "Output Elevation Difference",
            )
        )

        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT_SD,
                "Output Standard Deviation",
            )
        )

        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.OUTPUT_AZ,
                "Output Slope Azimuth",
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
        raster = self.parameterAsRasterLayer(
            parameters, self.INPUT, context
        )

        if raster is None or not raster.isValid():
            raise QgsProcessingException(
                self.invalidSourceError(parameters, self.INPUT)
            )

        dataset = gdal.Open(raster.source())

        if dataset is None:
            raise QgsProcessingException(
                "GDAL could not open the input raster."
            )

        if dataset.RasterCount < 1:
            dataset = None
            raise QgsProcessingException(
                "The input raster has no bands."
            )

        resln = (raster.rasterUnitsPerPixelX() + raster.rasterUnitsPerPixelY()) / 2
        source_band = dataset.GetRasterBand(1)

        feedback.pushInfo(
            f"Input size: {dataset.RasterXSize} x "
            f"{dataset.RasterYSize}"
        )
        feedback.pushInfo(
            f"Input bands: {dataset.RasterCount}"
        )
        feedback.pushInfo(
            f"Input data type: "
            f"{gdal.GetDataTypeName(source_band.DataType)}"
        )

        # ---------------------------------------------
        # 2. Read source band into NumPy
        # ---------------------------------------------
        source_array = raster.as_numpy()[0]

        if np.ma.isMaskedArray(source_array):
            mask = np.ma.getmaskarray(source_array)
            values = np.asarray(
                source_array.data, dtype=np.float64
            )
        else:
            values = np.asarray(
                source_array, dtype=np.float64
            )
            mask = np.zeros(values.shape, dtype=bool)

        # Also exclude non-finite values.
        mask = mask | ~np.isfinite(values)

        # ---------------------------------------------
        # 3. Prepare three edited bands
        # Replace these example calculations as needed.
        # ---------------------------------------------

        # array1 = values.copy()
        # array2 = values + 10
        # array3 = values * 2

        # arrays = [array1, array2, array3]      
        sample_size = self.parameterAsInt(
            parameters, "SAMPLE_SIZE", context
        )

        scale = self.parameterAsInt(
            parameters, "SCALE", context
        )

        feedback.pushInfo(f"Sample size: {sample_size}")
        feedback.pushInfo(f"Scale: {scale}")

        arrays = AlgorithmTerrainShape.prep_topo_data(values, resln, sample_size, scale, feedback)

        # ---------------------------------------------
        # 4. Validate and convert to Int32
        # ---------------------------------------------
        nodata = self.NODATA
        int32_info = np.iinfo(np.int32)

        output_arrays = []

        for index, arr in enumerate(arrays, start=1):
            valid_values = arr[~mask]

            if not np.all(np.isfinite(valid_values)):
                dataset = None
                raise QgsProcessingException(
                    f"Band {index} contains non-finite values."
                )

            # Round before converting to integer.
            rounded = np.rint(valid_values)

            if np.any(rounded < int32_info.min) or np.any(
                rounded > int32_info.max
            ):
                dataset = None
                raise QgsProcessingException(
                    f"Band {index} exceeds the Int32 range."
                )

            # if np.any(rounded == nodata):
            #     dataset = None
            #     raise QgsProcessingException(
            #         f"Band {index} contains -9999 as a valid "
            #         "value, which conflicts with the NoData value."
            #     )

            output_array = np.full(
                arr.shape, nodata, dtype=np.int32
            )

            output_array[~mask] = rounded.astype(np.int32)
            output_arrays.append(output_array)

        # ---------------------------------------------
        # 5. Create output GeoTIFF
        # ---------------------------------------------
        output_path_ed = self.parameterAsOutputLayer(
            parameters, self.OUTPUT_ED, context
        )
        output_path_sd = self.parameterAsOutputLayer(
            parameters, self.OUTPUT_SD, context
        )
        output_path_az = self.parameterAsOutputLayer(
            parameters, self.OUTPUT_AZ, context
        )

        if not output_path_ed or not output_path_sd or not output_path_az:
            dataset = None
            raise QgsProcessingException(
                "Could not determine the output file path."
            )

        driver = gdal.GetDriverByName("GTiff")

        out_dataset_ed = driver.Create(
            output_path_ed,
            dataset.RasterXSize,
            dataset.RasterYSize,
            1,
            gdal.GDT_Int32,
            options=["COMPRESS=LZW"],
        )
        out_dataset_sd = driver.Create(
            output_path_sd,
            dataset.RasterXSize,
            dataset.RasterYSize,
            1,
            gdal.GDT_Int32,
            options=["COMPRESS=LZW"],
        )
        out_dataset_az = driver.Create(
            output_path_az,
            dataset.RasterXSize,
            dataset.RasterYSize,
            1,
            gdal.GDT_Int32,
            options=["COMPRESS=LZW"],
        )

        if out_dataset_ed is None or out_dataset_sd is None or out_dataset_az is None:
            dataset = None
            raise QgsProcessingException(
                f"Could not create output: {output_path_ed}, {output_path_sd}, {output_path_az}"
            )

        # Preserve spatial metadata.
        out_dataset_ed.SetGeoTransform(
            dataset.GetGeoTransform()
        )
        out_dataset_ed.SetProjection(
            dataset.GetProjection()
        )
        out_dataset_sd.SetGeoTransform(
            dataset.GetGeoTransform()
        )
        out_dataset_sd.SetProjection(
            dataset.GetProjection()
        )
        out_dataset_az.SetGeoTransform(
            dataset.GetGeoTransform()
        )
        out_dataset_az.SetProjection(
            dataset.GetProjection()
        )

        # ---------------------------------------------
        # 6. Write the three bands and NoData metadata
        # ---------------------------------------------
        if feedback.isCanceled():
            out_dataset_ed = None
            out_dataset_sd = None
            out_dataset_az = None
            dataset = None
            raise QgsProcessingException(
                "Processing was canceled."
            )
        
        def output_dataset_generator(out_dataset_layer, np_array):
            out_band = out_dataset_layer.GetRasterBand(1)
            out_band.SetNoDataValue(nodata)
            out_band.WriteArray(np_array)
            out_band.SetDescription(
                f"Edited band 1"
            )
            out_band.FlushCache()
        output_dataset_generator(out_dataset_ed, output_arrays[0])
        output_dataset_generator(out_dataset_sd, output_arrays[1])
        output_dataset_generator(out_dataset_az, output_arrays[2])



        metadata = {
            "band_count": 1,
            "data_type": "Int32",
            "nodata": nodata,
            "scale": scale,
            "sample_size": sample_size,
        }
        metadata_ed = metadata.copy()
        metadata_ed["name"] = "elevation_difference"
        metadata_ed["descriptions"] = "Difference between the elevation of each raster grid cell and the average elevation of the sample points located at the specified distance."
        
        metadata_sd = metadata.copy()
        metadata_sd["name"] = "standard_deviation"
        metadata_sd["descriptions"] = "Standard deviation of the elevations of the sample points located at the specified distance."
        
        metadata_az = metadata.copy()  
        metadata_az["name"] = "slope_azimuth"
        metadata_az["descriptions"] = "Direction of the steepest terrain gradient."

        out_dataset_ed.SetMetadata(metadata_ed)
        out_dataset_sd.SetMetadata(metadata_sd)
        out_dataset_az.SetMetadata(metadata_az)

        out_dataset_ed.FlushCache()
        out_dataset_sd.FlushCache()
        out_dataset_az.FlushCache()
        out_dataset_ed, out_dataset_sd, out_dataset_az = None, None, None

        dataset = None


        feedback.pushInfo(str(metadata_ed))
        feedback.pushInfo(str(metadata_sd))
        feedback.pushInfo(str(metadata_az))


        return {
            self.OUTPUT_AZ: output_path_az,
            self.OUTPUT_ED: output_path_ed,
            self.OUTPUT_SD: output_path_sd
        }

    def createInstance(self):
        return self.__class__()

    def icon(self):
        icon_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "icons",
            "terrain.png"
        )
        return QIcon(icon_path)



# class RasterProcessingAlgorithm(QgsProcessingAlgorithm):
#     """
#     This is an example algorithm that takes a vector layer and
#     creates a new identical one.

#     It is meant to be used as an example of how to create your own
#     algorithms and explain methods and variables used to do it. An
#     algorithm like this will be available in all elements, and there
#     is not need for additional work.

#     All Processing algorithms should extend the QgsProcessingAlgorithm
#     class.
#     """

#     # Constants used to refer to parameters and outputs. They will be
#     # used when calling the algorithm from another algorithm, or when
#     # calling from the QGIS console.

#     INPUT = "INPUT"
#     OUTPUT = "OUTPUT"

#     def name(self) -> str:
#         """
#         Returns the algorithm name, used for identifying the algorithm. This
#         string should be fixed for the algorithm, and must not be localised.
#         The name should be unique within each provider. Names should contain
#         lowercase alphanumeric characters only and no spaces or other
#         formatting characters.
#         """
#         return "myscript_raster"

#     def displayName(self) -> str:
#         """
#         Returns the translated algorithm name, which should be used for any
#         user-visible display of the algorithm name.
#         """
#         return "Elevation Shape"

#     def group(self) -> str:
#         """
#         Returns the name of the group this algorithm belongs to. This string
#         should be localised.
#         """
#         return "Example raster scripts"

#     def groupId(self) -> str:
#         """
#         Returns the unique ID of the group this algorithm belongs to. This
#         string should be fixed for the algorithm, and must not be localised.
#         The group id should be unique within each provider. Group id should
#         contain lowercase alphanumeric characters only and no spaces or other
#         formatting characters.
#         """
#         return "examplescripts"

#     def shortHelpString(self) -> str:
#         """
#         Returns a localised short helper string for the algorithm. This string
#         should provide a basic description about what the algorithm does and the
#         parameters and outputs associated with it.
#         """
#         return "Example algorithm short description"

#     def initAlgorithm(self, config: Optional[dict[str, Any]] = None):
#         """
#         Here we define the inputs and output of the algorithm, along
#         with some other properties.
#         """

#         # We add the input vector features source. It can have any kind of
#         # geometry.
#         self.addParameter(
#             QgsProcessingParameterRasterLayer(
#                 self.INPUT,
#                 "Input Raster Layer",
#             )
#         )

#         # We add a raster destination in which to store our processed raster (this
#         # usually takes the form of a newly created raster layer when the
#         # algorithm is run in QGIS).
#         self.addParameter(
#             QgsProcessingParameterRasterDestination(self.OUTPUT, "Output Raster Layer")
#         )

#     def processAlgorithm(
#         self,
#         parameters: dict[str, Any],
#         context: QgsProcessingContext,
#         feedback: QgsProcessingFeedback,
#     ) -> dict[str, Any]:

#         # Resolve the input path or layer reference.
#         input_value = self.parameterAsString(
#             parameters, self.INPUT, context
#         )

#         raster = self.parameterAsRasterLayer(
#             parameters, self.INPUT, context
#         )

#         # Fallback: explicitly open the raster from its file path.
#         if raster is None or not raster.isValid():
#             raster = QgsRasterLayer(
#                 input_value, "input_raster"
#             )

#         if not raster.isValid():
#             raise QgsProcessingException(
#                 f"Cannot open input raster: {input_value}"
#             )

#         # Report raster metadata.
#         feedback.pushInfo(f"Source: {raster.source()}")
#         feedback.pushInfo(f"Raster Units per Pixel X: {raster.rasterUnitsPerPixelX()}")
#         feedback.pushInfo(f"Raster Units per Pixel Y: {raster.rasterUnitsPerPixelY()}")
#         feedback.pushInfo(f"CRS: {raster.crs().authid()}")
#         feedback.pushInfo(f"Width: {raster.width()} pixels")
#         feedback.pushInfo(f"Height: {raster.height()} pixels")
#         feedback.pushInfo(f"Bands: {raster.bandCount()}")
#         feedback.pushInfo(f"Extent: {raster.extent().toString()}")
#         raster_data = raster.as_numpy()[0]  # Load the raster data into a NumPy array for processing
#         few_raster_data = raster_data[:5, :5] 
#         few_raster_shape = raster_data.shape
#         feedback.pushInfo(f"Sample Raster Data (first 5x5 pixels):\n{few_raster_data}")
#         feedback.pushInfo(f"Raster Data Shape: {few_raster_shape}")
#         if feedback.isCanceled():
#             return {}

#         # Copy the raster using GDAL Translate.
#         result = processing.run(
#             "gdal:translate",
#             {
#                 "INPUT": raster.source(),
#                 "TARGET_CRS": None,
#                 "NODATA": None,
#                 "COPY_SUBDATASETS": False,
#                 "OPTIONS": "",
#                 "EXTRA": "",
#                 "DATA_TYPE": 0,
#                 "OUTPUT": parameters[self.OUTPUT],
#             },
#             context=context,
#             feedback=feedback,
#         )

#         return {
#             self.OUTPUT: result["OUTPUT"]
#         }

#     def createInstance(self):
#         return self.__class__()