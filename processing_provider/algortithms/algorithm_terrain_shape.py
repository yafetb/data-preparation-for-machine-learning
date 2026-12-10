"""
***************************************************************************
 Data Preparation for Machine Learning
                                 
 Terrain Property Algorithm

 Algorithm to calculate terrain properties in defined scale and number of samples.

***************************************************************************
    begin                : 2026-12-10
    copyright            : (C) 2026
    author               : Yafet Birhanu
    email                : yafet.birhanu@gmail.com

    license              : GPL-2.0-or-later
    SPDX-License-Identifier: GPL-2.0-or-later
***************************************************************************
"""
import numpy as np
import math

from qgis.core import (
    QgsProcessingFeedback
)

class AlgorithmTerrainShape:
    @staticmethod
    def circle_points(resln: float, quant: int, scale: float):
        """
        quant: number of points on a circle
        scale: radius of the circle in units like meter
        returns array: array of coordinates of the points on the circle interms of row and column
        """
        factor = scale/resln
        temp_coor = []
        quant_factor = 360/quant
        for d in range(quant):
            d= d*quant_factor
            sine_val = math.sin(math.radians(d)) 
            cos_val = math.cos(math.radians(d))
            row = np.array([sine_val, cos_val])
            temp_coor.append(row)     
        coor = np.array(temp_coor) * factor
        return coor.astype(np.int64)
    
    @staticmethod
    def valid_coor(coor_val: np.array, shape: tuple) -> np.array:
        """ Removes negative values and coordinates outside the extent of the raster
            coor_val: points on the circle coordinates from a cell as a center
            shape: number of rows and columns        
        """
        row_mask = (coor_val[:, 0] >= 0) & (coor_val[:, 1] >= 0) \
        & (coor_val[:, 0] < shape[0]) & (coor_val[:, 1] < shape[1])
        
        return coor_val[row_mask]


    @staticmethod
    def get_azimuth(val:np.array, quant:int):
        if len(val) != quant:
            return -9999
        indices = np.where(val == val.min())
        lowest = np.mean(indices)
        azimuth = 360 * (lowest/quant)
        return int(azimuth)
        
    @staticmethod
    def prep_topo_data(data: np.array, resln: float, points:int, scale:float, feedback: QgsProcessingFeedback):
        data_std = data.copy()
        data_mean_diff = data.copy()
        data_azimuth = data.copy()
        shape = data.shape
        
        coor = AlgorithmTerrainShape.circle_points(resln, points, scale)
        for r in range(data.shape[0]):
            feedback.setProgress(
                    int(r / data.shape[0] * 100)
            )
            for c in range(data.shape[1]):
                trf_coor = coor + [r, c]
                trf_coor = AlgorithmTerrainShape.valid_coor(trf_coor, shape)
                val = data[trf_coor[:, 0], trf_coor[:, 1]]
                
                data_mean_diff[r, c] = data[r, c] - val.mean()
                data_std[r, c] = val.std()
                data_azimuth[r, c] = AlgorithmTerrainShape.get_azimuth(val, points)
                
        return [data_mean_diff, data_std, data_azimuth]



