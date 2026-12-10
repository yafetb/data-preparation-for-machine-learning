"""
***************************************************************************
 Data Preparation for Machine Learning
                                 
 Proximity Algorithm

 Algorithm to calculate proximity distances from features.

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
from qgis.core import (
    QgsProcessingFeedback
)
class AlgorithmDistanceNearest:
    @staticmethod
    def raster_feat_index(burned: np.array) -> np.array:
        cond = (burned == 1)
        cond_index = np.argwhere(cond)
        return cond_index

    @staticmethod
    def get_nearest_line(cond_index: np.array, shape, feedback: QgsProcessingFeedback) -> np.array:
    # assign coordinate of nearest line feature for each pixel
        nearest_index = np.zeros((shape[0], shape[1], 2))
        
        for r in range(shape[0]):
            feedback.setProgress(int((r / shape[0]) * 100/2))
            for c in range(shape[1]):
                diff = [r, c] - cond_index
                adiff = np.abs(diff)           
                sumdiff = np.hypot(adiff[:, 0], adiff[:, 1])
                min_index = sumdiff.argmin()
                nearest_index[r, c] = cond_index[min_index]  
        return nearest_index
    
    @staticmethod
    def distance_from_feature(burned: np.array, shape, resln, feedback: QgsProcessingFeedback) -> np.array:
    # distance from nearest line - road or river
        cond_index = AlgorithmDistanceNearest.raster_feat_index(burned)
        nearest_index = AlgorithmDistanceNearest.get_nearest_line(cond_index, shape, feedback)
        data_dist = np.zeros((shape[0], shape[1]))
        for r in range(shape[0]):
            feedback.setProgress(
                int(50 + (r / shape[0]) * 100/2)
            )
            for c in range(shape[1]):
                r_intv = (r - nearest_index[r, c, 0]) * resln[1]
                c_intv = (c - nearest_index[r, c, 1]) * resln[0]
                dist = np.sqrt(r_intv**2 + c_intv**2)
                #elev_diff = np.abs(data[r, c] - data[nearest_index[r, c, 0], nearest_index[r, c, 1]])/0.08
                data_dist[r, c] = dist 
        return data_dist