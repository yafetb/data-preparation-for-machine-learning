"""
***************************************************************************
 Data Preparation for Machine Learning
                                 
 Accessibility Algorithm

 Algorithim to calculate the additional road distance required to compensate
 gradient.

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
import time
from qgis.core import (
    QgsProcessingFeedback
)
class AlgorithmAccessebility:
    # progress
    start_= 0
    start_cpu = time.process_time()
    process_feedback: QgsProcessingFeedback
  
    @staticmethod
    def raster_feat_index( burned: np.array) -> np.array:
        cond = (burned == 1)
        cond_index = np.argwhere(cond)
        AlgorithmAccessebility.process_feedback.setProgressText("Process: raster_feat_index")
        return cond_index

    @staticmethod
    def get_nearest_line(cond_index: np.array, shape, feedback_range) -> np.array:
    # assign coordinate of nearest line feature for each pixel
        nearest_index = np.full((shape[0], shape[1], 2), fill_value=-9999, dtype=np.int32)
    
        for r in range(shape[0]):
            AlgorithmAccessebility.process_feedback.setProgress(AlgorithmAccessebility.start_ + int((r / shape[0]) * feedback_range))
            for c in range(shape[1]):
                diff = [r, c] - cond_index
                adiff = np.abs(diff)           
                sumdiff = np.hypot(adiff[:, 0], adiff[:, 1])
                min_index = sumdiff.argmin()
                nearest_index[r, c] = cond_index[min_index]  
        AlgorithmAccessebility.process_feedback.setProgressText("Process: get_nearest_line ")
        AlgorithmAccessebility.start_ += feedback_range
        return nearest_index
    
    @staticmethod
    def distance_from_feature(burned: np.array, shape, resln, feedback: QgsProcessingFeedback, feedback_range) -> np.array:
    # distance from nearest line - road or river
        cond_index = AlgorithmAccessebility.raster_feat_index(burned)
    
        nearest_index = AlgorithmAccessebility.get_nearest_line(cond_index, shape, feedback_range)
      
        data_dist = np.full((shape[0], shape[1]), fill_value=-9999, dtype=np.int32)
        for r in range(shape[0]):
            for c in range(shape[1]):
                r_intv = (r - nearest_index[r, c, 0]) * resln[1]
                c_intv = (c - nearest_index[r, c, 1]) * resln[0]
                dist = np.sqrt(r_intv**2 + c_intv**2)
                #elev_diff = np.abs(data[r, c] - data[nearest_index[r, c, 0], nearest_index[r, c, 1]])/0.08
                data_dist[r, c] = dist 
        AlgorithmAccessebility.process_feedback.setProgressText("Process: distance_from_feature")
        return data_dist

    @staticmethod 
    def extra_gradient_length(dem_data, steps_array, gradient_threshold):
        # the difference from every step added and devided by 0.08, gradient of the road, to get the extra length of the road
        stepsval = [dem_data[r, c] for r, c in zip(steps_array[:, 0], steps_array[:, 1])]
        tot_gradient = np.sum(np.abs(np.diff(stepsval)))
        extra_road = tot_gradient/gradient_threshold     
        return extra_road

    @staticmethod
    def get_extra_road(dem_data, data_dist, skip_data, nearest_index, shape, points, gradient_threshold, feedback_range):
        # data - proginal DEM 
        # data_dist - distance from threshold(for the first time - from the road)
        # skip_data - area where the analysis should be skipped- value 0 and 1
        # nearest_index - indexes (row, column) of line feature or threashold value 
        # shape - dimension of data in row and column
        # points - number of points considered to get section along a striaght line
        
        data_extra_road = np.full((shape[0], shape[1]), fill_value=-9999, dtype=np.int32)
        if skip_data is not None:
            data_extra_road = data_extra_road * skip_data 
        for r in range(shape[0]):
            AlgorithmAccessebility.process_feedback.setProgress(AlgorithmAccessebility.start_ + int((r / shape[0]) * feedback_range))
            for c in range(shape[1]):
                if data_extra_road[r, c] == -9999:
                    rc_diff = (r, c) - nearest_index[r, c]   # difference with coordinate with the nearest line
                    steps = []
                    for i in range(points + 1):
                        row = int(r - i* (rc_diff[0]/points))
                        column = int(c - i * (rc_diff[1]/points))            
                        step = [row, column]            
                        steps.append(step)
                    extra_road = AlgorithmAccessebility.extra_gradient_length(dem_data, np.array(steps), gradient_threshold)
                    data_extra_road[r, c] = data_dist[r, c] + extra_road
        AlgorithmAccessebility.process_feedback.setProgressText("Process: get_extra_road")
        AlgorithmAccessebility.start_ += feedback_range
        return data_extra_road

    @staticmethod
    def get_data_ref(filtered_extra, shape, feedback_range):
        # it will return a raster with 3 values from the filtered_extra, 0 - accessible, 1 - first reference point (border pixels), 
        # 2 - not accessible ( this part will be re-run in the next iteration to get the next reference point)
        data_first_ref = np.full((shape[0], shape[1]), fill_value=-9999, dtype=np.int32)
        for r in range(shape[0]):
            AlgorithmAccessebility.process_feedback.setProgress(AlgorithmAccessebility.start_ +  int((r / shape[0]) * feedback_range/2))
            include = True
            preveous_val = -9999
            for c in range(shape[1]):
                if c == 0:
                    include = False
                    preveous_val = -9999
                    
                if include:
                    data_first_ref[r, c] = 0
                else:
                    data_first_ref[r, c] = 2
                    
                if (filtered_extra[r, c] != -9999) & (preveous_val == -9999):
                    data_first_ref[r, c] = 1 
                    preveous_val = filtered_extra[r, c]
                    include = True
        
                if (preveous_val != -9999) & (filtered_extra[r, c] == -9999):
                    data_first_ref[r, c-1] = 1 
                    preveous_val = -9999
                    include = False
                # else:
                #     data_first_ref[r, c] = 2
        
        
        for c in range(shape[1]):
            AlgorithmAccessebility.process_feedback.setProgress(AlgorithmAccessebility.start_ + feedback_range/2+ int((c / shape[1]) * feedback_range/2))
            include = True
            preveous_val = -9999
            for r in range(shape[0]):
                if r == 0:
                    include = False
                    preveous_val = -9999
                    
                if include:
                    data_first_ref[r, c] = 0
                else:
                    data_first_ref[r, c] = 2
                    
                if (filtered_extra[r, c] != -9999) & (preveous_val == -9999):
                    data_first_ref[r, c] = 1
                    preveous_val = filtered_extra[r, c]
                    include = True
                if (preveous_val != -9999) & (filtered_extra[r, c] == -9999):
                    data_first_ref[r-1, c] = 1
                    preveous_val = -9999
                    include = False
        AlgorithmAccessebility.start_  += feedback_range
        AlgorithmAccessebility.process_feedback.setProgressText("Process: get_data_ref")          
        return data_first_ref
    
    @staticmethod
    def get_filtered_extra(data_extra_road, quantile):
        # filter based on quantiles of values of extra road length, to remove above threshold values, which are not considered as accessible
        threashold = np.quantile(data_extra_road[data_extra_road > 0], quantile)
        filtered_extra = data_extra_road.copy()
        filtered_extra[filtered_extra > threashold] = -9999
        AlgorithmAccessebility.process_feedback.setProgressText("Process: get_filtered_extra")   
        return filtered_extra
  
    @staticmethod
    def get_ref(data_first_ref):
        cond_first_ref = (data_first_ref == 1)
        data_first_ref_index = np.argwhere(cond_first_ref)
        AlgorithmAccessebility.process_feedback.setProgressText("Process: get_ref ")   
        return data_first_ref_index
   
    @staticmethod
    def get_skip_data(data_first_ref):
        skip_data = data_first_ref.copy()
        skip_data[skip_data != 0] = 1
        AlgorithmAccessebility.process_feedback.setProgressText("Process: get_skip_data ")
        return skip_data
   
    @staticmethod
    def data_dist_ref(data_first_ref_index, shape, feedback_range):
        # assign coordinate of nearest line feature for each pixel
        data_dist_first_ref = np.full((shape[0], shape[1], 2), fill_value=-9999, dtype=np.int32)
        
        for r in range(shape[0]):
            AlgorithmAccessebility.process_feedback.setProgress(AlgorithmAccessebility.start_ + int((r / shape[0]) * feedback_range))
            for c in range(shape[1]):
                diff = [r, c] - data_first_ref_index
                adiff = np.abs(diff)
                sumdiff = np.hypot(adiff[:, 0], adiff[:, 1])
                min_index = sumdiff.argmin()
                data_dist_first_ref[r, c] = data_first_ref_index[min_index]  
        AlgorithmAccessebility.process_feedback.setProgressText("Process: data_dist_ref ")
        AlgorithmAccessebility.start_ += feedback_range
        return data_dist_first_ref

    @staticmethod
    def merge_raster_iterations(data_list):
        # merge the results of all iterations, to get the final accessibility raster
        top_layer = data_list[-1].copy()
        cond = (top_layer == 0)
        for acc in reversed(data_list[0: -1]):
            top_layer[cond] = acc[cond]
            cond = (top_layer == 0)
        AlgorithmAccessebility.process_feedback.setProgressText("Process: Merging raster iterations results")   
        return top_layer

    @staticmethod
    def accessebility_algthm(burned: np.array, dem_data: np.array, shape, resln, gradient, iterations, samples, quantiles, feedback: QgsProcessingFeedback) -> np.array:
    # distance from nearest line - road or river
        # assigne progress time allocation
        # time allocation for the following block
        time_allocation = 100/iterations
        AlgorithmAccessebility.start_ = 0
        AlgorithmAccessebility.process_feedback = feedback
        #AlgorithmAccessebility.process_feedback.setProgressText("accessebility_algthm "+ " : " + str(time.process_time()))
        AlgorithmAccessebility.process_feedback.setProgressText("Accessebility analysis started")
        AlgorithmAccessebility.process_feedback.setProgressText("\nAccessebility Iteration 1 of "+ str(iterations))
        data_air_dist = AlgorithmAccessebility.distance_from_feature(burned, shape, resln, feedback, time_allocation*0.35)
        cond_index = AlgorithmAccessebility.raster_feat_index(burned)
        nearest_index = AlgorithmAccessebility.get_nearest_line(cond_index, shape, time_allocation*0.35)
        data_extra_road = AlgorithmAccessebility.get_extra_road(dem_data, data_air_dist, None, nearest_index, shape, samples, gradient, time_allocation*0.3)

        last_data = data_extra_road.copy()
        data_list=[]
        data_list.append(last_data)
        for i in range(iterations-1):
            AlgorithmAccessebility.process_feedback.setProgressText("\nAccessebility Iteration " + str(i + 2) + " of " + str(iterations))
            filtered_extra = AlgorithmAccessebility.get_filtered_extra(last_data, quantiles)
            data_first_ref = AlgorithmAccessebility.get_data_ref(filtered_extra, shape, time_allocation*0.05)      

            data_first_ref_index = AlgorithmAccessebility.get_ref(data_first_ref)
            skip_data = AlgorithmAccessebility.get_skip_data(data_first_ref)
            data_dist_first_ref = AlgorithmAccessebility.data_dist_ref(data_first_ref_index, shape, time_allocation*0.65)
            last_data = AlgorithmAccessebility.get_extra_road(dem_data, data_extra_road, skip_data, data_dist_first_ref, shape, samples, gradient, time_allocation*0.29)
            data_list.append(last_data) 

        return AlgorithmAccessebility.merge_raster_iterations(data_list)

    