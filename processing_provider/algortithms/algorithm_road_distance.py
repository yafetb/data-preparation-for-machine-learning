"""
***************************************************************************
 Data Preparation for Machine Learning
                                 
 Road Distance Algorithm

 Algorithm to calculate distances along road features.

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
import pandas as pd
import geopandas as gpd
import shapely
from shapely.geometry import Point

import time
from qgis.core import (
    QgsProcessingFeedback,
    QgsProcessingException,
)
class AlgorithmRoadDistance:
    # progress
    start_= 0
    start_cpu = time.process_time()
    process_feedback: QgsProcessingFeedback
  

    @staticmethod
    def get_road_data(source: str) -> pd.DataFrame:
        # Read the road file as a geodataframe
        line_gdf = gpd.read_file(source)
        
        return line_gdf

    # Creates node, breakes lines on crossing points
    @staticmethod
    def noded_feature(source: str) -> gpd.GeoDataFrame:
        gdf = gpd.read_file(source)
        gdf = AlgorithmRoadDistance.validate_vector(gdf, 'line')
        # Node all intersections
        noded = shapely.node(shapely.union_all(gdf.geometry))
        
        # Extract individual line segments
        segments = shapely.get_parts(noded)
        
        # Create GeoDataFrame
        noded_gdf = gpd.GeoDataFrame(
            geometry=list(segments),
            crs=gdf.crs
        ) # type: ignore
    
        return noded_gdf

    # takes linestrings and creates series of points
    @staticmethod
    def get_points_gdf(src_crs, coords, line_id: int):    
        points = shapely.points(coords)
        gdf_points = gpd.GeoDataFrame(
            {
                "line_id": line_id,
                "order": np.arange(1, len(points) + 1),
                "geometry": points,
            },
            crs=src_crs
        ) # type: ignore
        return gdf_points

    # Converts Linestring to point and also transforms points to row and col
    @staticmethod
    def get_tfm_coord(_noded_gdf, src_crs, out_transform):

        if _noded_gdf.crs != src_crs:
            _noded_gdf = _noded_gdf.to_crs(src_crs)

        if (_noded_gdf.geom_type != "Point").all():  
            coords_list = [
                np.array(geom.coords)
                for geom in _noded_gdf.geometry
                if geom is not None and not geom.is_empty
            ]
            point_gdfs = []
            for i in range(len(coords_list)):
                point_gdfs.append(AlgorithmRoadDistance.get_points_gdf(src_crs, coords_list[i], i))
        
            merged_gdf = gpd.GeoDataFrame(
                pd.concat(point_gdfs, ignore_index=True),
                crs=point_gdfs[0].crs
            ) # type: ignore
        else:
            merged_gdf = _noded_gdf
        '''
        ############################################################################
        ######## Transformation when there is rotation
        ##### This script is not tested yet, the transformation matrix should be checked.
        ##### There are two configuration for the transformation matrix
        ############################################################################
        # 1. Convert out_transform to a 3x3 numpy array
        # (Works if out_transform is an Affine object or a 9-element tuple)
        M = np.array(out_transform).reshape(3, 3)

        # 2. Invert the affine matrix
        M_inv = np.linalg.inv(M)

        # 3. Extract x and y coordinates and stack them with a row of 1s (homogeneous coordinates)
        x = merged_gdf.geometry.x.to_numpy()
        y = merged_gdf.geometry.y.to_numpy()
        coords = np.vstack([x, y, np.ones_like(x)])

        # 4. Apply the inverse transform
        pixel_coords = M_inv @ coords

        # 5. Extract col (index 0) and row (index 1) and floor to integer pixel indices
        merged_gdf["col"] = np.floor(pixel_coords[0]).astype(int)
        merged_gdf["row"] = np.floor(pixel_coords[1]).astype(int)

        # GDAL  (320807.0404692893, 30.5650223687851, 0.0, 1187884.5924707893, 0.0, -30.5650223687851)
        '''
        ############################################################################
        ######## Transformation when there is no rotation
        # Unpack the transform parameters

        a, b, c, d, e, f = out_transform

        # Subtract the top-left origin, divide by pixel size, and floor to int
        merged_gdf["row"] = np.floor((merged_gdf.geometry.y - d) / f).astype(int)
        merged_gdf["col"] = np.floor((merged_gdf.geometry.x - a) / b).astype(int)
      
        return merged_gdf

    # fill every grid a specific value - every grid will have a point value
    @staticmethod
    def explode_to_grid(_line_point_gdf):
        this_point_gdf = _line_point_gdf.copy()
        this_point_gdf.reset_index(drop = True, inplace = True)
        #this_point_gdf['order'] = this_point_gdf['order'].astype(np.float64)
        this_point_gdf['point_rank'] = 0
        line_point_list = this_point_gdf.line_id.unique()  # each unique line feature is identified
        #before = this_point_gdf[this_point_gdf['line_id'] == 0]
        lpl_size = len(line_point_list)
        for i in range(lpl_size):  # for every line
            one_line_point = this_point_gdf[this_point_gdf.line_id == line_point_list[i]]
            start_row, start_col = one_line_point.iloc[0, 3], one_line_point.iloc[0, 4]
            start_x, start_y = one_line_point.iloc[0, 2].x, one_line_point.iloc[0, 2].y
            order_id = one_line_point.iloc[0, 1]
    
            for j in range(1, len(one_line_point)): # for every point compared to preveous point
                next_order_id = one_line_point.iloc[j, 1]
                end_row, end_col = one_line_point.iloc[j, 3], one_line_point.iloc[j, 4]
                end_x, end_y = one_line_point.iloc[j, 2].x, one_line_point.iloc[j, 2].y
                row_diff = end_row - start_row
                col_diff = end_col - start_col
                pixel_no = np.max([np.abs(row_diff), np.abs(col_diff)])
        
                x_diff = end_x - start_x
                y_diff = end_y - start_y
        
                #coord_no = np.max([np.abs(x_diff), np.abs(y_diff)])
        
                new_points = []
                #print(one_line_point.iloc[j, :])
                for k in range(1, int(pixel_no)):
                    new_row = int(start_row + ((row_diff)/pixel_no) * k)
                    new_col = int(start_col + ((col_diff)/pixel_no) * k)
        
                    new_x = start_x + ((x_diff)/pixel_no) * k
                    new_y = start_y + ((y_diff)/pixel_no) * k
        
                    row_dict = {
                        "line_id": i,
                        #"order": np.float64(order_id) + (k/ 1000000),
                        "order": order_id,
                        "point_rank": k,
                        "geometry": Point(new_x, new_y),
                        "row": new_row,
                        "col": new_col
                    }
            
                    this_point_gdf.loc[len(this_point_gdf)] = row_dict
                    # new_row = gpd.GeoDataFrame(row_dict, index=[0])
                    # this_point_gdf = pd.concat([this_point_gdf, new_row], ignore_index=True)
                
                start_row, start_col = end_row, end_col
                start_x, start_y = end_x, end_y
                order_id = next_order_id
        this_point_gdf = this_point_gdf.sort_values(by = ['line_id', 'order', 'point_rank'])
        this_point_gdf.reset_index(drop = True, inplace = True)
        this_point_gdf['order_numb'] = this_point_gdf.groupby('line_id').cumcount()
        return this_point_gdf   

    # calculate distance from starting point to each grid
    @staticmethod
    def calculate_distance(_line_point_exp_gdf, reff_gdf):
        s_x = reff_gdf.geometry.x[0]
        s_y = reff_gdf.geometry.y[0]
        _line_point_exp_gdf['dist'] = np.sqrt(
            (_line_point_exp_gdf.geometry.x - s_x)**2 + (_line_point_exp_gdf.geometry.y - s_y)**2
        )

        return _line_point_exp_gdf

    # the starting point along the raster line
    @staticmethod
    def get_first_origin(_line_point_dist_gdf):
        min_index = _line_point_dist_gdf['dist'].idxmin()
        origin_list = [min_index]
        origin_gdf = _line_point_dist_gdf.loc[origin_list]
        origin_gdf['road_dist'] = 0.0

        return origin_gdf

    # Assigne the origin road distance 0.0
    @staticmethod
    def assign_origin_distance(_origin_gdf, _line_point_dist_gdf):
        _line_point_dist_gdf['road_dist'] = np.nan
        _line_point_dist_gdf['row_col'] = _line_point_dist_gdf.apply(lambda row: [row['row'], row['col']], axis = 1)
        _origin_gdf['row_col'] = _origin_gdf.apply(lambda row: [row['row'], row['col']], axis = 1)
        cond = _line_point_dist_gdf['row_col'].isin(_origin_gdf['row_col'])
        _line_point_dist_gdf.loc[cond, 'road_dist'] = 0.0
        return _line_point_dist_gdf
    
    
    @staticmethod
    def get_road_dist(_origin_gdf, _line_point_dist_gdf):
        _origin_gdf_size = len(_origin_gdf)
        for i in range(_origin_gdf_size):  # runs only if _origin_gdf is not empty
            line_id = _origin_gdf.iloc[0]['line_id']
            order = _origin_gdf.iloc[0]['order']
            geometry = _origin_gdf.iloc[0]['geometry']
            row = _origin_gdf.iloc[0]['row']
            col = _origin_gdf.iloc[0]['col']
            order_numb = _origin_gdf.iloc[0]['order_numb']
            dist = _origin_gdf.iloc[0]['dist']
            road_dist = _origin_gdf.iloc[0]['road_dist']

            current_line = _line_point_dist_gdf[_line_point_dist_gdf['line_id'] == line_id]
            left_line = current_line[current_line['order_numb'] < order_numb]
            right_line = current_line[current_line['order_numb'] > order_numb]

            # origin_cond = (_line_point_dist_gdf['row'] == row) & (_line_point_dist_gdf['col'] == col)
            # #nan_cond = origin_cond & _line_point_dist_gdf['road_dist'].isna()
            # _line_point_dist_gdf.loc[origin_cond, 'road_dist'] = road_dist   # assign dist for origin
            
            last_road_dist = road_dist
            # print(last_road_dist)
            # print("last_road_dist------------")
            last_point = geometry
            r_order_number = list(reversed(list(left_line['order_numb'])))
            r_geometry = list(reversed(list(left_line['geometry'])))   
            # print(r_order_number)
            order_size = len(r_order_number)
            for j in range(order_size):
                c_point = r_geometry[j]
                this_road_dist = last_road_dist + last_point.distance(c_point)
                last_point = c_point
                cond = (_line_point_dist_gdf['line_id'] == line_id) & (_line_point_dist_gdf['order_numb'] == r_order_number[j])
                pre_road_dist = _line_point_dist_gdf.loc[cond, 'road_dist'].iloc[0].item()
                # print(str(road_dist) + "   -   " + str(pre_road_dist))
                # break
            
                if np.isnan(pre_road_dist) or this_road_dist < pre_road_dist:
                    _line_point_dist_gdf.loc[cond, 'road_dist'] = this_road_dist
                    this_row = _line_point_dist_gdf.loc[cond, 'row'].iloc[0]  # get row and col to identify duplicates
                    this_col = _line_point_dist_gdf.loc[cond, 'col'].iloc[0]
                    this_cond = (_line_point_dist_gdf['row'] == this_row) & (_line_point_dist_gdf['col'] == this_col)
                    _line_point_dist_gdf.loc[this_cond, 'road_dist'] = this_road_dist   # assign dist for duplicates also              
                else:
                    break
                last_road_dist = this_road_dist
                last_point = c_point


            last_road_dist = road_dist
            last_point = geometry
            r_order_number = list(right_line['order_numb'])
            r_geometry = list(right_line['geometry'])  
            order_size = len(r_order_number)                
            for j in range(order_size):
                c_point = r_geometry[j]
                this_road_dist = last_road_dist + last_point.distance(c_point)
                last_point = c_point
                cond = (_line_point_dist_gdf['line_id'] == line_id) & (_line_point_dist_gdf['order_numb'] == r_order_number[j])
                pre_road_dist = _line_point_dist_gdf.loc[cond, 'road_dist'].iloc[0].item()
            
                if np.isnan(pre_road_dist) or this_road_dist < pre_road_dist:
                    _line_point_dist_gdf.loc[cond, 'road_dist'] = this_road_dist
                    this_row = _line_point_dist_gdf.loc[cond, 'row'].iloc[0]  # get row and col to identify duplicates
                    this_col = _line_point_dist_gdf.loc[cond, 'col'].iloc[0]
                    this_cond = (_line_point_dist_gdf['row'] == this_row) & (_line_point_dist_gdf['col'] == this_col)
                    _line_point_dist_gdf.loc[this_cond, 'road_dist'] = this_road_dist   # assign dist for duplicates also
                
                else:
                    break
                last_road_dist = this_road_dist
                last_point = c_point
        return _line_point_dist_gdf
    
    @staticmethod
    def get_following_origin(_line_point_dist_gdf):
        _following_lines = _line_point_dist_gdf.groupby('line_id').agg(line_id_count = ('line_id', 'count'), road_dist_count = ('road_dist', 'count'))
        _following_lines.reset_index(inplace = True)
        cond = (_following_lines['line_id_count'] != _following_lines['road_dist_count']) &  (_following_lines['road_dist_count']>0)
        line_id_list = list(_following_lines[cond]['line_id'])
        line_point_cond = (_line_point_dist_gdf['line_id'].isin(line_id_list)) & (~np.isnan(_line_point_dist_gdf['road_dist']))
        return _line_point_dist_gdf[line_point_cond]
    
    @staticmethod
    def calculate_road_dist(_line_point_dist_gdf):
        origin_gdf = AlgorithmRoadDistance.get_first_origin(_line_point_dist_gdf)
        _line_point_dist_gdf = AlgorithmRoadDistance.get_road_dist(origin_gdf, _line_point_dist_gdf)
        following_lines_gdf = AlgorithmRoadDistance.get_following_origin(_line_point_dist_gdf)
        last_line_list = []
        following_lines_list = list(following_lines_gdf['line_id'])
        while following_lines_list != last_line_list:
            _line_point_dist_gdf = AlgorithmRoadDistance.get_road_dist(following_lines_gdf, _line_point_dist_gdf)
            following_lines_gdf = AlgorithmRoadDistance.get_following_origin(_line_point_dist_gdf)           
            last_line_list = following_lines_list
            following_lines_list = list(following_lines_gdf['line_id'])
        return _line_point_dist_gdf
    
    @staticmethod
    def get_nearest_road(_line_point_dist_gdf,  shape):
    # assign coordinate of nearest line feature for each pixel
        road_value = np.empty((shape[0], shape[1]))
        road_value.fill(np.nan)
        for i in range(len(_line_point_dist_gdf)):
            row = _line_point_dist_gdf.iloc[i]['row']
            col = _line_point_dist_gdf.iloc[i]['col']
            road_dist = _line_point_dist_gdf.iloc[i]['road_dist']
            if (row < shape[0]) & (row >= 0) & (col < shape[1]) & (col >= 0):
                road_value[row, col] = road_dist
        return road_value
    
    @staticmethod
    def update_process_feedback(feedback_range: float, message):
        AlgorithmRoadDistance.process_feedback.setProgress(AlgorithmRoadDistance.start_ +  feedback_range)
        AlgorithmRoadDistance.start_ += feedback_range
        AlgorithmRoadDistance.process_feedback.setProgressText(message)

    @staticmethod
    def validate_vector(vector_gdf, f_type):        
        exploded_gdf = vector_gdf.explode(index_parts=False).reset_index(drop=True)
        geom_type = set(exploded_gdf.geom_type.unique())
        if f_type == 'point':            
            if geom_type.issubset({'Point'}):
                if len(exploded_gdf) == 1:
                    return exploded_gdf
                else:
                    raise QgsProcessingException("Please provide only one point feature as a source.")
            else:
                raise QgsProcessingException("The source vector file should be point feature only.")
        else:
            if geom_type.issubset({'LineString'}):              
                return exploded_gdf
            else:
                raise QgsProcessingException("The road vector file should be line feature only.")



    @staticmethod
    def get_road_area_dist(road_name, source_name, shape, src_crs, out_transform, feedback: QgsProcessingFeedback):
        AlgorithmRoadDistance.process_feedback = feedback
       
        AlgorithmRoadDistance.update_process_feedback(0, 'Road Distance Calculation Started')
        _noded_feature =  AlgorithmRoadDistance.noded_feature(road_name)   #
      
        line_point_gdf = AlgorithmRoadDistance.get_tfm_coord(_noded_feature, src_crs, out_transform) #
        AlgorithmRoadDistance.update_process_feedback(0.11, 'Transforemed coordinates')
    
        line_point_exp_gdf = AlgorithmRoadDistance.explode_to_grid(line_point_gdf) # 4.2
        AlgorithmRoadDistance.update_process_feedback(4.2, 'Points exploded to grid')
        reff_gdf = gpd.read_file(source_name)
        reff_gdf = AlgorithmRoadDistance.validate_vector(reff_gdf, 'point')
        AlgorithmRoadDistance.update_process_feedback(4.2, 'Source vector file read')
        reff_gdf = AlgorithmRoadDistance.get_tfm_coord(reff_gdf, src_crs, out_transform)
        AlgorithmRoadDistance.update_process_feedback(4.2, 'Transform source vector')
        line_point_dist_gdf = AlgorithmRoadDistance.calculate_distance(line_point_exp_gdf, reff_gdf)
        AlgorithmRoadDistance.update_process_feedback(4.2, 'Distance from source calculated')
        origin_gdf = AlgorithmRoadDistance.get_first_origin(line_point_dist_gdf)
        AlgorithmRoadDistance.update_process_feedback(4.2, 'First origin identified')
        line_point_dist_gdf = AlgorithmRoadDistance.assign_origin_distance(origin_gdf, line_point_dist_gdf)
        AlgorithmRoadDistance.update_process_feedback(4.2, 'Origin distance assigned')
        line_point_road_dist_gdf = AlgorithmRoadDistance.get_road_dist(origin_gdf, line_point_dist_gdf)
        AlgorithmRoadDistance.update_process_feedback(5.2, 'Road distance calculated')
        f_line_point_dist_gdf = AlgorithmRoadDistance.calculate_road_dist(line_point_road_dist_gdf)
        AlgorithmRoadDistance.update_process_feedback(7.5, 'Calculate road distance for second iteration')
        cond_index = np.array(list(f_line_point_dist_gdf['row_col']))
        AlgorithmRoadDistance.update_process_feedback(7.5, 'Get indexes of row and col')
        road_dist_index = np.array(list(f_line_point_dist_gdf['road_dist'])) 
        AlgorithmRoadDistance.update_process_feedback(7.5, 'Get indexes of road distance')  
        road_dist_data = AlgorithmRoadDistance.get_nearest_road(f_line_point_dist_gdf, shape)
        AlgorithmRoadDistance.update_process_feedback(7.9, 'Calculated road distance along road only')
    
        # assign coordinate of nearest line feature for each pixel
        AlgorithmRoadDistance.process_feedback.setProgressText('Assigning values for each grid...')
        data_indexes = np.zeros((shape[0], shape[1], 2))
        data_value  = np.zeros((shape[0], shape[1]))
        for r in range(shape[0]):
            AlgorithmRoadDistance.process_feedback.setProgress(AlgorithmRoadDistance.start_ + int((r / shape[0]) * 39))
            for c in range(shape[1]):
                diff = [r, c] - cond_index
                adiff = np.abs(diff)           
                sumdiff = np.hypot(adiff[:, 0], adiff[:, 1])
                min_index = sumdiff.argmin()
                data_indexes[r, c] = cond_index[min_index]
                data_value[r, c] = road_dist_index[min_index]
        AlgorithmRoadDistance.start_ += 39
        return [road_dist_data, data_value]
    
    
    
    

    