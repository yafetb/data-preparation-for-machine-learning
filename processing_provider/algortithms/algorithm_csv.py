"""
***************************************************************************
 Data Preparation for Machine Learning
                                 
 Export CSV Algorithm

 Algorithm to export raster data to a comma-delimited spreadsheet (CSV format)
 for further analysis or model training outside QGIS.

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
from osgeo import gdal, ogr, osr
from qgis.core import (
    QgsProcessingFeedback,
    QgsProcessingException
)
class AlgorithmCSV:
    @staticmethod
    def get_tfm_coord(_point_gdf, src_crs):
        gdf = gpd.read_file("sample_points.shp")
        # if _point_gdf.crs != src_crs:
        #     _point_gdf = _point_gdf.to_crs(src_crs)

        point_xy_gdf = _point_gdf.copy()

        # rows, cols = rasterio.transform.rowcol(
        #     out_transform,
        #     point_xy_gdf.geometry.x,
        #     point_xy_gdf.geometry.y
        # )
    
        # point_xy_gdf["row"] = rows
        # point_xy_gdf["col"] = cols

        point_xy_gdf['_x'] = point_xy_gdf.geometry.x
        point_xy_gdf['_y'] = point_xy_gdf.geometry.y


        # a, b, c, d, e, f = out_transform[:6]
        # point_xy_gdf["ref_row"] = np.floor((point_xy_gdf['ys'] - d) / f).astype(int)
        # point_xy_gdf["ref_col"] = np.floor((point_xy_gdf['xs'] - a) / b).astype(int)
        # all_rows, all_cols = np.indices(_point_gdf.shape)
        # rows_rav = all_rows.ravel()
        # cols_rav = all_cols.ravel()
        # df_all_coords = pd.DataFrame({
        #     'row': rows_rav,
        #     'col': cols_rav,
        #     'xs':  a + (cols_rav + 0.5) * b,  # X coordinate
        #     'ys':  d + (rows_rav + 0.5) * f  # Y coordinate
        # })
        #print(point_xy_gdf.head())

        return point_xy_gdf
    
    @staticmethod
    def get_col_name(_tag, _source, _existing_columns ):
        if 'name' in _tag:
            terrain_val = ""
            if 'sample_size' in _tag and 'scale' in _tag:
                terrain_val = '_' + _tag['sample_size'] + '_' + _tag['scale']
            col_name = _tag['name'] + terrain_val

        else:
            _source = _source.encode("unicode_escape").decode("utf-8")
            col_name = _source.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0]

        while col_name in _existing_columns:
            suffix = 1
            while f"{col_name}_{suffix}" in _existing_columns:
                suffix += 1
            col_name += f"_{suffix}"
        return col_name

    @staticmethod
    def get_row_col(_point_feature, _raster_sources, _feedback: QgsProcessingFeedback):   
        point_layer_full_name = _point_feature.source()

        if "|layername=" in point_layer_full_name:
            point_vector_path, point_layer_name = point_layer_full_name.split("|layername=", 1)
        else:
            point_vector_path = point_layer_full_name
            point_layer_name = None
              
                
        _feature_gdf = gpd.read_file(point_vector_path)
        if (_feature_gdf.geom_type != "Point").all(): 
            raise QgsProcessingException(
                "Input Feature Layer must contain only point geometries."
            )

        _feature_gdf['_x'] = _feature_gdf.geometry.x
        _feature_gdf['_y'] = _feature_gdf.geometry.y
        feature_crs = _feature_gdf.crs
        i = 0
        for _raster in _raster_sources:
            i += 1
            _feedback.setProgress(int((i / len(_raster_sources)) * 100))
            r_crs = _raster.crs()
            if feature_crs != r_crs.authid():
                raise QgsProcessingException(
                    "Projection mismatch between point feature and raster layers ("+_raster.name()+")."
                )
            reference_path = _raster.source()
            src = gdal.Open(reference_path)            
            r_transform = src.GetGeoTransform()
            # Get projection
            r_proj = src.GetProjection()
            r_data = src.ReadAsArray()
            r_nodata = src.GetRasterBand(1).GetNoDataValue()  # e.g., -9999
            metadata = src.GetMetadata()
            # get raster data type
            r_data_type = src.GetRasterBand(1).DataType

            a, b, c, d, e, f = r_transform[:6]
            _feature_gdf["ref_row"] = np.nan
            _feature_gdf["ref_col"] = np.nan
            _feature_gdf["ref_row"] = np.floor((_feature_gdf['_y'] - d) / f).astype(int)
            _feature_gdf["ref_col"] = np.floor((_feature_gdf['_x'] - a) / b).astype(int)

            col_name = AlgorithmCSV.get_col_name(metadata, _raster.name(), _feature_gdf.columns)
            row = r_data.shape[0]
            col = r_data.shape[1]
            cond = (_feature_gdf['ref_row'] >= 0) & (_feature_gdf['ref_row'] < row) & (_feature_gdf['ref_col'] >= 0) & (_feature_gdf['ref_col'] < col)
            _feature_gdf[col_name] = np.nan
            _feature_gdf.loc[cond, col_name] = r_data[
                _feature_gdf.loc[cond, 'ref_row'].to_numpy(),
                _feature_gdf.loc[cond, 'ref_col'].to_numpy()
            ]

            # with rasterio.open(_raster) as src:  
            #     raster_data = src.read(1)
            #     metadata = src.tags()
            #     col_name = AlgorithmCSV.get_col_name(metadata, _raster)
            #     row = raster_data.shape[0]
            #     col = raster_data.shape[1]
            #     cond = (_feature_gdf['row'] >= 0) & (_feature_gdf['row'] < row) & (_feature_gdf['col'] >= 0) & (_feature_gdf['col'] < col)
            #     _feature_gdf[col_name] = np.nan
            #     _feature_gdf.loc[cond, col_name] = raster_data[
            #         _feature_gdf.loc[cond, 'row'].to_numpy(),
            #         _feature_gdf.loc[cond, 'col'].to_numpy()
            #     ]
        _feature_gdf.drop(columns=['ref_row', 'ref_col'], inplace=True)
        return _feature_gdf   

    @staticmethod
    def get_ref_grid_info(_refference):

        reference_path = _refference.source()
        src = gdal.Open(reference_path)
        crs = _refference.crs()
        ref_transform = src.GetGeoTransform()
        # Get projection
        ref_proj = src.GetProjection()
        ref_data = src.ReadAsArray()


        # with rasterio.open(_refference) as src:  
        #     ref_data = src.read(1)
        #     ref_transform = src.transform
        #     ref_proj = src.crs

        # Example Affine parameters:
        # a = pixel width, b = row rotation, c = top-left X
        # d = col rotation, e = pixel height (usually negative), f = top-left Y
        #Rasterio  [30.5650223687851, 0.0, 320807.0404692893, 0.0, -30.5650223687851, 1187884.5924707893, 0.0, 0.0, 1.0]
        # GDAL  (320807.0404692893, 30.5650223687851, 0.0, 1187884.5924707893, 0.0, -30.5650223687851)


        a, b, c, d, e, f = ref_transform[:6]
        all_rows, all_cols = np.indices(ref_data.shape)
        rows_rav = all_rows.ravel()
        cols_rav = all_cols.ravel()
        df_all_coords = pd.DataFrame({
            'row': rows_rav,
            'col': cols_rav,
            '_x':  a + (cols_rav + 0.5) * b,  # X coordinate
            '_y':  d + (rows_rav + 0.5) * f  # Y coordinate
        })
        #########################
        # ref_rows, ref_cols = rasterio.transform.rowcol(
        #     ref_transform,
        #     df_all_coords['xs'].to_numpy(),
        #     df_all_coords['ys'].to_numpy()
        # )
    
        # df_all_coords["ref_row"] = ref_rows
        # df_all_coords["ref_col"] = ref_cols

        df_all_coords["ref_row"] = np.floor((df_all_coords['_y'] - d) / f).astype(int)
        df_all_coords["ref_col"] = np.floor((df_all_coords['_x'] - a) / b).astype(int)

        # df_all_coords.drop(columns=['row', 'col', 'ref_row', 'ref_col'], inplace=True)
        return [df_all_coords, ref_transform, ref_proj, ref_data.shape]
    
    @staticmethod
    def get_raster_csv(_refference, _raster_sources, _feedback: QgsProcessingFeedback):
        df_all_coords, ref_transform, ref_proj, ref_shape = AlgorithmCSV.get_ref_grid_info(_refference)
        raster_crs = _refference.crs()
        i = 0
        for raster in _raster_sources:
            i += 1
            _feedback.setProgress(int((i / len(_raster_sources)) * 100))
            r_crs = raster.crs()
            if raster_crs.authid() != r_crs.authid():
                raise QgsProcessingException(
                    "Projection mismatch between point feature and raster layers ("+ raster.name()+")."
                )
            reference_path = raster.source()
            src = gdal.Open(reference_path)
            
            r_transform = src.GetGeoTransform()
            # Get projection
            r_proj = src.GetProjection()
            r_data = src.ReadAsArray()
            r_nodata = src.GetRasterBand(1).GetNoDataValue()  # e.g., -9999
            metadata = src.GetMetadata()
            # get raster data type
            r_data_type = src.GetRasterBand(1).DataType


            # Convert to float32 to support NaN
            r_data = r_data.astype(np.float32)
            if r_nodata is not None:
                #r_data = r_data.astype(np.float32)
                r_data[r_data == r_nodata] = np.nan
            
            # transform the refference using this raster
            a, b, c, d, e, f = r_transform[:6]
            df_all_coords["ref_row"] = np.nan
            df_all_coords["ref_col"] = np.nan
            # ref_rows, ref_cols = rasterio.transform.rowcol(
            #     r_transform,
            #     df_all_coords['xs'].to_numpy(),
            #     df_all_coords['ys'].to_numpy()
            # )        
            # df_all_coords["ref_row"] = ref_rows
            # df_all_coords["ref_col"] = ref_cols

            df_all_coords["ref_row"] = np.floor((df_all_coords['_y'] - d) / f).astype(int)
            df_all_coords["ref_col"] = np.floor((df_all_coords['_x'] - a) / b).astype(int)

            # get condition within the bound of this raster
            row = r_data.shape[0]
            col = r_data.shape[1]
            cond = (df_all_coords['ref_row'] >= 0) & (df_all_coords['ref_row'] < row) & (df_all_coords['ref_col'] >= 0) & (df_all_coords['ref_col'] < col)


            col_name = AlgorithmCSV.get_col_name(metadata, raster.name(), df_all_coords.columns)
            df_all_coords[col_name] = np.nan
            df_all_coords.loc[cond, col_name] = r_data[
                df_all_coords.loc[cond, 'ref_row'].to_numpy(),
                df_all_coords.loc[cond, 'ref_col'].to_numpy()
            ]
            df_all_coords.drop(columns=['ref_row', 'ref_col'], inplace=True)
          
        return df_all_coords
