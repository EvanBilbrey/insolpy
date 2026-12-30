from datetime import datetime
from datetime import timedelta
from pathlib import Path
import warnings
from typing import Union, Optional

import geopandas as gpd
import pandas

import matplotlib.pyplot as plt
from numba import jit
import pandas as pd
import rasterio as rio
from rasterio.warp import transform_bounds, transform
from rasterio.crs import CRS
import numpy as np
import insolation.insolf as insol
from affine import Affine
import xarray as xr
import xvec
from shapely.geometry import Point, Polygon
from rvt.vis import sky_view_factor, slope_aspect
from pvlib.location import Location
from pvlib.irradiance import erbs_driesse

class Vector:
    def __init__(self, vector: np.ndarray):
        if vector.size not in [2, 3]:
            raise ValueError("Array of length 2 or 3 expected, got length of {0}".format(len(vector)))
        self.dim = vector.size
        self.v = vector
        self.mag = np.sqrt(vector.dot(vector))
        self.x = vector[0]
        self.y = vector[1]
        if self.dim == 3:
            self.z = vector[2]
            self.alpha = np.arccos(self.x / self.mag)
            self.beta = np.arccos(self.y / self.mag)
            self.zenith = np.arccos(self.z / self.mag)
            # This returns I think the right value? Does not seem to work after 270 deg...then returns
            # a negative number, appears to be a problem with arctan2 function?
            self.azimuth = (np.pi / 2) + np.arctan2(self.y, self.x)
        else:
            self.azimuth = (np.pi / 2) + np.arctan2(self.y, self.x)

    def is_unit(self):
        if self.mag == 1:
            return True
        else:
            return False


class Dem:
    def __init__(self, array: np.ndarray,
                 transform: Affine,
                 resolution: tuple,
                 crs: rio.crs.CRS,
                 bounds: tuple | rio.coords.BoundingBox,
                 nodata: int | float | None = None,
                 filepath: str | Path | None = None
                 ):
        if nodata is None:
            self.data = array
        else:
            self.data = np.where(array == nodata, np.nan, array)
        self.transform = transform
        self.resolution = resolution
        self.crs = crs
        self.bounds = bounds
        self.filepath = filepath

    @staticmethod
    def load_raster(fl: str | Path):
        with rio.open(fl) as src:
            data = src.read(1)
            transform = src.transform
            resolution = src.res
            bnds = src.bounds
            crs = src.crs
            nodat = src.nodata

        return Dem(data, transform, resolution, crs, bnds, nodat, filepath=fl)

class TerrainCorrections:
    def __init__(self,
                 raster: str | Path | Dem,
                 azimuth_res: float,
                 zenith_res: float,
                 verbose: bool = False,
                 corrections_dset: xr.Dataset | None = None):

        if isinstance(raster, (str, Path)):
            r = Dem.load_raster(raster)
            self.datarray = r.data
            self.data_res = r.resolution[0]
            self.transform = r.transform
            self.crs = r.crs
            self.bounds = list(r.bounds)
            if self.crs != CRS.from_epsg(4326):
                self.latlonbounds = transform_bounds(self.crs, CRS.from_epsg(4326), r.bounds[0], r.bounds[1],
                                                     r.bounds[2], r.bounds[3])
            else:
                self.latlonbounds = r.bounds
            self.elev_ds_path = raster
        else:
            self.datarray = raster.data
            self.data_res = raster.resolution[0]
            self.transform = raster.transform
            self.crs = raster.crs
            self.bounds = list(raster.bounds)
            if raster.crs != CRS.from_epsg(4326):
                self.latlonbounds = transform_bounds(self.crs, CRS.from_epsg(4326), raster.bounds[0], raster.bounds[1], raster.bounds[2],
                                               raster.bounds[3])
            else:
                self.latlonbounds = raster.bounds
            self.elev_ds_path = raster.filepath

        if self.elev_ds_path is None:
            self.elev_ds_path = []
        elif isinstance(self.elev_ds_path, Path):
            self.elev_ds_path = self.elev_ds_path.as_posix()
        else:
            pass

        self.azimuth_resolution = azimuth_res
        self.zenith_resolution = zenith_res
        self.verbose = verbose
        self.resampled_azimuths = None
        self.resampled_zeniths = None
        self._ref_sunpos = self._get_all_sunpos()
        self.sunpos_grid = self._make_sunpos_grid()
        self._zarr_path = None

        if corrections_dset is None:
            self._terr_cor = None
        else:
            self.corrections = corrections_dset

    @property
    def corrections(self):
        if self._terr_cor is None:
            print("No corrections have been computed yet.")
        else:
            return self._terr_cor

    @corrections.setter
    def corrections(self, dataset: xr.Dataset):
        self._terr_cor = dataset

    def calculate_terrain_corrections(self, output: str | None = None, outpth: str | Path | None = None,
                                      plane_type: str | None = None):
        """
        Function to calculate the terrain corrections for each sun-position in the resampled sun-position grid using
        the input DEM raster. These calculations can be stored in memory or archived in a zarr database for larger
        raster datasets, using the output argument.

        Args:
            output: str | None
                Currently, the only valid argument is 'zarr' which will append each sun-positions terrain correction
                factors to a zarr file. The default is None, which will store all calculations in-memory. For large
                raster datasets this will likely cause a memory issue.
            outpth: str | Path | None
                Only applicable if output is set to 'zarr', this is the file path location of the output zarr file.
                Must contain the file name with or without .zarr extension.

        Returns: xr.Dataset | None
            Depending on the output option, will return a xarray Dataset or None, as the correction surface for
            each sun-position will be appended to an archive when set to None.
        """
        if plane_type not in ("ghi", "poa"):
            raise ValueError(
                f"Invalid plane_type {plane_type!r}. Must be one of ('ghi', 'poa').")

        if output is None:
            cf_array = np.empty((self.datarray.shape[0], self.datarray.shape[1], self.resampled_azimuths.size,
                                 self.resampled_zeniths.size))
            for i, av in enumerate(self.resampled_azimuths):
                for j, zv in enumerate(self.resampled_zeniths):
                    sv = insol.normalvector(zv, av)
                    shd = fast_doshade(self.datarray, np.array([av, zv]), self.data_res)
                    if plane_type == "poa":
                        hs = insol.hillshading(dem=self.datarray, dlxy=self.data_res, sunv=sv)
                        cf_array[:, :, i, j] = shd * hs
                    else:
                        cf_array[:, :, i, j] = shd


            description_text = "Solar Radiation multiplicative correction factor that accounts for shade and hillshade."
            if plane_type == "ghi":
                description_text = description_text.removesuffix(" and hillshade.") + "."

            corr_xds = xr.Dataset(
                {
                    "correction_factor": (['row', 'column', 'azimuth', 'zenith'], cf_array,
                                          {'description': description_text,
                                           'units': "None"})
                },
                coords={
                    "row": np.arange(self.datarray.shape[0]),
                    "column": np.arange(self.datarray.shape[1]),
                    "azimuth": self.resampled_azimuths,
                    "zenith": self.resampled_zeniths
                },
                attrs={
                    'crs': self.crs.to_wkt(),
                    'transform': list(self.transform)[0:6],
                    'bounds': self.bounds,
                    'resolution': [list(self.transform)[0], list(self.transform)[4]],
                    'azimuth_res': self.azimuth_resolution,
                    'zenith_res': self.zenith_resolution,
                    'elev_path': self.elev_ds_path,
                    "plane_type": plane_type
                }
            )
            self.corrections = corr_xds
            return corr_xds
        elif output == "zarr":
            if outpth is None:
                raise ValueError("A filepath must be provided when output mode is set to 'zarr'.")
            if isinstance(outpth, str):
                outpth = Path(outpth)
            self._zarr_path = outpth

            template_ds = xr.Dataset(
                {
                    "correction_factor": (['row', 'column', 'azimuth', 'zenith'],
                                          np.empty((self.datarray.shape[0],
                                                    self.datarray.shape[1],
                                                    self.resampled_azimuths.size,
                                                    self.resampled_zeniths.size)),
                                          {'description': "Solar Radiation multiplicative correction factor"
                                                          " that accounts for terrain slope and shading.",
                                           'units': "None"})
                },
                coords={
                    "row": np.arange(self.datarray.shape[0]),
                    "column": np.arange(self.datarray.shape[1]),
                    "azimuth": self.resampled_azimuths,
                    "zenith": self.resampled_zeniths
                },
                attrs={
                    "crs": self.crs.to_wkt(),
                    "transform": list(self.transform)[0:6],
                    "bounds": self.bounds,
                    "resolution": [list(self.transform)[0], list(self.transform)[4]],
                    "azimuth_res": self.azimuth_resolution,
                    "zenith_res": self.zenith_resolution,
                    "elev_path": self.elev_ds_path,
                    "plane_type": plane_type
                }
            )

            template_ds.to_zarr(self._zarr_path.as_posix(), mode='w', compute=False)
            for i, av in enumerate(self.resampled_azimuths):
                for j, zv in enumerate(self.resampled_zeniths):
                    sv = insol.normalvector(zv, av)
                    shd = fast_doshade(self.datarray, np.array([av, zv]), self.data_res)
                    if plane_type == "poa":
                        hs = insol.hillshading(dem=self.datarray, dlxy=self.data_res, sunv=sv)
                        cf = shd * hs
                    else:
                        cf = shd.copy()
                    cf_ds = xr.Dataset(
                        {
                            "correction_factor": (["row", "column", "azimuth", "zenith"], cf[:, :, None, None])
                        }
                    )
                    cf_ds.to_zarr(self._zarr_path.as_posix(),
                                region={'azimuth': slice(i, i + 1), "zenith": slice(j, j + 1)})

            self._add_sky_view_factor(plane_type=plane_type)
            self.corrections = xr.open_zarr(self._zarr_path)
        else:
            raise NotImplementedError("Output types other than 'zarr' are not supported.")

    def _add_sky_view_factor(self, plane_type: str):
        arr = self.datarray.copy()
        arr[np.isnan(arr)] = 0
        svf_horizontal = sky_view_factor(dem=arr, resolution=self.data_res, compute_svf=True, compute_asvf=False,
                                  compute_opns=False, svf_r_max=int(5000/self.data_res), no_data=0)['svf']
        if plane_type == "poa":
            sa_rads = slope_aspect(arr, resolution_x=self.data_res, resolution_y=self.data_res, output_units="radian")["slope"]
            svf_corr = (1 + np.cos(sa_rads))/2
            svf = svf_corr * svf_horizontal
        else:
            svf = svf_horizontal.copy()

        svf_ds = xr.Dataset(
            {
                "sky_view_factor": (["row", "column"], svf[:, :])
            }
        )

        svf_ds.to_zarr(self._zarr_path.as_posix(), mode="a")

    def plot_sunpositions(self):
        fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(10, 5))
        ax1 = axes[0]
        ax2 = axes[1]
        self._ref_sunpos.plot(kind="scatter", x="azimuth", y="zenith", title="all possible sun positions", ax=ax1, s=1)
        self.sunpos_grid.plot(kind="scatter", x="azimuth", y="zenith", title="resampled sun positions", ax=ax2, s=1)
        ax1.yaxis.set_inverted(True)
        ax2.yaxis.set_inverted(True)
        plt.tight_layout()
        plt.show()

    def plot_corrections(self, azimuth: float, zenith: float):
        sel = self.corrections.sel(azimuth=azimuth, zenith=zenith, method='nearest').correction_factor
        fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(8, 8))
        im = ax.imshow(sel.values, extent=(self.bounds[0], self.bounds[2], self.bounds[1], self.bounds[3]), cmap='gray')
        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")
        ax.set_title(f"azimuth={sel['azimuth'].values}, zenith={sel['zenith'].values}")
        plt.colorbar(im)
        plt.show()

    # @staticmethod
    # def load_from_dataset(dset: str | Path | xr.Dataset):
    #     if isinstance(dset, (str, Path)):
    #         try:
    #             dset = xr.open_dataset(dset)
    #         except PermissionError:
    #             dset = xr.open_zarr(dset)
    #
    #     tfrm = Affine(*dset.attrs['transform'])
    #     bounds = tuple(dset.attrs['bounds'])
    #     resolution = tuple(dset.attrs['resolution'])
    #     crs = CRS.from_wkt(dset.attrs['crs'])
    #     elev_fp = dset.attrs['elev_path']
    #     az_res = dset.attrs['azimuth_res']
    #     zn_res = dset.attrs['zenith_res']
    #     if len(dset.attrs['elev_path']) == 0:
    #         array = dset.isel(azimuth=0, zenith=0).correction_factor.values
    #         dem_arr = Dem(array, tfrm, resolution, crs, bounds)
    #     else:
    #         dem_arr = Dem.load_raster(Path(dset.attrs['elev_path']))
    #
    #     spcor = SunPosCorrections(dem_arr, az_res, zn_res, corrections_dset=dset)
    #
        # return spcor

    def _get_all_sunpos(self):
        min_bound = sunpos_timeseries(self.latlonbounds[1], self.latlonbounds[0], '2024-01-01 00:00:00',
                                      '2024-12-31 23:59:00', freq='10min')
        max_bound = sunpos_timeseries(self.latlonbounds[3], self.latlonbounds[2], '2024-01-01 00:00:00',
                                      '2024-12-31 23:59:00', freq='10min')
        loc_sunpos = pd.concat([min_bound, max_bound]).reset_index(drop=True)

        return loc_sunpos

    def _make_sunpos_grid(self):
        min_z = self._ref_sunpos.loc[self._ref_sunpos['zenith'].idxmin(), 'zenith']
        max_z = self._ref_sunpos.loc[self._ref_sunpos['zenith'].idxmax(), 'zenith']
        min_a = self._ref_sunpos.loc[self._ref_sunpos['azimuth'].idxmin(), 'azimuth']
        max_a = self._ref_sunpos.loc[self._ref_sunpos['azimuth'].idxmax(), 'azimuth']

        z_rng = np.linspace(min_z, max_z, int((max_z - min_z) / self.zenith_resolution), True)
        a_rng = np.linspace(min_a, max_a, int((max_a - min_a) / self.azimuth_resolution), True)
        A, Z = np.meshgrid(a_rng, z_rng)

        allsps = gpd.points_from_xy(self._ref_sunpos['azimuth'], self._ref_sunpos['zenith'])
        spgrd_pnts = gpd.points_from_xy(A.ravel(), Z.ravel())
        sppnt_gdf = gpd.GeoDataFrame(geometry=allsps)
        resamp_sp = gpd.GeoDataFrame(geometry=spgrd_pnts)
        concv_rng = np.linspace(sppnt_gdf.geometry.x.min(), sppnt_gdf.geometry.x.max(),
                                int(sppnt_gdf.geometry.x.max() - sppnt_gdf.geometry.x.min()), True)
        points = []
        for v in np.arange(concv_rng.size - 1):
            samp = sppnt_gdf.loc[(sppnt_gdf.geometry.x > concv_rng[v]) & (sppnt_gdf.geometry.x < concv_rng[v + 1])]
            min_pnt = samp.loc[samp.geometry.y.idxmin()]
            max_pnt = samp.loc[samp.geometry.y.idxmax()]
            points.append(min_pnt.geometry)
            points.append(max_pnt.geometry)

        outer_poly_pnts = gpd.GeoDataFrame(geometry=points)
        outer_poly_pnts['normalized_x'] = outer_poly_pnts.geometry.x - (outer_poly_pnts.geometry.x.mean())
        outer_poly_pnts['normalized_y'] = outer_poly_pnts.geometry.y - (outer_poly_pnts.geometry.y.mean() - 15)
        normx = outer_poly_pnts['normalized_x'].values
        normy = outer_poly_pnts['normalized_y'].values
        outer_poly_pnts['sort_angle'] = np.arctan2(normy, normx)
        outer_poly_pnts = outer_poly_pnts.sort_values(by='sort_angle')
        msk = Polygon([[p.x, p.y] for p in outer_poly_pnts.geometry.values])
        clip_sps = resamp_sp.loc[resamp_sp.intersects(msk), :]

        if self.verbose:
            print(f'{len(clip_sps)} of {len(sppnt_gdf)} points retained')

        fdf = pd.DataFrame({'azimuth': clip_sps.geometry.x, 'zenith': clip_sps.geometry.y})
        self.resampled_azimuths = np.round(a_rng[np.isin(a_rng, fdf['azimuth'].unique())], 2)
        self.resampled_zeniths = np.round(z_rng[np.isin(z_rng, fdf['zenith'].unique())], 2)

        return fdf.round(2)


class CorrectionApplication:
    def __init__(self,
                 correction_rasters: xr.Dataset | None = None,
                 geometries: Point | Polygon | None = None,
                 solrad_data: xr.DataArray | pd.Series | None = None):
        self.correction_rasters = correction_rasters
        self.geometries = geometries
        self.plane_type = None
        self.sequenced_correction_factors = None
        self.extracted_correction_factors = None
        self.decomposition_results = None
        self.master_correction_factors = None
        self.solrad_corrected = None
        self._decomposition_times = None
        self._timeseries = None
        self._geoms_4326 = None
        if correction_rasters is None:
            self._corr_ras = None
        else:
            self.corr_ras = correction_rasters
        if solrad_data is None:
            self._solrad = None
        else:
            self.solrad = solrad_data
        if geometries is None:
            self._geoms = None
        else:
            self.geoms = geometries

    @property
    def corr_ras(self) -> xr.Dataset:
        if self._corr_ras is None:
            raise ValueError("No correction_rasters dataset has been provided yet.")
        else:
            return self._corr_ras

    @corr_ras.setter
    def corr_ras(self, raster_dataset: xr.Dataset | xr.Dataset) -> None:
        if not isinstance(raster_dataset, xr.Dataset):
            raise TypeError(f"Expected xarray.Dataset, got {type(raster_dataset).__name__}")
        req_vars = {"correction_factor", "sky_view_factor"}
        missing_vars = req_vars - set(raster_dataset.data_vars)
        if missing_vars:
            raise ValueError(
                f"Dataset is missing required variables: {missing_vars}. "
                f"Found: {list(raster_dataset.data_vars)}")
        req_cf_dims = {"azimuth", "y", "x", "zenith"}
        cf_da = raster_dataset["correction_factor"]
        if set(cf_da.dims) != req_cf_dims:
            raise ValueError(f"'correction_factor' must have dims {req_cf_dims}, got {cf_da.dims}")
        svf_da = raster_dataset["sky_view_factor"]
        if set(svf_da.dims) != {"y", "x"}:
            raise ValueError(f"'sky_view_factor' must have dims {{'y', 'x'}}, got {svf_da.dims}")

        self._corr_ras = raster_dataset

    @property
    def geoms(self) -> gpd.GeoDataFrame:
        if self._geoms is None:
            raise ValueError("No geometry dataset has been provided yet.")
        else:
            return self._geoms

    @geoms.setter
    def geoms(self, geometries: Point | Polygon | gpd.GeoSeries | gpd.GeoDataFrame,
              geometry_crs: str | int | None = None,
              geom_names: list | pd.Series | None = None) -> gpd.GeoDataFrame:
        # create gdf from geometires input
        if isinstance(geometries, (Point, Polygon)):
            gdf = gpd.GeoDataFrame(geometry=[geometries], crs=geometry_crs)
        elif isinstance(geometries, gpd.GeoSeries):
            gdf = gpd.GeoDataFrame(geometry=geometries)
        elif isinstance(geometries, gpd.GeoDataFrame):
            gdf = geometries.copy()
        else:
            raise TypeError(
                f"Expected Point, Polygon, GeoSeries, or GeoDataFrame, got {type(geometries).__name__}.")
        # define or convert crs to 5071
        if geometry_crs is not None:
            gdf = gdf.set_crs(geometry_crs, allow_override=True)
        elif gdf.crs is None:
            raise TypeError(f"The 'geometry_crs' argument is required.")
        if gdf.crs.to_epsg() != 5071:
            gdf = gdf.to_crs(epsg=5071)

        if "geom_name" in gdf.columns:
            pass
        elif isinstance(geom_names, (list, pd.Series)):
            if len(geom_names) != len(gdf):
                raise ValueError(
                    f"Length of names ({len(geom_names)}) must match number of geometries ({len(gdf)}).")
            else:
                gdf["geom_name"] = geom_names
        else:
            raise TypeError(
                f"No 'geom_name' column found in gdf. Provide list or pd.Series.")
        gdf.reset_index(drop=True, inplace=True)

        self._geoms = gdf

    @property
    def solrad(self) -> xr.DataArray:
        if self._solrad is None:
            raise ValueError("No solrad dataset has been provided yet.")
        else:
            return self._solrad

    @solrad.setter
    def solrad(self, dataset: xr.DataArray | pd.DataFrame) -> None:
        if isinstance(dataset, pd.DataFrame):
            if dataset.index.name != "time":
                raise ValueError(f"Expected DataFrame index to be named 'time', got '{dataset.index.name}'.")
            else:
                xda = xr.DataArray(
                    data=dataset.to_numpy(),
                    dims=("time", "location"),
                    coords={"time": dataset.index, "location": dataset.columns})
        elif isinstance(dataset, xr.DataArray):
            if dataset.dims != ("time", "location"):
                raise ValueError(f"Expected dimensions ('time', 'location'), got {dataset.dims}.")
            else:
                xda = dataset.copy()
        else:
            raise TypeError(f"Expected xr.DataArray or pd.DataFrame, got {type(dataset).__name__}.")

        # Extract and validate the time coordinate as a DatetimeIndex
        time_idx = xda.indexes.get("time")
        if not isinstance(time_idx, pd.DatetimeIndex):
            try:
                time_idx = pd.to_datetime(xda.coords["time"].values)
            except Exception as e:
                raise TypeError("The 'time' coordinate could not be converted to a DatetimeIndex.") from e

        if time_idx.tz is None:
            time_idx = time_idx.tz_localize("America/Phoenix")
        elif str(time_idx.tz) != "America/Phoenix":
            time_idx = time_idx.tz_convert("America/Phoenix")

        xda = xda.assign_coords(time=time_idx)
        xda = xda.rename('solrad')

        self._solrad = xda

    def sequence_correction_factors(self, start: str | None = None, end: str | None = None, freq: str = "5min",
                                    tz: str = "America/Phoenix") -> None:
        raster_centroid = self._raster_centroid()
        if self.extracted_correction_factors is None:
            self._extract_from_arrays()
        cf_xda = self.extracted_correction_factors["correction_factor"]

        if start is None or end is None:
            start = np.datetime_as_string(self._solrad["time"].min().min(), unit='D')
            end = np.datetime_as_string(self._solrad["time"].max().min(), unit='D')
        end_dt = datetime.strptime(end, "%Y-%m-%d") + timedelta(days=1)
        ts_df = sunpos_timeseries(lat=raster_centroid.y, lon=raster_centroid.x, start=start,
                                  end=end_dt.strftime("%Y-%m-%d"), freq=freq, return_julian=True)
        ts_list = []
        cf_list = []
        for j in range(0, len(ts_df)):
            t = ts_df.iloc[j].date
            a = ts_df.iloc[j].azimuth
            z = ts_df.iloc[j].zenith
            cf = cf_xda.sel(azimuth=a, zenith=z, method="nearest").values
            ts_list.append(t)
            cf_list.append(cf)
        if "geom_name" in self.geoms.columns:
            cf_df = pd.DataFrame(np.array(cf_list), columns=self.geoms["geom_name"].to_numpy(), index=ts_list)
        else:
            cf_df = pd.DataFrame(np.array(cf_list), index=ts_list)
        cf_df = cf_df.tz_localize(None).tz_localize(tz)

        self._timeseries = ts_df
        self.sequenced_correction_factors =  cf_df

    def apply_master_corrections(self, plane_type: str | None = None) -> None:
        # check that all required property matches
        self._location_order_check()
        # define times and points
        self._define_downscale_timesteps()
        self._define_downscale_points()

        if plane_type is None:
            if "plane_type" in self._corr_ras.attrs:
                plane_type = self._corr_ras.attrs["plane_type"]
        if plane_type not in ("ghi", "poa"):
            raise ValueError(
                f"Invalid plane_type {plane_type!r}. Must be one of ('flat', 'slope').")

        decomp_xds_list = []
        cf_xda_list = []
        for i, j in enumerate(self.solrad.location.values):
            # index solar radiation and location geometry
            sr = self.solrad.sel(location=j)
            point = self._decomposition_points["geometry"].iloc[i]
            # run decomposition model
            decomp_df = self._downscale_daily_ghi(sr=sr, pnt=point)
            df = decomp_df.join(self.sequenced_correction_factors[j].rename("correction_factor"))
            df.fillna(0, inplace=True)
            # calculate master correction factor
            svf = self.extracted_correction_factors["sky_view_factor"].sel(geometry=j).values
            ghi_daily = df["ghi"].resample("D").sum()
            if plane_type == "ghi":
                df["corrected_ghi"] = (df["bhi"] * df["correction_factor"]) + (df["dhi"] * svf)
                corr_ghi_daily = df["corrected_ghi"].resample("D").sum()
                cf = (corr_ghi_daily / ghi_daily)
            else:
                df["poa"] = (df["dni"] * df["correction_factor"]) + (df["dhi"] * svf)
                poa_daily = df["poa"].resample("D").sum()
                cf = (poa_daily / ghi_daily)
            # store master correction factors
            cf.name = "master_correction_factor"
            cf.index.name = "time"
            cf_xda_list.append(cf.to_xarray().expand_dims(location=[j], axis=1))
            # store decomposition model results
            df.index.name = 'time'
            decomp_xds_list.append(df.to_xarray().expand_dims(location=[j], axis=1))
        self.master_correction_factors = xr.concat(cf_xda_list, dim='location')
        decomp_xds = xr.concat(decomp_xds_list, dim='location')
        self.decomposition_results = decomp_xds
        print("Applying master correction factors to self.solrad. Retrieve results from self.solrad_corrected.")
        xds = (self.solrad * self.master_correction_factors).to_dataset(name="solrad_corrected")
        self.solrad_corrected = xds.assign(solrad=self.solrad)

    def _extract_from_arrays(self, extract_as_points: bool = False):
        g = self.geoms.copy()
        geom_types = set(self.geoms.geometry.geom_type)
        if geom_types.issubset({"Polygon"}):
            if extract_as_points:
                g.geometry = g.geometry.centroid
                cf_e = self.corr_ras[["correction_factor"]].xvec.extract_points(g.geometry.centroid, x_coords="x",
                                                                             y_coords="y").compute()
                svf_e = self.corr_ras[["sky_view_factor"]].xvec.extract_points(g.geometry.centroid, x_coords="x",
                                                                           y_coords="y").compute()
            else:
                cf_e = self.corr_ras[["correction_factor"]].xvec.zonal_stats(g.geometry, x_coords="x", y_coords="y",
                                                                          stats="mean", method="exactextract").compute()
                svf_e = self.corr_ras[["sky_view_factor"]].xvec.zonal_stats(g.geometry, x_coords="x", y_coords="y",
                                                                        stats="mean", method="exactextract").compute()
        elif geom_types.issubset({"Point"}):
            cf_e = self.corr_ras[["correction_factor"]].xvec.extract_points(points=g.geometry, x_coords="x",
                                                                            y_coords="y").compute()
            svf_e = self.corr_ras[["sky_view_factor"]].xvec.extract_points(points=g.geometry, x_coords="x",
                                                                           y_coords="y").compute()
        else:
            raise ValueError(
                f"Unsupported or mixed geometry types found: {geom_types}. "
                "Provide either all Points or all Polygons.")

        cf_e = cf_e.assign_coords(geometry=g['geom_name'].to_numpy())
        svf_e = svf_e.assign_coords(geometry=g['geom_name'].to_numpy())
        e = xr.merge([cf_e, svf_e])

        self.extracted_correction_factors = e

    def _raster_centroid(self):
        y = (self.corr_ras["y"].min() + self.corr_ras["y"].max()) / 2.0
        x = (self.corr_ras["x"].min() + self.corr_ras["x"].max()) / 2.0
        centroid = gpd.GeoSeries([Point(x, y)], crs=5071).to_crs(epsg=4326)[0]
        return centroid

    def _location_order_check(self):
        # check and reorder self.solrad to match self.geoms
        target_order = list(self.geoms["geom_name"])
        if list(self.solrad.location) == target_order:
            pass
        else:
            warnings.warn("self.solrad locations and self.geoms['geom_name'] do not match. Reordering now.",
                          UserWarning)
            self.solrad = self.solrad.sel(location=target_order)
        # check and reorder self.extracted_correction_factors to match self.geoms
        if list(self.extracted_correction_factors.geometry) == target_order:
            pass
        else:
            warnings.warn("self.extracted_correction_factors and self.geoms['geom_name'] do not match. Reordering now.",
                          UserWarning)
            self.extracted_correction_factors = self.extracted_correction_factors.sel(geometry=target_order)
        # check and reorder self.extracted_correction_factors to match self.geoms
        if list(self.sequenced_correction_factors.columns) == target_order:
            pass
        else:
            warnings.warn(
                "self.solrad locations and self.sequenced_correction_factors.columns do not match. Reordering now.",
                UserWarning)
            self.sequenced_correction_factors = self.sequenced_correction_factors[
                target_order]

    def _define_downscale_timesteps(self):
        time_ind = self.solrad.to_pandas().index
        self._decomposition_times = pd.date_range(start=time_ind.min(), end=time_ind.max() + pd.Timedelta(days=1),
                              freq='5min', tz='America/Phoenix', inclusive='left')

    def _define_downscale_points(self):
        geoms_4326 = self.geoms.to_crs(4326)
        if geoms_4326.geom_type.isin(['Polygon']).any():
            geoms_4326['geometry'] = geoms_4326.centroid
        self._decomposition_points = geoms_4326

    def _downscale_daily_ghi(self, sr: xr.DataArray, pnt: Point) -> pd.DataFrame:
        location = Location(pnt.y, pnt.x, altitude=sr['elev'].values)
        # scale daily solrad to 5 minute
        clearsky_5m = location.get_clearsky(self._decomposition_times, model='ineichen')
        ghi_cs_mean = clearsky_5m['ghi'].resample('D').mean()
        scaling = pd.Series((sr.to_series() / ghi_cs_mean.values), index=ghi_cs_mean.index).clip(lower=0.0,
                                                                                                 upper=1.2)
        scaling_5m = scaling.reindex(self._decomposition_times, method='ffill')
        scaled_ghi_5m = clearsky_5m['ghi'] * scaling_5m
        # decomposition model and calculate horizonal direct
        solar_pos = location.get_solarposition(self._decomposition_times)
        erbs_out = erbs_driesse(ghi=scaled_ghi_5m, zenith=solar_pos['apparent_zenith'],
                                datetime_or_doy=self._decomposition_times.dayofyear)
        decomp_df = pd.DataFrame({'ghi': scaled_ghi_5m, 'dni': erbs_out['dni'], 'dhi': erbs_out['dhi']})
        decomp_df['bhi'] = (decomp_df['dni'] * np.cos(np.radians(solar_pos['apparent_zenith']))).clip(lower=0.0)
        return decomp_df


def sunpos_timeseries(lat: float,
                      lon: float,
                      start: str,
                      end: str,
                      freq: str = '1min',
                      timezone: int = -7,
                      return_julian: bool = False):
    """
    Args:
        lat: latitude projected in EPSG:4326
        lon: longitude projected in EPSG:4326
        start:
        end:
        freq:
        timezone:

    Returns:
    """

    # dates = pd.date_range(start, end, freq=freq, tz='UTC')
    dates = pd.date_range(start, end, freq=freq, tz='America/Phoenix')
    jd = insol.julian_day(dates.year.values, dates.month.values, dates.day.values, dates.hour.values,
                          dates.minute.values)
    dayl = insol.daylength(lat, lon, jd, timezone)
    sunrise = dayl[0, :]
    sunset = dayl[1, :]
    shour = dates.hour.values + (dates.minute.values / 60.0) + (dates.second.values / 3600.0)
    day_hr_idx = np.where((sunrise < shour) & (sunset > shour))
    sv = insol.sunvector(jd, lat, lon, timezone)
    sp = insol.sunpos(sv)
    azi = sp[0]
    zen = sp[1]
    df = pd.DataFrame({'date': dates, 'zenith': zen, 'azimuth': azi})
    if return_julian:
        df['julian_day'] = jd
    df = df.loc[day_hr_idx[0], :]
    df = df.reset_index().drop(columns='index')

    return df

def inv_sun_angles(sp):
    inv_az = (sp[0] + 180) % 360
    inv_zen = 90 - sp[1]
    return np.array([inv_az, inv_zen])

def pyramid(n):
    r = np.arange(n)
    d = np.minimum(r, r[::-1])
    return np.outer(d, d)

# This was adapted from the FORTRAN function included with the R - insoply package.
# Keep for now
def doshade(dem, sv, res):
    """
    Function to compute terrain shading for a given sun position.
    :param dem: np.ndarray - an elevation array from a DEM
    :param sv: np.array - an array of length 3 representing x, y, z unit vector coordinates of the sun
    :param res: float - DEM resolution
    :return: np.array - Essentially a boolean array of no shade (1) and shade (0)
    """

    sunvec = sv  # from sunvector R function
    dl = res
    sunvec = Vector(np.array(sunvec).flatten()) # could probably do this under the insolpy.sunvector() func
    sombra = np.ones(dem.shape)
    vectororigin = np.zeros(3)
    nrows = dem.shape[0]
    ncols = dem.shape[1]

    inversesunvector = Vector(-sunvec.v / np.max(np.abs([sunvec.x, sunvec.y])))

    sp = insol.sunpos(sv)
    inv_sp = inv_sun_angles(sp)
    normalsunvector = Vector(np.array(insol.normalvector(inv_sp[1], inv_sp[0])).flatten())

    casx = int(1e6 * sunvec.x)
    casy = int(1e6 * sunvec.y)
    if casx < 0:
        f_i = 0
    else:
        f_i = ncols - 1

    if casy < 0:
        f_j = 0
    else:
        f_j = nrows - 1

    j = f_j
    # print("Doing columns")
    for i in range(ncols):
        n = 0
        zcompare = -1e13
        while n >= 0:
            dx = inversesunvector.x * n
            dy = inversesunvector.y * n
            idx = int(i + dx)
            jdy = int(j + dy)
            if ((idx < 0) | (idx > ncols - 1)) | ((jdy < 0) | (jdy > nrows - 1)):
                # print("i While break at n={0}".format(n))
                break
            vectororigin[0] = dx * dl
            vectororigin[1] = dy * dl
            vectororigin[2] = dem[jdy, idx]
            zprojection = np.dot(vectororigin, normalsunvector.v)
            # x_int[jdy, idx] = vectororigin[0]
            # y_int[jdy, idx] = vectororigin[1]
            # zint[jdy, idx] = vectororigin[2]
            # zproj[jdy, idx] = zprojection
            if np.isnan(zprojection):
                sombra[jdy, idx] = np.nan
            elif zprojection < zcompare:
                sombra[jdy, idx] = 0
            else:
                zcompare = zprojection

            n = n + 1

    i = f_i
    # print("Doing rows")
    for j in range(nrows):
        n = 0
        zcompare = -1e13
        while n >= 0:
            dx = inversesunvector.x * n
            dy = inversesunvector.y * n
            idx = int(i + dx)
            jdy = int(j + dy)
            if ((idx < 0) | (idx > ncols - 1)) | ((jdy < 0) | (jdy > nrows - 1)):
                # print("j While break at n={0}".format(n))
                break
            vectororigin[0] = dx * dl
            vectororigin[1] = dy * dl
            vectororigin[2] = dem[jdy, idx]
            zprojection = np.dot(vectororigin, normalsunvector.v)
            # x_int[jdy, idx] = vectororigin[0]
            # y_int[jdy, idx] = vectororigin[1]
            # zint[jdy, idx] = vectororigin[2]
            # zproj[jdy, idx] = zprojection
            if np.isnan(zprojection):
                sombra[jdy, idx] = np.nan
            elif zprojection < zcompare:
                sombra[jdy, idx] = 0
            else:
                zcompare = zprojection

            n = n + 1

    return sombra

# to be safe, make sure all inputs are float64
@jit(nopython=True)
def fast_doshade(dem: np.ndarray, sp: np.ndarray, res: float):

    dem = dem.astype(np.float64)
    rads = np.radians(sp)
    nvx = np.sin(rads[0]) * np.sin(rads[1])
    nvy = -np.cos(rads[0]) * np.sin(rads[1])
    nvz = np.cos(rads[1])
    sunvec = np.array([nvx, nvy, nvz])
    dl = res
    sombra = np.ones(dem.shape)
    vectororigin = np.zeros(3)
    nrows = dem.shape[0]
    ncols = dem.shape[1]

    inversesunvector = -sunvec / np.max(np.abs(np.array([sunvec[0], sunvec[1]])))

    inv_az = (sp[0] + 180) % 360
    inv_zen = 90 - sp[1]
    inv_sp = np.array([inv_az, inv_zen])
    radsinv = np.radians(inv_sp)
    invvx = np.sin(radsinv[0]) * np.sin(radsinv[1])
    invvy = -np.cos(radsinv[0]) * np.sin(radsinv[1])
    invvz = np.cos(radsinv[1])
    normalsunvector = np.array([invvx, invvy, invvz])

    casx = np.trunc(1e6 * sunvec[0])
    casy = np.trunc(1e6 * sunvec[1])
    if casx < 0:
        f_i = 0
    else:
        f_i = ncols - 1

    if casy < 0:
        f_j = 0
    else:
        f_j = nrows - 1

    j = f_j
    for i in range(ncols):
        n = 0
        zcompare = -1e13
        while n >= 0:
            dx = inversesunvector[0] * n
            dy = inversesunvector[1] * n
            idx = int(i + dx)
            jdy = int(j + dy)
            if ((idx < 0) | (idx > ncols - 1)) | ((jdy < 0) | (jdy > nrows - 1)):
                break
            vectororigin[0] = dx * dl
            vectororigin[1] = dy * dl
            vectororigin[2] = dem[jdy, idx]
            zprojection = np.dot(vectororigin, normalsunvector)
            if np.isnan(zprojection):
                sombra[jdy, idx] = np.nan
            elif zprojection < zcompare:
                sombra[jdy, idx] = 0
            else:
                zcompare = zprojection

            n = n + 1

    i = f_i
    for j in range(nrows):
        n = 0
        zcompare = -1e13
        while n >= 0:
            dx = inversesunvector[0] * n
            dy = inversesunvector[1] * n
            idx = int(i + dx)
            jdy = int(j + dy)
            if ((idx < 0) | (idx > ncols - 1)) | ((jdy < 0) | (jdy > nrows - 1)):
                break
            vectororigin[0] = dx * dl
            vectororigin[1] = dy * dl
            vectororigin[2] = dem[jdy, idx]
            zprojection = np.dot(vectororigin, normalsunvector)
            if np.isnan(zprojection):
                sombra[jdy, idx] = np.nan
            elif zprojection < zcompare:
                sombra[jdy, idx] = 0
            else:
                zcompare = zprojection

            n = n + 1

    return sombra

def shade_at_points(dem: np.ndarray,
                    dem_res: float,
                    xcoords: np.ndarray,
                    ycoords: np.ndarray,
                    transform: Affine,
                    sunvec: np.ndarray):
    """

    Args:
        dem:
        dem_res:
        xcoords:
        ycoords:
        transform:
        sunvec:

    Returns:

    """
    if len(xcoords) != len(ycoords):
        raise ValueError("The coordinate arrays do not match.")

    if sunvec.shape[0] != len(xcoords):
        raise ValueError("The number of sunvectors does not match the number of points.")

    irow, jcol = rio.transform.rowcol(transform, xcoords, ycoords)

    shd_locs = []
    for i in range(len(xcoords)):
        xv = sunvec[i,0]
        yv = sunvec[i,1]
        zv = sunvec[i,2]
        nrows, ncols = dem.shape
        ray_ln = np.max(np.array(dem.shape))
        d = np.sqrt(np.sqrt(1) / (xv ** 2 + yv ** 2))
        dr = np.arange(0, ray_ln, d)
        xr = (dr * xv).astype(np.int32)
        yr = (dr * yv).astype(np.int32)
        zr = dr * dem_res * zv

        zorigin = dem[irow[i], jcol[i]]
        xis = xr + irow[i]
        yjs = yr + jcol[i]
        zproj = zr + zorigin
        lnmsk = np.where(((xis > 0) & (xis < ncols - 1)) & ((yjs > 0) & (yjs < nrows - 1)))
        xi_clp = xis[lnmsk[0]]
        yj_clp = yjs[lnmsk[0]]
        z_ext = dem[yj_clp, xi_clp]

        zdiff = zproj[lnmsk[0]] - z_ext

        if (zdiff < 0).any():
            shd = 0.0
        else:
            shd = 1.0

        shd_locs.append(shd)

    return np.array(shd_locs)

def doshade_points(raster: str | Path | Dem,
                   geom: gpd.GeoDataFrame,
                   dttimes: datetime | pd.Timestamp | pd.DatetimeIndex | None = None,
                   sunpos: tuple | np.ndarray = (45.0, 315.0),
                   timezn: int | float = -7):

    if isinstance(raster, (str, Path)):
        r = Dem.load_raster(raster)
        datarray = r.data
        data_res = r.resolution[0]
        transform = r.transform
        bounds = r.bounds
    else:
        datarray = raster.data
        data_res = raster.resolution[0]
        transform = raster.transform
        bounds = raster.bounds

    if ((geom.geometry.x < bounds.left).any()) or ((geom.geometry.x > bounds.right).any()) or ((geom.geometry.y < bounds.bottom).any()) or ((geom.geometry.y > bounds.top).any()):
        raise ValueError("An input point is not within the bounds of the raster dataset.")

    if (geom.geom_type != 'Point').any():
        raise AttributeError("One of the input geometries is not of geom_type POINT.")

    gwgs84 = geom.to_crs(4326)
    glat = gwgs84.geometry.y.values
    glon = gwgs84.geometry.x.values
    gx = geom.geometry.x.values
    gy = geom.geometry.y.values

    if isinstance(dttimes, (datetime, pd.Timestamp)):
        print("Dates have been provided, using dates over sun position argument.")
        jd = insol.julian_day(dttimes.year, dttimes.month, dttimes.day, dttimes.hour, dttimes.minute, dttimes.second)
        dayl = insol.daylength(glat, glon, jd, timezn)
        sunrise = dayl[0, :]
        sunset = dayl[1, :]
        shour = dttimes.hour + (dttimes.minute / 60.0) + (dttimes.second / 3600.0)
        sv = insol.sunvector(jd, glat, glon, timezn).T
        shd = shade_at_points(datarray, data_res, gx, gy, transform, sv)
        shd = np.where((sunrise < shour) & (sunset > shour), shd, 0.0)
        shdarray = np.array([shd])

    elif isinstance(dttimes, pd.DatetimeIndex):
        print("Dates have been provided, using dates over sun position argument.")
        jds = insol.julian_day(dttimes.year.values, dttimes.month.values, dttimes.day.values, dttimes.hour.values, dttimes.minute.values, dttimes.second.values)
        shd_arrs = []
        for n, d in enumerate(jds):
            dayl = insol.daylength(glat, glon, d, timezn)
            sunrise = dayl[0,:]
            sunset = dayl[1,:]
            shour = dttimes.hour.values[n] + (dttimes.minute.values[n] / 60.0) + (dttimes.second.values[n] / 3600.0)
            sv = insol.sunvector(d, glat, glon, timezn).T
            shd = shade_at_points(datarray, data_res, gx, gy, transform, sv)
            shd = np.where((sunrise < shour) & (sunset > shour), shd, 0.0)
            shd_arrs.append(shd)
        shdarray = np.array(shd_arrs)
    else:
        if isinstance(sunpos, tuple):
            sunpos = np.array([sunpos])
            sunvecs = np.array(insol.normalvector(sunpos[:,0], sunpos[:,1]))

        sunvecs = insol.normalvector(sunpos[:,0], sunpos[:,1]).T
        shd_arrs = []
        for s in sunvecs:
            sv = np.tile(s, (len(gx), 1))
            shd = shade_at_points(datarray, data_res, gx, gy, transform, sv)
            shd_arrs.append(shd)
        shdarray = np.array(shd_arrs)

    return shdarray

# TODO - convert this function into doshade_polygon() maybe?, get raster cell centers within each polygon and run the
#   shade at points function for all points in each polygon. Might be better to just use zonal stats.
# def doshade_geometry(raster: str | Path | Dem,
#                      geom: gpd.GeoDataFrame,
#                      sun_vector: np.ndarray,
#                      poly_output: str = 'scalar'):
#     """
#     Application of the insolpy.doshade() function for a point or polygon geometry calculated using 1D vectors from
#     the geometry point(s) to see if terrain is shading those point(s).
#     :param raster: a rioxarray.DataArray or rioxarray.Dataset of elevation in a projected CRS. Must include a transform
#     attribute (DataArray.rio.transform()).
#     :param geom: a geopandas.GeoDataFrame of a point or polygon area of interest to calculate shading. This should be a
#     GeoDataFrame with only 1 row, if it has more the function will only compute shading for the first entry in the
#     dataframe. Must have matching CRS as 'raster' input.
#     :param sun_vector: numpy.array of a unit vector representing the sun direction (x,y,z). This is the output from
#     the insolpy.sunvector() or insolpy.normalvector() functions.
#     :param poly_output: str - 'scalar' for a scalar output which averages all cells in the target polygon, or
#     'raster' for a rioxarray.DataArray of shading (the polygon is represented as a raster.
#     :return: scalar or rioxarray.DataArray of shading factor (1=not shaded, 0=shaded)
#     """
#     # raster is a rioxarray DataArray or Dataset of elevation
#     # assumes raster and geom are in the same crs
#     # geom is a geopandas.GeoDataFrame
#     g = geom.geometry.iloc[0]
#     datarray = raster.sel(band=1).data
#     data_res = raster.rio.resolution()[0]
#     transform = raster.rio.transform()
#
#     xv = sun_vector[0]
#     yv = sun_vector[1]
#     zv = sun_vector[2]
#     nrows, ncols = datarray.shape
#     ray_ln = np.max(datarray.shape)
#     d = np.sqrt(np.sqrt(1) / (xv ** 2 + yv ** 2))
#     dr = np.arange(0, ray_ln, d)
#     xr = (dr * xv).astype(int)
#     yr = (dr * yv).astype(int)
#     zr = dr * data_res * zv
#
#     if g.geom_type == 'Point':
#         origin = rio.transform.rowcol(transform, g.x, g.y)
#         zorigin = datarray[origin[0], origin[1]]
#         xis = xr + origin[1]
#         yjs = yr + origin[0]
#         zproj = zr + zorigin
#         lnmsk = np.where(((xis > 0) & (xis < ncols - 1)) & ((yjs > 0) & (yjs < nrows - 1)))
#         xi_clp = xis[lnmsk[0]]
#         yj_clp = yjs[lnmsk[0]]
#         z_ext = datarray[yj_clp, xi_clp]
#
#         zdiff = zproj[lnmsk[0]] - z_ext
#
#         if (zdiff < 0).any():
#             shd = 0.0
#         else:
#             shd = 1.0
#
#     elif g.geom_type == 'Polygon':
#         clipped = raster.rio.clip(geom.geometry.values, geom.crs, drop=False)
#         origins = np.where(~np.isnan(clipped.sel(band=1).data))
#         zorigins = datarray[origins[0], origins[1]]
#         xos = origins[1][None, :]
#         yos = origins[0][None, :]
#         xros = np.tile(xr, (origins[1].shape[0], 1)).T  # depends on sv
#         xis = (xos + xros)
#         yros = np.tile(yr, (origins[1].shape[0], 1)).T # depends on sv
#         yjs = (yos + yros)
#         xboo = ((xis > 0) & (xis < ncols - 1)).all(axis=1)
#         xmsk_sz = xboo[xboo].shape[0]
#         xboo = np.tile(xboo, (xis.shape[1], 1)).T
#         yboo = ((yjs > 0) & (yjs < nrows - 1)).all(axis=1)
#         ymsk_sz = yboo[yboo].shape[0]
#         yboo = np.tile(yboo, (yjs.shape[1], 1)).T
#         lnmsk = np.logical_and(xboo, yboo)
#         msk_rows = np.min([xmsk_sz, ymsk_sz])
#         msk_cols = lnmsk.shape[1]
#         xi_clp = xis[lnmsk]
#         yj_clp = yjs[lnmsk]
#         z_ext = datarray[yj_clp, xi_clp]
#         z_ext = z_ext.reshape((msk_rows, msk_cols))
#         zproj = zorigins[None, :] + np.tile(zr, (zorigins.shape[0], 1)).T
#         zdiff = zproj[lnmsk].reshape((msk_rows, msk_cols)) - z_ext
#         shdf = np.where((zdiff < 0).any(axis=0), 0.0, 1.0)
#
#         if poly_output == 'scalar':
#             shd = np.nanmean(shdf)
#         elif poly_output == 'raster':
#             shd = clipped.sel(band=1).rename('shade_factor')
#             shd.data[origins[0], origins[1]] = shdf
#             shd.attrs = {'units': '1=not shaded, 0=shaded'}
#             shd = shd[np.min(origins[0]):np.max(origins[0] + 1), np.min(origins[1]):np.max(origins[1] + 1)]
#         else:
#             print("poly_output argument is not recognized, choose 'scalar' or 'raster'")
#             shd = None
#
#     else:
#         print("Geometry type given is not compatible.")
#         shd = None
#
#     return shd

def hillshade_points(raster: str | Path | Dem,
                     geom: gpd.GeoDataFrame,
                     dttimes: datetime | pd.Timestamp | pd.DatetimeIndex | None = None,
                     sunpos: tuple | np.ndarray = (45.0, 315.0),
                     timezn: int | float = -7):
    """

    Args:
        raster:
        geom:
        dttimes:
        sunpos:
        timezn:

    Returns:

    """
    if isinstance(raster, (str, Path)):
        r = Dem.load_raster(raster)
        datarray = r.data
        data_res = r.resolution[0]
        transform = r.transform
        bounds = r.bounds
    else:
        datarray = raster.data
        data_res = raster.resolution[0]
        transform = raster.transform
        bounds = raster.bounds

    if ((geom.geometry.x < bounds.left).any()) or ((geom.geometry.x > bounds.right).any()) or ((geom.geometry.y < bounds.bottom).any()) or ((geom.geometry.y > bounds.top).any()):
        raise ValueError("An input point is not within the bounds of the raster dataset.")

    if (geom.geom_type != 'Point').any():
        raise AttributeError("One of the input geometries is not of geom_type POINT.")

    gwgs84 = geom.to_crs(4326)
    glat = gwgs84.geometry.y.values
    glon = gwgs84.geometry.x.values
    gx = geom.geometry.x.values
    gy = geom.geometry.y.values
    irow, jcol = rio.transform.rowcol(transform, gx, gy)

    if isinstance(dttimes, (datetime, pd.Timestamp)):
        print("Dates have been provided, using dates over sun position argument.")
        jd = insol.julian_day(dttimes.year, dttimes.month, dttimes.day, dttimes.hour, dttimes.minute, dttimes.second)
        dayl = insol.daylength(glat, glon, jd, timezn)
        sunrise = dayl[0, :]
        sunset = dayl[1, :]
        shour = dttimes.hour + (dttimes.minute / 60.0) + (dttimes.second / 3600.0)
        sv = insol.sunvector(jd, glat, glon, timezn).T
        hs_arr = []
        for i in range(len(gx)):
            if (sunrise[i] < shour) & (sunset[i] > shour):
                garr = datarray[irow[i] - 1:irow[i] + 2, jcol[i] - 1:jcol[i] + 2]
                hs = insol.hillshading(garr, data_res, sv[i,:])
                hillshd = hs[1, 1]
            else:
                hillshd = 0.0
            hs_arr.append(hillshd)
        hsarray = np.array([hs_arr])
    elif isinstance(dttimes, pd.DatetimeIndex):
        print("Dates have been provided, using dates over sun position argument.")
        jds = insol.julian_day(dttimes.year.values, dttimes.month.values, dttimes.day.values, dttimes.hour.values, dttimes.minute.values, dttimes.second.values)
        hs_arr = []
        for n, d in enumerate(jds):
            dayl = insol.daylength(glat, glon, d, timezn)
            sunrise = dayl[0, :]
            sunset = dayl[1, :]
            shour = dttimes.hour.values[n] + (dttimes.minute.values[n] / 60.0) + (dttimes.second.values[n] / 3600.0)
            sv = insol.sunvector(d, glat, glon, timezn).T
            loc_arr = []
            for i in range(len(gx)):
                if (sunrise[i] < shour) & (sunset[i] > shour):
                    garr = datarray[irow[i] - 1:irow[i] + 2, jcol[i] - 1:jcol[i] + 2]
                    hs = insol.hillshading(garr, data_res, sv[i, :])
                    hillshd = hs[1, 1]
                else:
                    hillshd = 0.0
                loc_arr.append(hillshd)
            hs_arr.append(loc_arr)
        hsarray = np.array(hs_arr)
    else:
        if isinstance(sunpos, tuple):
            sunpos = np.array([sunpos])
            sunvecs = np.array(insol.normalvector(sunpos[:,0], sunpos[:,1]))

        sunvecs = insol.normalvector(sunpos[:,0], sunpos[:,1]).T
        hs_arr = []
        for s in sunvecs:
            sv = np.tile(s, (len(gx), 1))
            loc_arr = []
            for i in range(len(gx)):
                garr = datarray[irow[i] - 1:irow[i] + 2, jcol[i] - 1:jcol[i] + 2]
                hs = insol.hillshading(garr, data_res, sv[i, :])
                hillshd = hs[1, 1]
                loc_arr.append(hillshd)
            hs_arr.append(loc_arr)
        hsarray = np.array(hs_arr)

    return hsarray

# TODO: depricate this? Or alter to work on polygons but may be more efficient to just do raster and zonal stats for
#   larger polygons
# def hillshade_geometry(raster, geom, sun_vector, poly_output='scalar'):
#     """
#     Application of the insolpy.hillshading() function for a point or polygon geometry to define the angle adjustment
#     for solar radiation based on terrain slope and sun angle.
#     :param raster: a rioxarray.DataArray or rioxarray.Dataset of elevation in a projected CRS. Must include a transform
#     attribute (DataArray.rio.transform()).
#     :param geom: a geopandas.GeoDataFrame of a point or polygon area of interest to calculate shading. This should be a
#     GeoDataFrame with only 1 row, if it has more the function will only compute shading for the first entry in the
#     dataframe. Must have matching CRS as 'raster' input.
#     :param sun_vector: numpy.array of a unit vector representing the sun direction (x,y,z). This is the output from
#     the insolpy.sunvector() or insolpy.normalvector() functions.
#     :param poly_output: str - 'scalar' for a scalar output which averages all cells in the target polygon, or
#     'raster' for a rioxarray.DataArray of shading (the polygon is represented as a raster).
#     :return:
#     """
#     datarray = raster.sel(band=1).data
#     g = geom.geometry.iloc[0]
#     data_res = raster.rio.resolution()[0]
#     transform = raster.rio.transform()
#
#     if g.geom_type == 'Point':
#         origin = rio.transform.rowcol(transform, g.x, g.y)
#         garr = datarray[origin[0] - 1:origin[0] + 2, origin[1] - 1:origin[1] + 2]
#         cgarr = insol.cgrad(garr, data_res)
#         hs = insol.hillshading(cgarr, sun_vector)
#         hillshd = hs[1, 1]
#
#     elif g.geom_type == 'Polygon':
#         clipped = raster.rio.clip(geom.geometry.values, geom.crs)
#         clipped = clipped.sel(band=1)
#         garr = insol.cgrad(clipped.data, data_res)
#         HS = insol.hillshading(garr, sun_vector)
#
#         if poly_output == 'scalar':
#             hillshd = np.nanmean(HS)
#         elif poly_output == 'raster':
#             hillshd = clipped.rename('hillshade_factor')
#             hillshd.data = HS
#             hillshd.attrs = {'units': 'None'}
#         else:
#             print("poly_output argument is not recognized, choose 'scalar' or 'raster'")
#             hillshd = None
#
#     else:
#         print("Geometry type given is not compatible.")
#         hillshd = None
#
#
#     return hillshd

# TODO: need to adjust so that daily correction factors are based on the ratio of theoretical max radiation and the
#   terrain adjusted theoretical value
def dailyshade(dem_arr, res, lat, lon, timezone, start, end):
    """
    Computes average daily shading factor for every cell of a digital elevation model (DEM) for a range of dates.
    :param dem_arr: np.array - a DEM/raster dataset as an array
    :param res: float - resolution of the input DEM
    :param lat: float - decimal degree of a representative latitude for the DEM
    :param lon: float - decimal degree of a representative longitude for the DEM
    :param timezone: int - UTC offset of the DEM location
    :param start: str - date string formatted as "YYYY-MM-DD"
    :param end: str - date string formatted as "YYYY-MM-DD"
    :return: tuple - of a 3D numpy.array where axis=2 is time, and the associated list of days
    """

    start_d = datetime.strptime("{0}".format(start), "%Y-%m-%d")
    end_d = datetime.strptime("{0}".format(end), "%Y-%m-%d")
    tdiff = (end_d - start_d).days
    dates = [start_d + timedelta(days=x) for x in range(tdiff + 1)]
    tmzn = timezone

    shd_arrays = []
    for day in dates:
        dlday = day + timedelta(hours=12)
        midjd = insol.julian_day(dlday.year, dlday.month, dlday.day, dlday.hour, dlday.minute, dlday.second)
        day_len = insol.daylength(lat, lon, midjd, tmzn)
        day_arrays = []
        for h in np.linspace(day_len[0], day_len[1], int(day_len[2]), endpoint=True):
            hhours = int(h)
            hminutes = h * 60 % 60

            dayhr = day + timedelta(hours=hhours, minutes=hminutes)
            jd_dayhr = insol.julian_day(dayhr.year, dayhr.month, dayhr.day, dayhr.hour, dayhr.minute, dayhr.second)
            sv = insol.sunvector(dayhr, lat, lon, tmzn)
            sunp = insol.sunpos(sv)

            hsh = insol.hillshading(dem_arr, res, sv)
            shd = fast_doshade(dem_arr, insol.sunpos(sv), res=res)
            HS = hsh * shd

            day_arrays.append(HS)

        day_array = np.dstack(day_arrays)

        day_array = day_array.mean(axis=2)
        shd_arrays.append(day_array)

    return shd_arrays, dates

# TODO: Check, this may be depricated now that dates can be passed to doshade_points (polygon version will be the same)
# def dailyshade_geometry(raster, geom, timezone, start, end):
#     """
#     Computes average daily shading factor for an input geometry.
#     :param raster: a rioxarray.DataArray or rioxarray.Dataset of elevation (1 band) in a projected CRS.
#     Must include a transform attribute (DataArray.rio.transform()).
#     :param geom: a geopandas.GeoDataFrame of a point or polygon area of interest to calculate shading. This should be a
#     GeoDataFrame with only 1 row, if it has more the function will only compute shading for the first entry in the
#     dataframe. Must have matching CRS as 'raster' input.
#     :param timezone: int - UTC offset of the DEM location
#     :param start: str - date string formatted as "YYYY-MM-DD"
#     :param end: str - date string formatted as "YYYY-MM-DD"
#     :return: pandas.Series - of daily shading factors for the input geometry
#     """
#
#     start_d = datetime.strptime("{0}".format(start), "%Y-%m-%d")
#     end_d = datetime.strptime("{0}".format(end), "%Y-%m-%d")
#     tdiff = (end_d - start_d).days
#     dates = [start_d + timedelta(days=x) for x in range(tdiff + 1)]
#     tmzn = timezone
#     g = geom.geometry.iloc[0]
#     res = raster.rio.resolution()[0]
#
#     if g.geom_type == 'Point':
#         wgs_geom = geom.to_crs(4326)
#         lat = wgs_geom.geometry.y.iloc[0]
#         lon = wgs_geom.geometry.x.iloc[0]
#
#         shd_vals = []
#         for day in dates:
#             dlday = day + timedelta(hours=12)
#             midjd = JD(dlday)
#             day_len = daylength(lat, lon, midjd, tmzn)
#             hour_vals = []
#             for h in np.linspace(day_len[0], day_len[1], int(day_len[2]), endpoint=True):
#                 hhours = int(h)
#                 hminutes = h * 60 % 60
#
#                 dayhr = JD(day + timedelta(hours=hhours, minutes=hminutes))
#                 sv = sunvector(dayhr, lat, lon, tmzn)
#
#                 hsh = hillshade_geometry(raster, geom, sv, poly_output='scalar')
#                 shd = doshade_geometry(raster, geom, sv, poly_output='scalar')
#                 HS = hsh * shd
#
#                 hour_vals.append(HS)
#
#             day_array = np.array(hour_vals)
#
#             day_shd = day_array.mean()
#             shd_vals.append(day_shd)
#
#         shd_srs = pd.Series(shd_vals, index=pd.DatetimeIndex(dates))
#         shd_srs.name = 'shd_factor'
#
#     elif g.geom_type == 'Polygon':
#         datarray = raster.sel(band=1).data
#         data_res = raster.rio.resolution()[0]
#
#         cent = geom.centroid
#         cent_wgs = cent.to_crs(4326)
#         lat = cent_wgs.geometry.y.iloc[0]
#         lon = cent_wgs.geometry.x.iloc[0]
#
#         clipped = raster.rio.clip(geom.geometry.values, geom.crs, drop=False)
#         origins = np.where(~np.isnan(clipped.sel(band=1).data))
#         zorigins = datarray[origins[0], origins[1]]
#         xos = origins[1][None, :]
#         yos = origins[0][None, :]
#
#         shd_vals = []
#         for day in dates:
#             dlday = day + timedelta(hours=12)
#             midjd = JD(dlday)
#             day_len = daylength(lat, lon, midjd, tmzn)
#             hour_vals = []
#             for h in np.linspace(day_len[0], day_len[1], int(day_len[2]), endpoint=True):
#                 hhours = int(h)
#                 hminutes = h * 60 % 60
#
#                 dayhr = JD(day + timedelta(hours=hhours, minutes=hminutes))
#                 sv = sunvector(dayhr, lat, lon, tmzn)
#
#                 xv = sv[0]
#                 yv = sv[1]
#                 zv = sv[2]
#                 nrows, ncols = datarray.shape
#                 ray_ln = np.max(datarray.shape)
#                 d = np.sqrt(np.sqrt(1) / (xv ** 2 + yv ** 2))
#                 dr = np.arange(0, ray_ln, d)
#                 xr = (dr * xv).astype(int)
#                 yr = (dr * yv).astype(int)
#                 zr = dr * data_res * zv
#
#                 xros = np.tile(xr, (origins[1].shape[0], 1)).T  # depends on sv
#                 xis = (xos + xros)
#                 yros = np.tile(yr, (origins[1].shape[0], 1)).T  # depends on sv
#                 yjs = (yos + yros)
#                 xboo = ((xis > 0) & (xis < ncols - 1)).all(axis=1)
#                 xmsk_sz = xboo[xboo].shape[0]
#                 xboo = np.tile(xboo, (xis.shape[1], 1)).T
#                 yboo = ((yjs > 0) & (yjs < nrows - 1)).all(axis=1)
#                 ymsk_sz = yboo[yboo].shape[0]
#                 yboo = np.tile(yboo, (yjs.shape[1], 1)).T
#                 lnmsk = np.logical_and(xboo, yboo)
#                 msk_rows = np.min([xmsk_sz, ymsk_sz])
#                 msk_cols = lnmsk.shape[1]
#                 xi_clp = xis[lnmsk]
#                 yj_clp = yjs[lnmsk]
#                 z_ext = datarray[yj_clp, xi_clp]
#                 z_ext = z_ext.reshape((msk_rows, msk_cols))
#                 zproj = zorigins[None, :] + np.tile(zr, (zorigins.shape[0], 1)).T
#                 zdiff = zproj[lnmsk].reshape((msk_rows, msk_cols)) - z_ext
#                 shdf = np.where((zdiff < 0).any(axis=0), 0.0, 1.0)
#                 shd = np.nanmean(shdf)
#
#                 hsh = hillshade_geometry(raster, geom, sv, poly_output='scalar')
#                 HS = hsh * shd
#
#                 hour_vals.append(HS)
#
#             day_array = np.array(hour_vals)
#
#             day_shd = day_array.mean()
#             shd_vals.append(day_shd)
#
#         shd_srs = pd.Series(shd_vals, index=pd.DatetimeIndex(dates))
#         shd_srs.name = 'shd_factor'
#
#     else:
#         print("Geometry type input not supported.")
#         lat = None
#         lon = None
#         shd_srs = None
#
#     return shd_srs


