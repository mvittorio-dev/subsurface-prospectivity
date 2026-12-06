# Real-data sample: gold in north-central Nevada

A small, openly licensed dataset for the tutorial in [`docs/tutorial.md`](../../docs/tutorial.md).
It covers about 206 x 252 km of north-central Nevada (lon -117.8 to -115.3, lat 39.5 to 41.8),
which includes the Carlin, Battle Mountain-Eureka (Cortez) and Getchell areas. Everything here is
real public data; nothing is simulated. The synthetic basin in `prospectivity.synthetic` is separate
and is only used for the quick demo and the unit tests.

Total size is about 2.5 MB. All files were built on 2026-12-05 by
[`scripts/build_nevada_gold.py`](../../scripts/build_nevada_gold.py), which you can rerun to check
or update them.

## Files

| File | Contents | CRS |
|---|---|---|
| `evidence.tif` | 8 bands on a 2 km grid (126 rows x 103 columns), float32, NaN = no data. Band names are stored in the file. | EPSG:32611 (UTM 11N, m) |
| `mrds_gold.gpkg` | 1,550 MRDS records whose commodity list includes gold (`AU`), with site name, development status, commodity list and MRDS web link. Column `producer` = status is "Producer" or "Past Producer". | EPSG:4326 |
| `sgmc_units.parquet` | 5,718 geologic map polygons (simplified to about 100 m) with SGMC label, unit name, maximum age, main lithology and the simplified `lith_group` used here. GeoParquet for size; a GeoPackage of the same layer is about 8 MB. | EPSG:32611 |
| `sgmc_faults.parquet` | 13,990 mapped fault lines from SGMC (all line types whose description contains "fault"). | EPSG:32611 |
| `basemap.gpkg` | Natural Earth reference layers: `state_lines`, `roads`, `towns`, `lakes` (1:10m) and `states_west` (1:50m, for the locator inset). | EPSG:4326 |

GeoParquet opens in geopandas (`gpd.read_parquet`) and in QGIS 3.28 or later. To get a GeoPackage
for older desktop GIS: `python -c "import geopandas as g; g.read_parquet('sgmc_units.parquet').to_file('sgmc_units.gpkg')"`.

### Evidence bands

| Band | Meaning | How it was made |
|---|---|---|
| `bouguer_mgal` | Refined Bouguer gravity anomaly (mGal) | NOAA GRAV2022 beta, 1 arc-minute tiles, bilinear resampling to 2 km |
| `bouguer_hgm_mgal_per_km` | Horizontal gradient magnitude of the Bouguer anomaly (mGal/km) | Gradient of the 2 km grid after a light Gaussian smoothing (sigma = 1 cell). Highs mark density boundaries such as basin-bounding faults. |
| `mag_anomaly_nT` | Magnetic anomaly at a constant 4 km altitude (nT) | EMAG2v3 "UpCont" column, 2 arc-minute grid, bilinear to 2 km. At this resolution it shows regional, deep sources only. |
| `dist_fault_km` | Distance from the cell to the nearest cell crossed by a mapped fault (km); 0 = a fault crosses the cell | SGMC faults rasterised with all-touched cells, Euclidean distance transform |
| `dist_carbonate_km` | Distance to Paleozoic carbonate rock (km) | SGMC units of Paleozoic age whose lithology or name mentions limestone, dolostone/dolomite, marble or carbonate |
| `dist_intrusive_km` | Distance to intrusive rock (km) | SGMC units whose lithology or name mentions granite, granodiorite, diorite, monzonite, gabbro, hypabyssal, intrusive, pluton or stock |
| `young_basin_fill` | 1 = cell centre lies in Neogene or Quaternary clastic sediment (valley fill), else 0 | SGMC units of Neogene/Quaternary age with clastic main lithology |
| `lithodiversity_5km` | Number of distinct SGMC map units in a 5 x 5 km window around the cell centre | Units rasterised at 250 m; the measure follows Mihalasky & Bonham-Carter (2001) |

The `lith_group` classes are a deliberately coarse simplification for teaching. A real study would
use the full unit descriptions, stratigraphic position (for example lower-plate carbonate below the
Roberts Mountains thrust) and better structural data.

## Sources, licences and attribution

| Source | Used for | Licence | Access |
|---|---|---|---|
| U.S. Geological Survey, Mineral Resources Data System (MRDS); Mason & Arndt (1996), USGS Data Series 20, https://doi.org/10.3133/ds20 | training sites | US public domain | USGS ArcGIS feature service "Mineral Resources Data System (MRDS) - Compact Version" (owner USGS, `services.arcgis.com/v01gqwM5QqNysAAi`), queried 2026-12-05 |
| Horton, J. D., San Juan, C. A., & Stoeser, D. B. (2017). The State Geologic Map Compilation (SGMC) geodatabase of the conterminous United States. USGS Data Series 1052. https://doi.org/10.3133/ds1052 | geology, faults, lithodiversity | US public domain | ArcGIS feature services "State Geologic Map Compilation - Geology" and "- Structure" (`services2.arcgis.com/FiaPA4ga0iQKduv3`), queried 2026-12-05 |
| NOAA National Geodetic Survey, GRAV2022 beta refined Bouguer anomaly grid | gravity | CC0 1.0 (stated on the item). Beta product: NOAA says it is preliminary and may change. | Tiled image service `GRAV2022_beta_v0` (`tiledimageservices2.arcgis.com/C8EMgrsFcRFL6LrL`), LERC tiles, level 5 |
| Meyer, B., Saltus, R., & Chulliat, A. (2017). EMAG2v3: Earth Magnetic Anomaly Grid (2-arc-minute resolution), Version 3. NOAA NCEI. https://doi.org/10.7289/V5H70CVX | magnetics | NOAA data, not subject to copyright in the US | NumPy repackaging by B. Mather on Zenodo, https://doi.org/10.5281/zenodo.3245551 (CC BY 4.0) |
| Natural Earth (naturalearthdata.com), 1:10m and 1:50m cultural vectors | basemap | Public domain | GitHub mirror `nvkelso/natural-earth-vector` |

Please keep these attributions if you reuse the files. None of the providers endorse this project.

## Known limits of the sample

- MRDS is a compilation of records of very uneven age and quality. Locations can be off by hundreds
  of metres or more, some records duplicate others, and the "compact" service has no deposit-type
  field. The tutorial's training set keeps producers and past producers where gold is listed first
  and drops sites with "placer" in the name. It still mixes Carlin-type, epithermal vein, skarn and
  other gold deposits.
- A record means somebody found and reported something. Absence of a record does not mean absence
  of gold, especially under basin fill. See Step 8 of the tutorial.
- The magnetic grid (about 3.7 km node spacing, 4 km altitude) is far coarser than the aeromagnetic
  data a real program would use. The gravity grid is a beta release.
- Fault and geology lines come from state-scale compilations (regional, not mine-scale) and were simplified further here.
