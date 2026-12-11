### SNOTEL Snowpack Surrounding the Little Giant Fire in 2026

We wanted to know whether the snowpack near the Little Giant Fire that started in the Eastern Cascades region was unusual in water year 2026 (WY2026()). The fire was ignited by a lightning strike in July 2026 in the Chiwawa River drainage in Chelan County, Washington, near lake Chelan, in the Okanogan-Wenatchee National Forest. If the snow melted out early or never built up that much this year, then fuels would have likely had longer to dry before the fire, so we pulled the SNOTEL records for every station within 50 miles (arbitrary choice) of the ignition point and compared WY2026 with each station's own historical record. The variables we considered were snow water equivalent (SWE) (reported from stations) and meltout date (calculated from SWE data).

### Authors
Zach Piker and Jonny Rhudy

### AI Use Statement
Much of the code included in both the Python module and the Jupyter notebook file included was developed with Claude Opus 5.5 and Claude Fable 5.2.

### Included Files

`little_giant_snotel.ipynb` is the notebook used for all the calculations. It downloads the data, and does the analysis using the functions in the module, and makes all the figures and tables that we used in our report, including some additional ones.

`snowpack_tools.py` holds all the functions that the notebook calls. The notebook imports it at the top.

`requirements.txt` lists all of the Python packages you need.

### Running the Calculation Notebook

You will need Python 3.10 or newer for the notebook to run. 

All cells can be run from the run-all button. The first run downloads the full record for every SNOTEL station, so it might take up to a few minutes. Figures and CSV files end up in a new folder called `little_giant_snotel/`. The downloads from the notebook are also saved in `little_giant_snotel/cache/` so that later, you can load them in just a few seconds and it should still work if the NRCS server is down (this happened to use during the analysis).

The first code cell checks that the notebook and `snowpack_tools.py` are the same version and it will stop with a message if an older copy of the module ends up getting loaded. This was helpful during development, but is likely not very useful now.

You will not need an account or API key for any of the data. On Macos with Python from python.org, run `Install Certificates.command` once (in Applications,  Python 3.x) if you see any SSL certificate errors. The `contextily` package is only there to draw the topographic basemap if you want to have a nice map, and if it isn't installed the maps will just get a plain background instead.

### Setting the Settings

Everything you might want to change is in the second code cell after the imports.

| Setting | Default Setting | What it Controls |
|---|---|---|
| `FIRE_LATLON` | `(48.0162, -120.8466)` | Sets the ignition point. If you set it to `None`, the notebook will try to look the fire up in NIFC's WFIGS service. |
| `PERIMETER_FILE` | `None` | This is a fire perimeter file (GeoJSON, shapefile or KML) to draw instead of looking the perimeter up in WFIGS, which might be helpful if the server is down, and you have an old version cached or saved. |
| `FIRE_DATE` | `"2026-07-16"` | This is the fire date, which decides the fire year (this is WY2026 for the Little Giant Fire). |
| `RADIUS_MI` | `50.0` | This sets how far from the ignition point to look for stations, in miles. We picked 50 for our analysis, arbitrarily. |
| `MELT_SETTINGS` | 0.1 in, 7 days, 1 in, 10% | This sets the snow-free threshold, and the number of days in a row it has to hold in order to count, the smallest peak we'd accept, and how much of a season can be missing before it is excluded. |
| `MARK_STATION` | `"Trinity"` | The station that will be highlighted in all of the plots. Its record also sets the years that are used in the PCA. |
| `PCA_CENTER` | `"median"` | Whether to measure the anomalies of each station from their median or their mean before the PCA. |
| `PCA_SCALE` | `"iqr"` | This sets whether each station is then divided by its interquartile range, standard deviation (`"sd"`) or scaled median absolute deviation (`"mad"`) to measure the spread of the data. |
| `N_MODES` | `3` | This is how many PCA modes get their own maps and table rows, for our analysis we used 3 modes. |
| `FIG_DPI`, `MAP_DPI` | `300`, `400` | This is the resolution of the saved figures and maps. |
| `FONT_SCALE` | `1.4` | This sets how big the text is on every figure (1.0 is matplotlib's normal size). |
| `REFRESH` | `False` | If this is set to `True`, the notebook ignores the saved downloads and downloads everything again. |
| `TERRAIN_ZOOM` | `10` | This gives the detail of the elevation map, in its own cell (10 is about 100 m per pixel). |

If you want to try a different fire, change `FIRE_NAME`, `FIRE_STATE`, `FIRE_LATLON`, `FIRE_DATE` and `MARK_STATION`, and the rest should work out, though we did not test that functionality.

### How it Works

A water year is defined from October 1 to September 30, and takes the name of the year that it ends in. So for example WY2026 started on October 1, 2025.

For each station and water year, peak SWE is just the highest daily SWE that is recorded in the record of the station. Meltout date is the first day after the peak that starts a stretch of 7 days in a row with SWE at or below 0.1 in (default setting, can be changed), and a missing day counts as still having snow. We skip a year if its peak is under 1 in or if more than 10% of the days from October 1 to July 31 are missing. This is adapted from the approach in Serreze et al. (1999).

To compare stations that sit at very different elevations, each value is turned into an anomaly from that station's own median. For the meltout that means that the difference is in days, and for peak SWE it is a percentage, 100 x (peak SWE / median - 1). The median anomaly for all stations for a year is the median of those station anomalies, and we only use it when at least 3 stations reported that year.

The empirical CDFs use the Cunnane plotting position, defined by $p = \frac{(i - 0.4)}{(n + 0.2)}$, which tells you roughly how often a year as low (or as early) as WY2026 shows up in each record.

For the principal component analysis we used the years of the selected stations record (for us this was Trinity, WY2011 to WY2026), and only the stations that have a value in every one of those years are included in the PCA. Each station's series is centered on its median and divided by its interquartile range (this is like a z-score but with a lower sample size it might be better to use medians instead, because of outliers),

    a(i, t) = (x(i, t) - median of station i) / IQR of station i

and the years x stations matrix A is split with a singular value decomposition, $A = U D V^T$. The EOFs are the columns of V, and respresent the spatial weights at each of the stations for each water year. Each one is a map with one value per station, scaled to length 1. The principal components are $PC_k(t) = d_k u_k(t)$ with the singular values $d_k$, so they carry the strength of each mode through the singular value. Mode k explains a fraction $f_k = \frac{d_{k}^2}{\sum d_j^2}  $ of the variance, give or take $f_k \sqrt{(\frac{2}{N})}$ (North et al., 1982), where N is the number of years. The EOF signs are arbitrary, so we flipped each one (and its PC) so that its values added up to a positive number.

Because the modes add back up to the data, a station's anomaly in a given year can be split by the mode, and multiplying by the station's IQR puts each piece back into physical units (either days or inches of SWE):

    Δx_k = PC_k(year) × EOF_k(station) × IQR(station)

The notebook will print out this split for Trinity in WY2026 (if you select Trinity).

### Results of the Notebook

The notebook saves these csv files: `swe_daily.csv`, `meltout_dates.csv` and `station_metadata.csv`, along with a map of all the stations, the ignition point, and the search radius and fire perimeter, and a shaded-relief elevation map of the same area of the stations. It also makes the full SWE record, meltout date and peak SWE by year (with Trinity or chosen station highlighted), the network median anomalies by year, and empirical CDFs for each station and for the network as a whole. For the PCA, you get EOF maps and PC bar charts for each mode, side-by-side and stacked EOF/PC figures, and a plot of the variance explained by each mode with error bars as in North et al., 1982. A few tables are shown in the notebook itself, including: Trinity's (or chosen station, water year) WY2026 anomaly split by mode, which stations are dropped from the PCA and reason why for each, and the station metadata table, including which stations measure the soil moisture, in case you are interested in using that (though it is very limited).

### Data

SNOTEL data itself comes from the USDA Natural Resources Conservation Service through the Air and Water Database (AWDB) REST API, run by the National Water and Climate Center (https://wcc.sc.egov.usda.gov/awdbRestApi/). The daily SWE (`WTEQ`) record is downloaded using the `snotelpy` library, and soil moisture (`SMS`) is requested from the API directly.

The fire perimeter for the chosen fire comes from the National Interagency Fire Center's WFIGS Interagency Fire Perimeters layer (https://data-nifc.opendata.arcgis.com/). For us, the automated search didn't return the fire's point of origin, so the ignition point was entered by hand. The map backgrounds are the Esri World Topographic Map, and are implemented with the `contextily` library. The elevation map uses the free AWS Terrain Tiles (Mapzen/Tilezen, built mostly from USGS 3DEP data in the US), and you don't need a key for these.

Recent SNOTEL data are only provisional until NRCS reviews them, so the numbers for the last year or two might shift a little depending on when you run the notebook.

### Software

The code is written in Python and uses `snotelpy` (Voeller, 2026), `pandas` (McKinney, 2010), `NumPy` (Harris et al., 2020), `Matplotlib` (Hunter, 2007), and `requests`: `geopandas` and `contextily`.

### References

Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362. https://doi.org/10.1038/s41586-020-2649-2

Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90–95. https://doi.org/10.1109/MCSE.2007.55

McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference*, 56–61. https://doi.org/10.25080/Majora-92bf1922-00a

North, G. R., Bell, T. L., Cahalan, R. F., & Moeng, F. J. (1982). Sampling errors in the estimation of empirical orthogonal functions. *Monthly Weather Review*, 110(7), 699–706. https://doi.org/10.1175/1520-0493(1982)110<0699:SEITEO>2.0.CO;2

Serreze, M. C., Clark, M. P., Armstrong, R. L., McGinnis, D. A., & Pulwarty, R. S. (1999). Characteristics of the western United States snowpack from snowpack telemetry (SNOTEL) data. *Water Resources Research*, 35(7), 2145–2160. https://doi.org/10.1029/1999WR900090

Voeller, T. (2026). snotelpy (Version 0.2.2) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.20576743
