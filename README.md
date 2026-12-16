# SuPerPoV: Score and evolution of polar vortices via persistent homology

The goal of this project is to provide a constant-free method to study the classification and evolution of polar vortices. The details can be found in the paper "SuPerPoV: Score and evolution of polar vortices via
persistent homology", accessible at https://arxiv.org/pdf/2601.11386.

This repo contains a python script and folders containing scripts written by Jake Cordes. These scripts can be used to replicate the experiments from the above paper, but, more importantly, can be used on new data for future research. The data used in the experiments are available on Zenodo, https://doi.org/10.5281/zenodo.17903131

## Quick start

```bash
python -m pip install -r requirements.txt
python SuPerPoV.py
```

`SuPerPoV.py` is the program you run. It opens a window that asks for the date, the pressures and the folder with the data, then draws the plots. Everything else in this repo supports it.

## What's in this repo

| Path | What it is |
| --- | --- |
| `SuPerPoV.py` | **The main program**. Start here. |
| `superpov/` | The calculation engine the main program uses: `compute.py` (daily split and displacement scores), `persistence.py` (SuPerPoV's own persistent homology, so GUDHI is not needed) and `cache.py` (saves prepared data so later runs start faster). You don't need to open these to use SuPerPoV. |
| `Pre-Computed/` | Scores for every winter day 1960-2022 and scripts for comparisons and yearly plots. Not needed to compute scores. |
| `OldVersions/` | Earlier versions of the main program, kept for reference. |
| `tests/` | Automated checks: `python -m unittest discover -s tests` |
| `benchmarks/` | Speed and accuracy measurements of the engine. See [benchmarks/README.md](benchmarks/README.md). |

## Files

__SuPerPoV.py__: This is the main file of the project. Enter a given date, number of days before and a number of days after to be computed. The user will also be asked the following:
* What pressures to compute.
* What pressure to plot.
* The resolution for the data (how sparse the data is).
* If the user wants to have reversal of wind speed plotted.
* If the user wants all numeric values printed to the terminal.
* Where the data is: in or next to the SuPerPoV folder (the default), or a folder path you enter.
The output will be 5 plots: 2 showing the shape of the vortex for the entered date and pressure to plot. The remaining 3 plots will describe the height, split scores, and displacement scores over the days entered.<br>
<!--SuPerPoV_hPa_1.0.1.py: Enter a given date, number of days before and a number of days after. The output will be 5 plots: 3 showing the heights for the vortices (one for 10 hPa, one for 50 hPa, and one for 100 hPa), and the remaining 2 plots will describe the split scores, and displacement scores over the days entered, for 10 hPa, 50 hPa, and 100 hPa.<br>-->

OldVersions:<br>
This folder contains two scripts similar to the most updated version __SuPerPoV.py__.
There is a YouTube video describing the files in more detail, which can be found here: (https://www.youtube.com/watch?v=Vg8sULzG_Fw)

Pre-Computed:<br>
This folder contains two python scripts and a .txt file, and it is used for the comparison with previous method and for additional statistics, but it is not needed to compute the SuPerPov scores.<br>
proper_plot.py: This script outputs a scatter plot, comparing our method to previous methods. To run, Sp_Disp_Def_Sign_date.txt must be in the same folder.<br>
yearly_ratios_plot,py: Enter a given year, and this will output the displacement scores and split scores for an entire year. To run, Sp_Disp_Def_Sign_date.txt must be in the same folder.<br>
Sp_Disp_Def_Sign_date.txt: A giant array that has information for every winter day from 1960-2022, whose goal is to perform statistal analysis (such as average, median, and comparison) quickly.

# Usage:
**Requirements**
* Python 3.10 or newer. `python -m pip install -r requirements.txt` installs NumPy, SciPy, pandas, Matplotlib, geopy and Numba. GUDHI is no longer needed to run the program; the tests and benchmarks use it only to check the results. The exact versions used for the benchmarks are in [benchmarks/requirements.txt](benchmarks/requirements.txt).
* Tkinter, which comes with the standard Python installer on Windows and macOS.

**Installation**
* Download or clone this repo.
* Ensure Python and NumPy are installed on your system.
* To use the data set from the paper:
  + Download the dataset from Zenodo
  + Unzip the downloaded data files. Keep each pressure in its own folder named `gph_<pressure>hpa` (for example `gph_10hpa`).
  + Put those `gph_*` folders, and `u1060.txt` if you have it, either inside the SuPerPoV folder or next to it (in the folder that holds the SuPerPoV folder). Then leave "Data is in or next to the SuPerPoV folder" selected and SuPerPoV finds them on its own, whatever the SuPerPoV folder is called (for example `SuPerPoV-main` from a GitHub download):
    ```
    Next to it:                 Or inside it:
    Any folder/                 Any folder/
    ├── gph_10hpa/              └── SuPerPoV/
    ├── u1060.txt                   ├── SuPerPoV.py
    └── SuPerPoV/                   ├── gph_10hpa/
        └── SuPerPoV.py             └── u1060.txt
    ```
  + If the data is somewhere else, choose "Enter path manually" and paste the folder that contains the `gph_*` folders.
* To use your own data:
  + The script defaults to the geopotential height data having 46 latititudes (the data in the paper is all even latitudes from 0 to 90N) and 180 longitudes (the data in the paper is all even longitudes from 0 to 358). It can handle resolutions perfectly fine however, just enter in whatever the resolution is when prompted, or choose "Auto (detect from data)" to have SuPerPoV count the latitudes and longitudes in the data files.
  + If you want to use wind speed data, the file must be named "u1060.txt" and the there must be two columns in the wind speed data: one titled DATES and one titled SPEEDS.

**Running the Code**
From a command line, navigate to the directory containing the scripts (and data) and run:
```bash
python SuPerPoV.py
```

## Faster daily calculations on the CPU

The application shares a `DailyAnalyzer` across plotting, dates, and pressure
levels. It reads and validates each winter once, indexes dates directly, and
reuses the original triangulations. Daily persistence and scores are recomputed
from the requested field each time.

Persistence is computed by SuPerPoV's own code in `superpov/persistence.py`,
written for these flat triangulated surfaces: the loops around the vortex
become basins of triangles that merge as the height rises, which takes one sort
and one union-find pass. It needs neither GUDHI nor a compiler and runs the same
on Windows, macOS and Linux. With Numba installed (it is in `requirements.txt`)
that pass is compiled the first time it runs and cached in
`superpov/__pycache__`; without Numba the same code runs as plain Python, about
5x slower but still faster than GUDHI. Every bar is identical to GUDHI's, in
GUDHI's order, which `tests/test_persistence.py` and
`benchmarks/compare_homegrown.py` check.

`persistence.Diagram` also returns, for any bar, the basin of triangles it
encloses (`region(k)`) and the loop of edges around it (`cycle(k)`): a
representative cycle, ready to be drawn on a map.

The engine also runs without the window, one JSON line per date:

```bash
python -m superpov.compute --file gph_winter_1965.txt \
  --dates 1965-12-23 1966-04-30 --pressure 10
```

Run these from the top folder of the repo. `python superpov/compute.py ...`
also works.

The default `--method auto` uses the homegrown code (`--method homegrown`).
`--method direct` uses GUDHI ordinary persistence and `--method extended` the
original extended-persistence approach, both kept for comparisons and both
needing GUDHI. (An earlier optional C++ version of the homegrown pass was
retired in December 2026: the Numba version runs as fast and works on Windows.)
When the two longest polar loops have equal lifetimes, every method lists the
one with the higher low first, as GUDHI does, so the displacement score is the same.

Both the CLI and GUI store validated winter arrays and triangulations in
`.superpov-cache` under the working directory. Later launches reuse those files.
The cache contains numeric arrays and JSON, uses atomic writes, and invalidates
changed inputs or relevant dependency versions. Unavailable or corrupt cache
files are rebuilt when possible. It holds no completed scores. Each selected
winter uses about 12 MB at the standard resolution; disk entries remain until
you remove the cache directory. Eight winters are retained in memory per analyzer.

Use `--cache-dir PATH` to choose a CLI cache location, or `--no-disk-cache` to
keep preparation in memory only. The Python API defaults to in-memory caching:
`DailyAnalyzer(cache_dir=PATH)` explicitly enables persistence across launches.
The first query still pays for parsing, validation, and geometry preparation.

Measured in December 2026 on a Linux CPU (synthetic winters at the standard 46 x 180 grid): one day's persistence and scores take about **8 ms** with the homegrown code and Numba, 45 ms without Numba, and 60 ms with GUDHI. A 31-day window at all five pressures (155 days) takes 1.1 s, versus 9.4 s with GUDHI (5.1 s without Numba). A new launch pays about 0.3 s once to load Numba. On 3,630 days at five pressures every bar matched GUDHI exactly, and on 380 of those days the scores matched the original published function exactly. Earlier, on the 181 real winter days supplied then, the GUDHI engine took 78.9 ms per day and the original function 4.3 s for December 23.

The headless command prints one JSON result per date, including the selected
method and query time. Its query timer excludes process startup, initial module
imports, analyzer construction, and JSON output. Dependencies first imported
during a query are included, so an uncached CLI query can take longer than the
in-process benchmark with dependencies already loaded. The separate CLI
benchmark measures the entire process.

Input files must contain `# date`, `lev`, `lat`, `lon`, and `data` columns,
one pressure level per winter file, and complete regular latitude/longitude
grids ordered north-to-south and eastward. Use
`--resolution LATITUDES LONGITUDES` for another resolution.

See [the benchmark documentation](benchmarks/README.md) for measured speedups,
full-winter validation, mathematical references, reproducible commands, and
limitations. Keep the `superpov/` folder next to `SuPerPoV.py`.
