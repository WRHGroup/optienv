# HEC-RAS storm drainage optimisation with Optienv (Davis example)

Multi-objective optimisation of a storm drainage system modelled with a HEC-RAS 7 pipe network coupled to a 2D
rain-on-grid surface, using HEC's Davis example project (`DavisStormSystem`, plan `p02`, "Full System ROM with Pump").
The model is in US customary units (feet, cfs, acres).

## Folder layout

```
hec_ras_pipes_davis/                 <- run optienv from here (results/ is written here)
├── run_davis.json                   <- Optienv run configuration
├── wrapper_config.json              <- HEC-RAS file names, sizes, costs, penalties
├── variable_declaration.csv         <- decision variables and bounds
├── objective_declaration.csv        <- objectives and their sense
├── README.md
└── hecras_model_davis/              <- model_dir: copied for every evaluation
    ├── wrapper_hecras_pipes.py      <- Optienv wrapper (search_and_apply_variables)
    ├── DavisStormSystem.prj         <- the HEC-RAS project files, next to the wrapper
    ├── DavisStormSystem.p02
    ├── DavisStormSystem.g02
    ├── DavisStormSystem.g02.hdf     <- holds the pipe network; the wrapper edits this file
    ├── DavisStormSystem.u01
    └── Terrain/                     <- needed: the geometry refers to .\Terrain\Terrain (1).hdf
```

Keep `hecras_model_davis/` as the untouched original model: Optienv copies it for every evaluation, and the wrapper
only ever edits the copy. Leave old results (`*.p02.hdf`), DSS output and backups out of it.

## Decision variables

| Variable | Bounds | Meaning |
|---|---|---|
| `trunk_size_steps` | -2 to 3.999 | Rounded down to an integer (-2 to 3). Every trunk conduit (the 22 with a Major Group in the model) moves this many sizes along `standard_sizes`, starting from the nearest standard size to its original diameter. |
| `lateral_size_steps` | -2 to 3.999 | The same for the other conduits. |
| `inlet_capacity_factor` | 0.5 to 3.0 | Multiplies the orifice area and weir length of the top inlet types used by the nodes. |

Moving every pipe of a group by the same number of sizes keeps the original size order, so no pipe becomes larger than
the one it drains into. Conduits modelled as "Instantaneous" are not changed. A variable left out of
`variable_declaration.csv` keeps the original design (0 steps, factor 1).

## Objectives

The wrapper writes these values to `objective_values.csv`; declare the ones to optimise in `objective_declaration.csv`.

| Name | Meaning |
|---|---|
| `flooded_area` | Area (acres) of 2D cells whose maximum water surface rises more than `flood_depth_threshold` (0.5 ft) above the cell's lowest point. Default objective. |
| `cost` | Sum over conduits of length x `pipe_cost_coefficient` x diameter^`pipe_cost_exponent`, plus `inlet_cost_per_node` x factor for every node with a top inlet. Default objective. The cost values are placeholders. |
| `low_flow_velocity` | Default objective, maximised. The `low_flow_velocity_percentile` (5th) percentile of the velocities at both ends of every pipe at every output time, keeping only the times when that pipe end carries flow: at least `flow_cutoff_fraction` (10%) of its own peak flow and at least `flow_cutoff_minimum` (0.1 cfs). Dry and trickle states are left out. It stands for how slow the flowing pipes get, the condition under which sediment settles. |
| `min_peak_velocity` | Lowest peak velocity of any pipe. Diagnostic only: some pipes, such as the one below a node without an inlet, carry almost no flow whatever the design. |
| `overflow_volume` | Volume (acre-feet) pushed from the pipes back onto the surface. |
| `nodes_above_ground` | Nodes whose water surface rises above the ground at any time. About 10 nodes are above ground from the very start of every run, before any rain, so treat this as a diagnostic. |
| `max_pipe_velocity` | Largest peak pipe velocity (ft/s), diagnostic; useful for checking scour limits. |
| `volume_error_percent` | HEC-RAS volume accounting error, diagnostic. |

## What the wrapper does in each evaluation

1. Reads the variables, writes the new pipe diameters and inlet sizes into the geometry HDF of the working copy
   (keeping the tables' own data types), and deletes the compiled pipe network tables so HEC-RAS must rebuild them.
2. Sets `Run HTab=-1` in the plan.
3. Runs `Ras.exe -c <project> <plan>` and waits until the results file is complete. HEC-RAS 7.0.2 rebuilds the pipe
   tables on this first run but stops before the simulation (it does not write the pipe network settings), so the
   wrapper deletes those results and runs the plan a second time. The first run takes a few seconds.
4. Checks that the run finished successfully, that the pipe diameters and inlet sizes stored with the results are the
   ones written for this evaluation, that the pipe tables were computed during this evaluation, and that the volume
   accounting error is within `maximum_volume_error_percent`.
5. Writes the objectives and diagnostics. If anything fails, it writes `penalty_values` for every objective instead of
   raising, so one failed design does not stop the search. HEC-RAS console output is saved in `hecras_run_log.txt`.

## Before the first run

1. Edit `wrapper_config.json`: the path to `Ras.exe` for HEC-RAS 7.0.2, the cost settings (placeholders), and the
   penalty values (keep them a little worse than any real result).
2. Shorten the simulation window in the plan. The rain falls in the first 7 hours and the flooding peaks at about
   6 hours, so a 12-hour window (`10JAN2000 1200` to `10JAN2000 2400`) keeps the peak and takes about a third of the
   36-hour run time. Check on one run that the flooded area is the same as with 36 hours.
3. Set the number of cores in the plan to suit the number of parallel workers (`-j`).
4. Work outside OneDrive or other synced folders: copy this folder to a local folder such as `C:\hecras_runs\` and run
   from there.
5. Optionally make a short trial run first (for example `"population_size": 4` and `"generations": 1`, `-j 1`).

## Running Optienv

From this folder, in the `optienv_hecras` environment:

```
optienv search -c run_davis.json --algo nsga3 --ref-parts 3 -j 1 --seed 7 --label-columns --checkpoint-every 1
```

The three default objectives work with NSGA-II; NSGA-III is designed for three or more objectives:
`--algo nsga3 --ref-parts 3` gives 10 reference directions, which suits the population of 20. At about
20-60 seconds per evaluation, 20 x 20 = 400 evaluations take roughly 2-7 hours with `-j 1`.

Working copies (`hecras_model_davis_<id>`) are created next to `hecras_model_davis` and deleted after each evaluation.
Do not use `--keep-work-on-error` for a full search (it keeps every copy). To stop a search, see "Stopping a search" in
the culvert example's README.

## Stopping a search

On Windows, Ctrl+C often does not stop a search that runs several workers (`-j 2` or more): the main process may
stop while the worker processes, and the HEC-RAS runs they started, carry on. Ctrl+Break (on laptops often
Ctrl+Fn+B or Ctrl+Fn+Pause) is more forceful and sometimes works. Otherwise, stop everything from a second
Command Prompt or Anaconda Prompt:

1. End Optienv and every process it started (its Python workers and their HEC-RAS runs). `/T` ends the whole
   process tree and `/F` forces it:

   ```
   taskkill /IM optienv.exe /T /F
   ```
3. Delete the leftover `hecras_model_<id>` folders next to `hecras_model`. Optienv deletes a working copy only when
   its evaluation ends normally.

A search stopped this way can be continued with `--resume-latest`, from the last checkpoint written by
`--checkpoint-every`. With `-j 1`, Ctrl+C usually works, which makes `-j 1` the easier choice for short test runs.

