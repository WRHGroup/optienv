# HEC-RAS storm drainage optimisation with Optienv (Davis example)

Zone-based multi-objective optimisation of a storm drainage system modelled with a HEC-RAS 7 pipe network coupled to a
2D rain-on-grid surface, using HEC's Davis example project (`DavisStormSystem`, plan `p02`, "Full System ROM with
Pump"). The model is in US customary units (feet, cfs, acres).

## Folder layout

```
hec_ras_pipes_davis/                 <- run optienv from here (results/ is written here)
├── run_davis.json                   <- Optienv run configuration
├── wrapper_config.json              <- HEC-RAS file names, zones, sizes, costs, penalties
├── variable_declaration.csv         <- decision variables and bounds (10)
├── run_davis_trial.json             <- 4 candidates, 1 generation, for checking the set-up
├── objective_declaration.csv        <- objectives and their sense
├── zone_conduits.csv                <- zone of every conduit (for maps and checking)
├── zone_nodes.csv                   <- zone of every node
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

## Zones

The network is a tree draining to one outlet (`O13-SDS03`, the pump station). The wrapper divides it into zones from
the model itself, the same way every time:

- **Trunk zones**: conduits that share a `Major Group` label in the model, one zone per label in alphabetical order
  (`trunk_1` = "Major Group", `trunk_2` = "Major Group 2").
- **Branch zones**: a branch is a lateral conduit whose downstream node lies on the trunk or is the outlet, together
  with every conduit upstream of it. The network has 17 branches. They are ranked by total conduit length, and the
  `number_of_branch_zones` (6) longest become `branch_1` ... `branch_6`; the other 11 branches together form
  `branch_other`.
- **Nodes** belong to the zone of the conduit leaving them; the outlet belongs to the trunk zone that ends there.

| Zone | Conduits | Length (ft) | Nodes |
|---|---|---|---|
| trunk_1 | 11 | 11,553 | 11 |
| trunk_2 | 11 | 8,048 | 12 |
| branch_1 | 29 | 13,936 | 29 |
| branch_2 | 17 | 9,165 | 17 |
| branch_3 | 10 | 6,069 | 10 |
| branch_4 | 8 | 5,748 | 8 |
| branch_5 | 4 | 5,336 | 4 |
| branch_6 | 5 | 4,383 | 5 |
| branch_other | 37 | 16,422 | 37 |

`zone_conduits.csv` and `zone_nodes.csv` list the zone of every conduit and node, for example to colour the network
by zone in RAS Mapper or GIS. To regenerate them (for instance after changing `number_of_branch_zones`), run
`python hecras_model_davis\wrapper_hecras_pipes.py` from this folder.

## Decision variables (10)

| Variable | Bounds | Meaning |
|---|---|---|
| `size_steps_<zone>` (9) | -2 to 3.999 | Rounded down to an integer (-2 to 3). Every conduit in the zone moves this many sizes along `standard_sizes`, starting from the nearest standard size to its original diameter. |
| `inlet_factor` | 0.5 to 3.0 | Multiplies the orifice area and weir length of every top inlet type in the network (manholes, which take water only when surcharged, are left unchanged). |

A variable left out of `variable_declaration.csv` keeps the original design for its zone (0 steps, factor 1), so the
problem can be made smaller by deleting rows.

Two rules turn the proposed sizes into a buildable design:

1. **Size order**: going from upstream to downstream, a conduit smaller than the largest conduit draining into it is
   raised to that size.
2. **Cover and size order**: going from downstream to upstream, a conduit is limited to the largest standard size
   whose crown stays `minimum_cover` (1 ft) below the ground at both ends, and to the size of the conduit it drains
   into. A conduit whose original size already breaks the cover rule (5 do at 1 ft) may keep its original size.

The number of conduits changed by each rule is written as `pipes_raised_by_repair` and `pipes_lowered_by_limits`.
Optienv's history records the proposed variables, not the repaired sizes.

### Why one inlet factor

A factor per zone would need a separate top inlet type for each zone. HEC-RAS 7.0.2 stops without a message when
inlet types are added to the geometry HDF outside the program, so the inlets are scaled with one factor for the whole
network, by editing the existing inlet types in place.

## Objectives

The wrapper writes these values to `objective_values.csv`; declare the ones to optimise in `objective_declaration.csv`
(default: `flooded_area` and `cost` minimised, `low_flow_velocity` maximised).

| Name | Meaning |
|---|---|
| `flooded_area` | Area (acres) of 2D cells whose maximum water surface rises more than `flood_depth_threshold` (0.5 ft) above the cell's lowest point. |
| `cost` | Sum over conduits of length x `pipe_cost_coefficient` x diameter^`pipe_cost_exponent`, plus `inlet_cost_per_node` x the inlet factor of every node with a top inlet. The cost values are placeholders. |
| `low_flow_velocity` | The `low_flow_velocity_percentile` (5th) percentile of the velocities at both ends of every pipe at every output time, keeping only the times when that pipe end carries flow: at least `flow_cutoff_fraction` (10%) of its own peak flow and at least `flow_cutoff_minimum` (0.1 cfs). Maximised; high velocities can be screened afterwards with `max_pipe_velocity`. |
| `overflow_volume` | Volume (acre-feet) pushed from the pipes back onto the surface. |
| `nodes_above_ground` | Nodes whose water surface rises above the ground at any time. About 10 nodes are above ground from the start of every run, so treat this as a diagnostic. |
| `min_peak_velocity`, `max_pipe_velocity` | Lowest and highest peak pipe velocity (ft/s), diagnostics. |
| `volume_error_percent`, `pipes_raised_by_repair`, `pipes_lowered_by_limits` | Diagnostics. |

In the earlier tests (all pipes changed together), `low_flow_velocity` was 0.12 ft/s for the original design, 0.09 one
size larger and 0.05 about five sizes larger; the slowest flowing samples were almost all pipes running full behind
the pump-limited outlet. It is measured in the design storm; velocities under a frequent, smaller storm would follow
the usual self-cleansing criteria more closely.

## Before the first run

1. Edit `wrapper_config.json`: the path to `Ras.exe` for HEC-RAS 7.0.2, the cost settings (placeholders), and the
   penalty values (keep them a little worse than any real result; 0 for maximised objectives).
2. Check the set-up with a short trial: `optienv search -c run_davis_trial.json -j 1 --seed 7 --label-columns
   --keep-work-on-error > search_log.txt 2>&1`. Each evaluation should print "pipe network tables rebuilt" and
   "simulation finished successfully". Delete the kept working copies afterwards.
3. Shorten the simulation window in the plan. The rain falls in the first 7 hours and the flooding peaks at about
   6 hours, so a 12-hour window (`10JAN2000 1200` to `10JAN2000 2400`) keeps the peak at about a third of the 36-hour
   run time.
4. Set the number of cores in the plan to suit the number of parallel workers (`-j`).
5. Work outside OneDrive or other synced folders.
