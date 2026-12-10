# HEC-RAS culvert optimisation with Optienv

Multi-objective optimisation of a single-barrel circular culvert on a 2D SA/2D connection in HEC-RAS 6.6
(2D unsteady, restart-file start), using Optienv's NSGA-II or NSGA-III.

## Folder layout

```
hecras_culvert_example/              <- run optienv from here (results/ is written here)
├── run_culvert.json                 <- Optienv run configuration
├── wrapper_config.json              <- HEC-RAS file names, warm-up, materials, penalties
├── variable_declaration.csv         <- decision variables and bounds
├── objective_declaration.csv        <- objectives and their sense
├── README.md
└── hecras_model/                    <- model_dir: copied for every evaluation
    ├── wrapper_hecras.py            <- Optienv wrapper (search_and_apply_variables)
    ├── hec_ras_model.prj            <- your HEC-RAS project files go here, next to the wrapper
    ├── hec_ras_model.g03
    ├── hec_ras_model.g03.hdf
    ├── hec_ras_model.p04
    ├── hec_ras_model.u01
    └── restart_file.rst
```

Put the HEC-RAS project files directly in `hecras_model/`, in the same folder as `wrapper_hecras.py`. The HEC-RAS
file names in `wrapper_config.json` are relative to that folder.

## Before the first run

1. Edit `wrapper_config.json`:
   - `ras_executable`: path to `Ras.exe` for HEC-RAS 6.6 on your machine.
   - `project_file`, `plan_file`, `geometry_file`: your file names (currently `hec_ras_model.prj/.p04/.g03`).
   - `cost_coefficient` and `cost_exponent` per material: the current values are placeholders.
   - `warm_up_hours`: base-flow period at the start of the run (0.1667 h, i.e. 10 minutes, for the hydrograph that rises at 00:10).
2. Set the number of 2D solver cores in the plan to suit the number of parallel workers (see below).
3. Use a separate conda environment for Optienv and the wrapper, with every package installed by pip so NumPy and
   h5py are built for each other (see "Python environment" below).

## Python environment

In an Anaconda Prompt:

```
conda create -n optienv_hecras python=3.11
conda activate optienv_hecras
pip install optienv h5py
python -c "import numpy, h5py, optienv; print(numpy.__version__, h5py.__version__)"
```

Conda only provides Python here; pip installs Optienv, NumPy, h5py and the other dependencies together, so they are
compatible. Run `conda activate optienv_hecras` before every Optienv session. If you work from a local copy of
Optienv, use `pip install -e <path to optienv> h5py` instead of `pip install optienv h5py`.

## Running Optienv

From this folder:

```
optienv search -c run_culvert.json --algo nsga2 -j 2 --seed 7 --label-columns --checkpoint-every 1
```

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
