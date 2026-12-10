# loading necessary packages
import os
import csv
import json
import math
import time
import subprocess
import logging
import numpy as np
import h5py
logger = logging.getLogger(__name__)


class HecRasCulvertWrapper(object):
    """
    This class includes methods for applying culvert decision variables to a 2D unsteady HEC-RAS model, running the
    model, and extracting the objective values that Optienv expects in objective_values.csv.
    """

    def __init__(self, json_file, model_folder, *args, **kwargs):
        """
        Initialise a new HecRasCulvertWrapper object.

        Args:
            json_file: JSON-based document specifying the HEC-RAS files, the SA/2D connection, the culvert materials,
            and the constraint settings.

            model_folder: the per-evaluation working copy of the model directory created by Optienv.
        """
        super().__init__(*args, **kwargs)
        self.json_file = json_file
        self.model_folder = model_folder

    def load_data_from_json(self):
        """
        Loads the configuration JSON-based document assigned to self.json_file. Extracts the data from the JSON-based
        document and assign them to the file paths, the connection and flow area names, the materials, and the
        constraint settings.
        """
        data = os.path.normpath(os.path.join(os.getcwd(), self.json_file))
        self.json_file_directory = os.path.normpath(os.path.dirname(data))

        if isinstance(data, str):
            logging.info('Loading data from file: "{}"'.format(data))
            with open(data, "r") as f:
                loaded_file = json.load(f)

        # the HEC-RAS files live in the per-evaluation copy of the model folder, so their names are resolved against
        # self.model_folder rather than against the folder of the JSON file
        if loaded_file.get('project_file') is None:
            raise ValueError('project_file has not been found in the JSON file')
        self.project_file = os.path.normpath(os.path.join(self.model_folder, loaded_file.pop('project_file')))

        if loaded_file.get('plan_file') is None:
            raise ValueError('plan_file has not been found in the JSON file')
        self.plan_file = os.path.normpath(os.path.join(self.model_folder, loaded_file.pop('plan_file')))
        self.plan_hdf_file = self.plan_file + '.hdf'

        if loaded_file.get('geometry_file') is None:
            raise ValueError('geometry_file has not been found in the JSON file')
        self.geometry_file = os.path.normpath(os.path.join(self.model_folder, loaded_file.pop('geometry_file')))

        if loaded_file.get('ras_executable') is None:
            raise ValueError('ras_executable has not been found in the JSON file')
        self.ras_executable = os.path.normpath(loaded_file.pop('ras_executable'))

        if loaded_file.get('connection_name') is None:
            raise ValueError('connection_name has not been found in the JSON file')
        self.connection_name = loaded_file.pop('connection_name')

        if loaded_file.get('flow_area_name') is None:
            raise ValueError('flow_area_name has not been found in the JSON file')
        self.flow_area_name = loaded_file.pop('flow_area_name')

        if loaded_file.get('materials') is None:
            raise ValueError('materials has not been found in the JSON file')
        self.materials = loaded_file.pop('materials')

        if loaded_file.get('warm_up_hours') is None:
            print('warm_up_hours set to 0 hours. If you wish to change this default value, add warm_up_hours to the inputs provided in the JSON file')
            self.warm_up_hours = 0.0
        else:
            self.warm_up_hours = float(loaded_file.pop('warm_up_hours'))

        if loaded_file.get('maximum_run_minutes') is None:
            print('maximum_run_minutes set to 30 minutes. If you wish to change this default value, add maximum_run_minutes to the inputs provided in the JSON file')
            self.maximum_run_minutes = 30.0
        else:
            self.maximum_run_minutes = float(loaded_file.pop('maximum_run_minutes'))

        if loaded_file.get('maximum_volume_error_percent') is None:
            print('maximum_volume_error_percent set to 1.0 %. If you wish to change this default value, add maximum_volume_error_percent to the inputs provided in the JSON file')
            self.maximum_volume_error_percent = 1.0
        else:
            self.maximum_volume_error_percent = float(loaded_file.pop('maximum_volume_error_percent'))

        if loaded_file.get('penalty_values') is None:
            print('penalty_values set to 1e6 for every objective. If you wish to change this default value, add penalty_values to the inputs provided in the JSON file')
            self.penalty_values = {"max_headwater_elevation": 1e6, "peak_flow_through_crossing": 1e6,
                                   "max_outlet_velocity": 1e6, "cost": 1e6}
        else:
            self.penalty_values = loaded_file.pop('penalty_values')

    def setup(self):
        """
        Calls the load_data_from_json method to extract the information provided in the JSON-based document.
        """
        self.load_data_from_json()
        logger.info('Setting up HecRasCulvertWrapper based on the file: "{}"'.format(self.json_file))

    def read_variable_values(self):
        """
        Reads variable_values.csv written by Optienv in the model folder and returns a dictionary of decision variable
        names and values.
        """
        variable_values = {}
        with open(os.path.join(self.model_folder, "variable_values.csv"), "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                variable_values[str(row["Name"])] = float(row["Value"])
        return variable_values

    def read_geometry_lines(self):
        """
        Reads the HEC-RAS geometry file and returns its lines with their original line endings, so the file can be
        written back without changing anything other than the edited records.
        """
        with open(self.geometry_file, "r", encoding="latin-1", newline="") as f:
            lines = f.read().splitlines(keepends=True)
        return lines

    def find_connection_block(self, lines):
        """
        Takes the geometry lines and returns the first and last line indexes of the SA/2D connection block named
        self.connection_name.
        """
        block_start = None
        block_end = len(lines)
        for lx, line in enumerate(lines):
            if line.startswith("Connection="):
                name = line.split("=", 1)[1].split(",")[0].strip()
                if block_start is not None:
                    block_end = lx
                    break
                if name == self.connection_name:
                    block_start = lx
        if block_start is None:
            raise ValueError('connection {} has not been found in the geometry file'.format(self.connection_name))
        return block_start, block_end

    def read_culvert_record(self, lines):
        """
        Takes the geometry lines and returns the line index and fields of the Connection Culv= record and the line
        index of the Conn Culv Bottom n= record.
        """
        block_start, block_end = self.find_connection_block(lines)
        culvert_index = None
        bottom_n_index = None
        for lx in range(block_start, block_end):
            line = lines[lx]
            if line.startswith("Connection Culv=") and culvert_index is None:
                culvert_index = lx
            if line.startswith("Conn Culv Bottom n=") and bottom_n_index is None:
                bottom_n_index = lx
        if culvert_index is None:
            raise ValueError('Connection Culv= has not been found in connection {}'.format(self.connection_name))
        fields = lines[culvert_index].rstrip("\r\n").split("=", 1)[1].split(",")
        return culvert_index, fields, bottom_n_index

    def apply_decision_variables_to_geometry(self, diameter, material_index):
        """
        Writes the culvert diameter (span and rise), Manning's n, and FHWA chart number of the selected material into
        the Connection Culv= record, and the same Manning's n into Conn Culv Bottom n=. If the material has a
        maximum_diameter (the largest size made in that material), the diameter is first limited to it. Returns the
        diameter that was applied.
        """
        lines = self.read_geometry_lines()
        culvert_index, fields, bottom_n_index = self.read_culvert_record(lines)
        material = self.materials[material_index]

        if material.get("maximum_diameter") is not None and diameter > float(material["maximum_diameter"]):
            print("diameter", round(diameter, 3), "reduced to", material["maximum_diameter"], "m, the largest size made in", material["name"])
            diameter = float(material["maximum_diameter"])
        self.upstream_invert = float(fields[9])
        self.culvert_length = float(fields[3])
        self.downstream_invert = float(fields[10])
        self.applied_mannings_n = float(material["mannings_n"])

        # Connection Culv= fields: Shape, Span, Rise, Length, n, Ke, Kex, Chart, Scale, USinv, DSinv, Barrels, Name, ...
        fields[1] = str(round(diameter, 3))
        fields[2] = str(round(diameter, 3))
        fields[4] = str(material["mannings_n"])
        fields[7] = str(material["chart"])
        ending = lines[culvert_index][len(lines[culvert_index].rstrip("\r\n")):]
        lines[culvert_index] = "Connection Culv=" + ",".join(fields) + ending

        if bottom_n_index is not None:
            ending = lines[bottom_n_index][len(lines[bottom_n_index].rstrip("\r\n")):]
            lines[bottom_n_index] = "Conn Culv Bottom n=" + str(material["mannings_n"]) + ending

        with open(self.geometry_file, "w", encoding="latin-1", newline="") as f:
            f.write("".join(lines))
        return round(diameter, 3)

    def set_plan_preprocessor_flags(self):
        """
        Sets Run HTab=-1 and UNET Use Existing IB Tables=0 in the plan file, so HEC-RAS rebuilds the geometry and the
        culvert hydraulic tables for the edited culvert rather than reusing the tables of the original one.
        """
        settings = {"Run HTab": "-1", "UNET Use Existing IB Tables": "0"}
        with open(self.plan_file, "r", encoding="latin-1", newline="") as f:
            lines = f.read().splitlines(keepends=True)
        found = []
        for lx, line in enumerate(lines):
            key = line.split("=", 1)[0].strip()
            if "=" in line and key in settings:
                ending = line[len(line.rstrip("\r\n")):]
                lines[lx] = key + "= " + settings[key] + " " + ending
                found.append(key)
        for key in settings:
            if key not in found:
                lines.append(key + "= " + settings[key] + " \r\n")
        with open(self.plan_file, "w", encoding="latin-1", newline="") as f:
            f.write("".join(lines))

    def remove_old_results(self):
        """
        Deletes the plan results HDF file if it exists, so a failed run cannot be mistaken for a successful one.
        """
        if os.path.exists(self.plan_hdf_file):
            os.remove(self.plan_hdf_file)

    def run_hecras(self):
        """
        Runs the plan with the HEC-RAS command line (Ras.exe -c project plan). Ras.exe can return before the
        computation has finished, so the method then waits with wait_for_results until the plan results are complete.
        """
        t0 = time.time()
        log_file = os.path.join(self.model_folder, "hecras_run_log.txt")
        with open(log_file, "wb") as log:
            completed = subprocess.run([self.ras_executable, "-c", self.project_file, self.plan_file],
                                       stdout=log, stderr=subprocess.STDOUT, close_fds=True)
        print("Ras.exe returned after", round((time.time()-t0), 0), "seconds with exit code", completed.returncode)
        if completed.returncode != 0:
            raise ValueError('Ras.exe returned exit code {}. {}'.format(completed.returncode, self.describe_failed_run(log_file)))
        self.wait_for_results(t0, log_file)
        print("HEC-RAS run finished in", round((time.time()-t0), 0), "seconds")

    def latest_modification_time(self):
        """
        Returns the latest modification time of any file in the model folder, used to tell a running computation
        from one that has stopped.
        """
        latest = 0.0
        for fx, file_name in enumerate(os.listdir(self.model_folder)):
            file_path = os.path.join(self.model_folder, file_name)
            if os.path.isfile(file_path):
                latest = max(latest, os.path.getmtime(file_path))
        return latest

    def results_are_complete(self):
        """
        Returns True when the plan HDF file exists, no temporary plan results file is left in the model folder, and
        the HDF file can be opened and holds the unsteady run summary that HEC-RAS writes at the end of a run.
        """
        plan_name = os.path.basename(self.plan_file)
        for fx, file_name in enumerate(os.listdir(self.model_folder)):
            if file_name.startswith(plan_name) and ".tmp" in file_name.lower():
                return False
        if not os.path.exists(self.plan_hdf_file):
            return False
        try:
            with h5py.File(self.plan_hdf_file, "r") as f:
                return "Results/Unsteady/Summary" in f and "Solution" in f["Results/Unsteady/Summary"].attrs
        except OSError:
            # the file is still being written by HEC-RAS
            return False

    def wait_for_results(self, t0, log_file):
        """
        Waits until results_are_complete is True and the size of the plan HDF file has stopped changing. Raises a
        ValueError if the run takes longer than self.maximum_run_minutes, or if no file in the model folder has changed
        for 5 minutes (HEC-RAS has stopped without writing complete results).
        """
        previous_size = -1
        while True:
            if self.results_are_complete():
                size = os.path.getsize(self.plan_hdf_file)
                if size == previous_size:
                    return
                previous_size = size
            elapsed_minutes = (time.time() - t0) / 60.0
            if elapsed_minutes > self.maximum_run_minutes:
                raise ValueError('HEC-RAS did not finish within {} minutes. {}'.format(
                    self.maximum_run_minutes, self.describe_failed_run(log_file)))
            if elapsed_minutes > 5.0 and (time.time() - self.latest_modification_time()) > 300.0:
                raise ValueError('HEC-RAS stopped without writing complete results. {}'.format(self.describe_failed_run(log_file)))
            time.sleep(5)

    def describe_failed_run(self, log_file):
        """
        Takes the path of the HEC-RAS console log and returns a short description of a failed run: the end of the
        console output, the end of any compute messages file HEC-RAS wrote, and the plan files present in the folder.
        """
        description = []
        with open(log_file, "r", encoding="latin-1") as f:
            console_lines = [line.strip() for line in f.read().splitlines() if line.strip() != ""]
        description.append("HEC-RAS console output: " + (" | ".join(console_lines[-15:]) if console_lines else "(none)"))

        plan_name = os.path.basename(self.plan_file)
        plan_files = []
        for fx, file_name in enumerate(sorted(os.listdir(self.model_folder))):
            if file_name.startswith(plan_name):
                plan_files.append(file_name)
            if file_name.startswith(plan_name) and file_name.lower().endswith("computemsgs.txt"):
                with open(os.path.join(self.model_folder, file_name), "r", encoding="latin-1") as f:
                    message_lines = [line.strip() for line in f.read().splitlines() if line.strip() != ""]
                description.append("compute messages: " + " | ".join(message_lines[-15:]))
        description.append("plan files in the folder: " + ", ".join(plan_files))
        return " ".join(description)

    def check_results_use_new_culvert(self, f, diameter):
        """
        Takes the open plan HDF file and the applied diameter and raises a ValueError if the culvert stored with the
        results does not have that diameter, which would mean HEC-RAS used old geometry or old culvert tables.
        """
        culvert_groups = f["Geometry/Structures/Culvert Groups/Attributes"][()]
        stored_rise = float(culvert_groups[0]["Rise"])
        if abs(stored_rise - diameter) > 0.001:
            raise ValueError('results were computed with a culvert rise of {} m instead of {} m'.format(stored_rise, diameter))

    def check_run_quality(self, f):
        """
        Takes the open plan HDF file and checks that HEC-RAS finished the run successfully and that the overall volume
        accounting error does not exceed self.maximum_volume_error_percent. Raises a ValueError otherwise, so the
        design receives the penalty values. Returns the volume accounting error (%), the number of 2D cells that went
        to the maximum number of iterations, and the maximum water surface error (m) for reporting.
        """
        summary = f["Results/Unsteady/Summary"]
        solution = summary.attrs["Solution"]
        if isinstance(solution, bytes):
            solution = solution.decode("latin-1")
        if "finished successfully" not in solution.lower():
            raise ValueError('HEC-RAS did not finish successfully: {}'.format(solution))

        volume_error_percent = float(f["Results/Unsteady/Summary/Volume Accounting"].attrs["Error Percent"])
        maximum_wsel_error = float(summary.attrs["Maximum WSEL Error"])
        iteration_path = ("Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/2D Flow Areas/"
                          + self.flow_area_name + "/Cell Cumulative Iter Lookup")
        cells_at_maximum_iterations = 0
        if iteration_path in f:
            cells_at_maximum_iterations = int(f[iteration_path].attrs["Number of different Cells that went to Maximum Iterations"])
        print("volume accounting error =", round(volume_error_percent, 4), "%|cells at maximum iterations =",
              cells_at_maximum_iterations, "|maximum water surface error =", round(maximum_wsel_error, 4), "m")

        if abs(volume_error_percent) > self.maximum_volume_error_percent:
            raise ValueError('volume accounting error of {} % exceeds the maximum of {} %'.format(
                round(volume_error_percent, 4), self.maximum_volume_error_percent))
        return volume_error_percent, cells_at_maximum_iterations, maximum_wsel_error

    def find_structure_variables(self, f):
        """
        Takes the open plan HDF file and returns the Structure Variables dataset of the connection. A connection inside
        one 2D flow area is stored under 2D Flow Areas/<area>/2D Hyd Conn/<connection>, and HEC-RAS 6.6 also writes a
        copy under SA 2D Area Conn/<area> <connection>; both locations are checked.
        """
        series_path = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/"
        candidate_paths = [series_path + "2D Flow Areas/" + self.flow_area_name + "/2D Hyd Conn/" + self.connection_name + "/Structure Variables",
                           series_path + "SA 2D Area Conn/" + self.flow_area_name + " " + self.connection_name + "/Structure Variables",
                           series_path + "SA 2D Area Conn/" + self.connection_name + "/Structure Variables"]
        for px, path in enumerate(candidate_paths):
            if path in f:
                return f[path]
        raise ValueError('Structure Variables of connection {} has not been found in the results'.format(self.connection_name))

    def find_structure_variable_columns(self, dataset):
        """
        Takes the Structure Variables dataset of the connection and returns the column indexes of Total Flow, Weir Flow,
        Stage HW, Stage TW, and Total Culvert Flow, matched by their exact names in the Variable_Unit attribute.
        """
        names = []
        for vx, variable in enumerate(dataset.attrs["Variable_Unit"]):
            name = variable[0]
            if isinstance(name, bytes):
                name = name.decode("latin-1")
            names.append(name.strip().lower())
        columns = []
        for wx, wanted in enumerate(["total flow", "weir flow", "stage hw", "stage tw", "total culvert flow"]):
            if wanted not in names:
                raise ValueError('{} has not been found in the Structure Variables columns {}'.format(wanted, names))
            columns.append(names.index(wanted))
        return columns

    def output_rows_after_warm_up(self, f):
        """
        Takes the open plan HDF file and returns the indexes of the output time steps that come after the warm-up
        period, so the wetting front at the start of the simulation does not set the objective values.
        """
        times = f["Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Time"][()]
        hours = (times - times[0]) * 24.0
        rows = np.where(hours >= self.warm_up_hours - 1e-6)[0]
        if len(rows) == 0:
            raise ValueError('no output time steps are left after a warm-up of {} hours'.format(self.warm_up_hours))
        return rows

    def read_objectives_from_results(self, diameter):
        """
        Reads the plan HDF results and returns a dictionary with the maximum headwater elevation, the peak flow through
        the crossing, the maximum outlet velocity, and diagnostics (peak weir flow, headwater over diameter, volume
        accounting error, cells at maximum iterations, maximum water surface error). The run is first checked with
        check_run_quality, and all hydraulic values are taken from the output time series after the warm-up period.
        """
        objectives = {}
        with h5py.File(self.plan_hdf_file, "r") as f:
            self.check_results_use_new_culvert(f, diameter)
            run_quality = self.check_run_quality(f)
            rows = self.output_rows_after_warm_up(f)
            dataset = self.find_structure_variables(f)
            columns = self.find_structure_variable_columns(dataset)
            values = dataset[()][rows, :]
            objectives["max_headwater_elevation"] = float(np.nanmax(values[:, columns[2]]))
            objectives["peak_flow_through_crossing"] = float(np.nanmax(values[:, columns[0]]))
            objectives["max_outlet_velocity"] = self.maximum_barrel_outlet_velocity(values[:, columns[4]], values[:, columns[3]], diameter)
            objectives["peak_weir_flow"] = float(np.nanmax(values[:, columns[1]]))
            objectives["volume_error_percent"] = run_quality[0]
            objectives["cells_at_maximum_iterations"] = run_quality[1]
            objectives["maximum_water_surface_error"] = run_quality[2]
            objectives["headwater_over_diameter"] = (objectives["max_headwater_elevation"] - self.upstream_invert) / diameter
        return objectives

    def circular_flow_area(self, depth, diameter):
        """
        Returns the flow area of a circular barrel of the given diameter flowing at the given depth.
        """
        depth = min(max(depth, 0.0), diameter)
        theta = 2.0 * math.acos(1.0 - 2.0 * depth / diameter)
        return diameter * diameter / 8.0 * (theta - math.sin(theta))

    def manning_flow_in_circular_barrel(self, depth, diameter, mannings_n, slope):
        """
        Returns the Manning's equation flow of a circular barrel of the given diameter, roughness, and slope at the
        given depth.
        """
        theta = 2.0 * math.acos(1.0 - 2.0 * depth / diameter)
        area = diameter * diameter / 8.0 * (theta - math.sin(theta))
        wetted_perimeter = diameter * theta / 2.0
        return area * math.pow(area / wetted_perimeter, 2.0 / 3.0) * math.sqrt(slope) / mannings_n

    def normal_depth_in_circular_barrel(self, flow, diameter, mannings_n, slope):
        """
        Returns the normal depth of the given flow in a circular barrel by bisection. The barrel is taken as flowing
        full when the flow exceeds the Manning capacity at 0.938 of the diameter (the depth of maximum capacity) or
        when the barrel is flat or adverse.
        """
        if slope <= 0.0:
            return diameter
        lower = 1e-6
        upper = 0.938 * diameter
        if flow >= self.manning_flow_in_circular_barrel(upper, diameter, mannings_n, slope):
            return diameter
        for ix in range(60):
            middle = (lower + upper) / 2.0
            if self.manning_flow_in_circular_barrel(middle, diameter, mannings_n, slope) < flow:
                lower = middle
            else:
                upper = middle
        return (lower + upper) / 2.0

    def maximum_barrel_outlet_velocity(self, culvert_flows, tailwater_stages, diameter):
        """
        Takes the culvert flow and tailwater stage series after the warm-up and returns the largest velocity at the
        barrel outlet. The outlet depth at each time step is the larger of the normal depth in the barrel and the
        tailwater depth above the downstream invert, capped at the diameter, following the usual culvert outlet
        velocity practice (FHWA HDS-5). This is used instead of the 2D face velocities because the 2D connection
        releases the culvert flow into the tailwater cells without the momentum of the outlet jet.
        """
        slope = (self.upstream_invert - self.downstream_invert) / self.culvert_length
        velocities = []
        for qx, flow in enumerate(culvert_flows):
            if flow <= 0.0:
                velocities.append(0.0)
                continue
            normal_depth = self.normal_depth_in_circular_barrel(flow, diameter, self.applied_mannings_n, slope)
            tailwater_depth = tailwater_stages[qx] - self.downstream_invert
            outlet_depth = min(diameter, max(normal_depth, tailwater_depth))
            velocities.append(flow / self.circular_flow_area(outlet_depth, diameter))
        return float(max(velocities))

    def compute_cost(self, diameter, material_index):
        """
        Returns the culvert cost as length x cost_coefficient x diameter^cost_exponent for the selected material.
        """
        material = self.materials[material_index]
        return self.culvert_length * material["cost_coefficient"] * math.pow(diameter, material["cost_exponent"])

    def write_objective_values(self, objectives):
        """
        Writes objective_values.csv (columns Name, Value) in the model folder. Optienv reads only the objectives
        declared in objective_declaration.csv, so the diagnostics are kept here for inspection only.
        """
        with open(os.path.join(self.model_folder, "objective_values.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Value"])
            for name in objectives:
                writer.writerow([name, objectives[name]])

    def run_evaluation(self):
        """
        Applies the decision variables, runs HEC-RAS, and writes the objective values. A failed run or unusable
        results are written as penalty values, because an exception here would stop the whole Optienv search.
        """
        variable_values = self.read_variable_values()
        material_index = min(int(math.floor(variable_values["material"])), len(self.materials) - 1)
        diameter = self.apply_decision_variables_to_geometry(variable_values["diameter"], material_index)
        print("evaluating diameter =", diameter, "m, material =", self.materials[material_index]["name"])

        self.set_plan_preprocessor_flags()
        self.remove_old_results()
        # a failed design gets the penalty on every objective, cost included; with its real cost a cheap failed
        # design would stay non-dominated on the cost axis
        try:
            self.run_hecras()
            objectives = self.read_objectives_from_results(diameter)
            objectives["cost"] = self.compute_cost(diameter, material_index)
        except Exception as error:
            print("evaluation failed and penalty values were written:", error)
            objectives = dict(self.penalty_values)
        objectives["applied_diameter"] = diameter
        self.write_objective_values(objectives)


def find_wrapper_config(model_folder):
    """
    Returns the path of wrapper_config.json for the given evaluation folder. The file is looked for one level above
    the evaluation folder, which is where Optienv places the working copies by default (next to the original model
    folder), and then inside the evaluation folder itself.
    """
    candidate_files = [os.path.join(os.path.dirname(os.path.normpath(model_folder)), "wrapper_config.json"),
                       os.path.join(model_folder, "wrapper_config.json")]
    for cx, candidate_file in enumerate(candidate_files):
        if os.path.exists(candidate_file):
            return candidate_file
    raise ValueError('wrapper_config.json has not been found one level above or inside {}. If you use --work-root, '
                     'copy wrapper_config.json into the work root folder as well'.format(model_folder))


def search_and_apply_variables(model_folder):
    """
    Entry point called by Optienv for every evaluation.
    """
    HecRasModel = HecRasCulvertWrapper(json_file=find_wrapper_config(model_folder), model_folder=model_folder)
    HecRasModel.setup()
    HecRasModel.run_evaluation()
