# loading necessary packages
import os
import csv
import json
import math
import time
import datetime
import subprocess
import warnings
import logging
import numpy as np
import h5py
logger = logging.getLogger(__name__)

# pipes modelled as "Instantaneous" have no results (all NaN); silence the warnings this causes in nanmax/nanmin
warnings.simplefilter("ignore", RuntimeWarning)


class HecRasPipeNetworkWrapper(object):
    """
    This class includes methods for applying storm drainage decision variables (pipe size steps for trunk and lateral
    conduits, and an inlet capacity factor) to a HEC-RAS 7 pipe network coupled with a 2D rain-on-grid model, running
    the model, and extracting the objective values that Optienv expects in objective_values.csv.
    """

    def __init__(self, json_file, model_folder, *args, **kwargs):
        """
        Initialise a new HecRasPipeNetworkWrapper object.

        Args:
            json_file: JSON-based document specifying the HEC-RAS files, the pipe network, the standard pipe sizes, the
            cost settings, and the penalty values.

            model_folder: the per-evaluation working copy of the model directory created by Optienv.
        """
        super().__init__(*args, **kwargs)
        self.json_file = json_file
        self.model_folder = model_folder

    def load_data_from_json(self):
        """
        Loads the configuration JSON-based document assigned to self.json_file. Extracts the data from the JSON-based
        document and assign them to the file paths, the network and 2D area names, the standard sizes, the cost settings,
        and the run and penalty settings.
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
        self.geometry_hdf_file = self.geometry_file + '.hdf'

        if loaded_file.get('ras_executable') is None:
            raise ValueError('ras_executable has not been found in the JSON file')
        self.ras_executable = os.path.normpath(loaded_file.pop('ras_executable'))

        if loaded_file.get('pipe_network_name') is None:
            raise ValueError('pipe_network_name has not been found in the JSON file')
        self.pipe_network_name = loaded_file.pop('pipe_network_name')

        if loaded_file.get('flow_area_names') is None:
            raise ValueError('flow_area_names has not been found in the JSON file')
        self.flow_area_names = loaded_file.pop('flow_area_names')

        if loaded_file.get('standard_sizes') is None:
            raise ValueError('standard_sizes has not been found in the JSON file')
        self.standard_sizes = sorted([float(size) for size in loaded_file.pop('standard_sizes')])

        if loaded_file.get('pipe_cost_coefficient') is None:
            raise ValueError('pipe_cost_coefficient has not been found in the JSON file')
        self.pipe_cost_coefficient = float(loaded_file.pop('pipe_cost_coefficient'))

        if loaded_file.get('pipe_cost_exponent') is None:
            raise ValueError('pipe_cost_exponent has not been found in the JSON file')
        self.pipe_cost_exponent = float(loaded_file.pop('pipe_cost_exponent'))

        if loaded_file.get('inlet_cost_per_node') is None:
            raise ValueError('inlet_cost_per_node has not been found in the JSON file')
        self.inlet_cost_per_node = float(loaded_file.pop('inlet_cost_per_node'))

        if loaded_file.get('flood_depth_threshold') is None:
            print('flood_depth_threshold set to 0.5 (model units). If you wish to change this default value, add flood_depth_threshold to the inputs provided in the JSON file')
            self.flood_depth_threshold = 0.5
        else:
            self.flood_depth_threshold = float(loaded_file.pop('flood_depth_threshold'))

        if loaded_file.get('low_flow_velocity_percentile') is None:
            print('low_flow_velocity_percentile set to 5. If you wish to change this default value, add low_flow_velocity_percentile to the inputs provided in the JSON file')
            self.low_flow_velocity_percentile = 5.0
        else:
            self.low_flow_velocity_percentile = float(loaded_file.pop('low_flow_velocity_percentile'))

        if loaded_file.get('flow_cutoff_fraction') is None:
            print('flow_cutoff_fraction set to 0.1. If you wish to change this default value, add flow_cutoff_fraction to the inputs provided in the JSON file')
            self.flow_cutoff_fraction = 0.1
        else:
            self.flow_cutoff_fraction = float(loaded_file.pop('flow_cutoff_fraction'))

        if loaded_file.get('flow_cutoff_minimum') is None:
            print('flow_cutoff_minimum set to 0.1 (model units, cfs here). If you wish to change this default value, add flow_cutoff_minimum to the inputs provided in the JSON file')
            self.flow_cutoff_minimum = 0.1
        else:
            self.flow_cutoff_minimum = float(loaded_file.pop('flow_cutoff_minimum'))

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
            raise ValueError('penalty_values has not been found in the JSON file')
        self.penalty_values = loaded_file.pop('penalty_values')

    def setup(self):
        """
        Calls the load_data_from_json method to extract the information provided in the JSON-based document.
        """
        self.load_data_from_json()
        logger.info('Setting up HecRasPipeNetworkWrapper based on the file: "{}"'.format(self.json_file))

    def read_variable_values(self):
        """
        Reads variable_values.csv written by Optienv in the model folder and returns the trunk size steps, the lateral
        size steps, and the inlet capacity factor. A variable that is not declared keeps the model's original design
        (0 steps, factor 1).
        """
        variable_values = {}
        with open(os.path.join(self.model_folder, "variable_values.csv"), "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                variable_values[str(row["Name"])] = float(row["Value"])
        trunk_steps = int(math.floor(variable_values.get("trunk_size_steps", 0.0)))
        lateral_steps = int(math.floor(variable_values.get("lateral_size_steps", 0.0)))
        inlet_factor = float(variable_values.get("inlet_capacity_factor", 1.0))
        return trunk_steps, lateral_steps, inlet_factor

    def decode(self, value):
        """
        Returns a stripped text value from an HDF fixed-width byte string.
        """
        if isinstance(value, bytes):
            value = value.decode("latin-1")
        return str(value).strip()

    def apply_pipe_sizes(self, trunk_steps, lateral_steps):
        """
        Moves every conduit along self.standard_sizes: trunk conduits (those with a Major Group) by trunk_steps and the
        other conduits by lateral_steps, starting from the nearest standard size to the model's original diameter.
        Conduits modelled as "Instantaneous" are left unchanged. The table is written back with its own compound type.
        Returns the new diameters and the conduit lengths, in table order.
        """
        conduit_path = "Geometry/Pipe Conduits/Attributes"
        with h5py.File(self.geometry_hdf_file, "r") as f:
            attributes = f[conduit_path][()]
        for cx in range(len(attributes)):
            if self.decode(attributes["Modeling Approach"][cx]).lower() == "instantaneous":
                continue
            steps = trunk_steps if self.decode(attributes["Major Group"][cx]) != "" else lateral_steps
            old_rise = float(attributes["Rise"][cx])
            nearest = int(np.argmin([abs(size - old_rise) for size in self.standard_sizes]))
            new_rise = self.standard_sizes[min(max(nearest + steps, 0), len(self.standard_sizes) - 1)]
            attributes["Rise"][cx] = new_rise
            attributes["Span"][cx] = new_rise
        with h5py.File(self.geometry_hdf_file, "r+") as f:
            dataset = f[conduit_path]
            # writing with the dataset's own type keeps the fixed-width text fields intact
            dataset.id.write(h5py.h5s.ALL, h5py.h5s.ALL, attributes, mtype=dataset.id.get_type())
        return np.array(attributes["Rise"], dtype=float), np.array(attributes["Conduit Length"], dtype=float)

    def apply_inlet_capacity(self, inlet_factor):
        """
        Multiplies the orifice area and weir length of every top inlet type used by the pipe nodes by inlet_factor.
        Returns the new orifice areas and weir lengths of the top inlet types, in table order, and the number of nodes
        that have a top inlet.
        """
        inlet_path = "Geometry/Pipe Nodes/Top Inlets/Attributes"
        with h5py.File(self.geometry_hdf_file, "r") as f:
            nodes = f["Geometry/Pipe Nodes/Attributes"][()]
            inlets = f[inlet_path][()]
        used_inlets = []
        for nx in range(len(nodes)):
            name = self.decode(nodes["Top Inlet Type"][nx])
            if name != "" and name not in used_inlets:
                used_inlets.append(name)
        number_of_inlet_nodes = 0
        for nx in range(len(nodes)):
            if self.decode(nodes["Top Inlet Type"][nx]) != "":
                number_of_inlet_nodes = number_of_inlet_nodes + 1
        for ix in range(len(inlets)):
            if self.decode(inlets["Name"][ix]) in used_inlets:
                inlets["Orifice Area"][ix] = float(inlets["Orifice Area"][ix]) * inlet_factor
                inlets["Weir Length"][ix] = float(inlets["Weir Length"][ix]) * inlet_factor
        with h5py.File(self.geometry_hdf_file, "r+") as f:
            dataset = f[inlet_path]
            dataset.id.write(h5py.h5s.ALL, h5py.h5s.ALL, inlets, mtype=dataset.id.get_type())
        return np.array(inlets["Orifice Area"], dtype=float), np.array(inlets["Weir Length"], dtype=float), number_of_inlet_nodes

    def remove_compiled_pipe_tables(self):
        """
        Removes the compiled pipe network tables (cells, faces and property tables) from the geometry HDF but keeps the
        Pipe Networks/Attributes dataset, which maps the nodes to their network. Without this, the HEC-RAS preprocessor
        reports the tables as current and reuses the old pipe sizes.
        """
        with h5py.File(self.geometry_hdf_file, "r+") as f:
            networks = f["Geometry/Pipe Networks"]
            for name in list(networks.keys()):
                if name != "Attributes":
                    del networks[name]

    def set_plan_preprocessor_flags(self):
        """
        Sets Run HTab=-1 in the plan file so HEC-RAS runs the geometry preprocessor and rebuilds the pipe tables.
        """
        with open(self.plan_file, "r", encoding="latin-1", newline="") as f:
            lines = f.read().splitlines(keepends=True)
        found = False
        for lx, line in enumerate(lines):
            if "=" in line and line.split("=", 1)[0].strip() == "Run HTab":
                ending = line[len(line.rstrip("\r\n")):]
                lines[lx] = "Run HTab=-1 " + ending
                found = True
        if not found:
            lines.append("Run HTab=-1 \r\n")
        with open(self.plan_file, "w", encoding="latin-1", newline="") as f:
            f.write("".join(lines))

    def remove_old_results(self):
        """
        Deletes the plan results HDF and any temporary results file, so a failed run cannot be mistaken for a
        successful one.
        """
        plan_name = os.path.basename(self.plan_file)
        for fx, file_name in enumerate(os.listdir(self.model_folder)):
            if file_name == plan_name + ".hdf" or (file_name.startswith(plan_name) and ".tmp" in file_name.lower()):
                os.remove(os.path.join(self.model_folder, file_name))

    def latest_modification_time(self):
        """
        Returns the latest modification time of any file in the model folder.
        """
        latest = 0.0
        for fx, file_name in enumerate(os.listdir(self.model_folder)):
            file_path = os.path.join(self.model_folder, file_name)
            if os.path.isfile(file_path):
                latest = max(latest, os.path.getmtime(file_path))
        return latest

    def read_run_status(self):
        """
        Returns (finished, solution, messages) for the plan HDF: finished is True when the file exists, no temporary
        results file is left, and HEC-RAS has written its compute messages; solution is the unsteady run status ("" if
        the simulation did not start); messages are the compute messages.
        """
        plan_name = os.path.basename(self.plan_file)
        for fx, file_name in enumerate(os.listdir(self.model_folder)):
            if file_name.startswith(plan_name) and ".tmp" in file_name.lower():
                return False, "", ""
        if not os.path.exists(self.plan_hdf_file):
            return False, "", ""
        try:
            with h5py.File(self.plan_hdf_file, "r") as f:
                if "Results/Summary/Compute Messages (text)" not in f:
                    return False, "", ""
                messages = self.decode(f["Results/Summary/Compute Messages (text)"][0])
                solution = ""
                if "Results/Unsteady/Summary" in f and "Solution" in f["Results/Unsteady/Summary"].attrs:
                    solution = self.decode(f["Results/Unsteady/Summary"].attrs["Solution"])
                return True, solution, messages
        except OSError:
            # the file is still being written by HEC-RAS
            return False, "", ""

    def run_hecras_once(self, log_file):
        """
        Runs the plan once with Ras.exe -c and waits until the run has finished (Ras.exe can return before the
        computation ends). Returns the unsteady run status, the compute messages, and the run time in seconds.
        """
        t0 = time.time()
        with open(log_file, "ab") as log:
            completed = subprocess.run([self.ras_executable, "-c", self.project_file, self.plan_file],
                                       stdout=log, stderr=subprocess.STDOUT, close_fds=True)
        if completed.returncode != 0:
            raise ValueError('Ras.exe returned exit code {}'.format(completed.returncode))
        previous_size = -1
        while True:
            status = self.read_run_status()
            if status[0]:
                size = os.path.getsize(self.plan_hdf_file)
                if size == previous_size:
                    return status[1], status[2], time.time() - t0
                previous_size = size
            elapsed_minutes = (time.time() - t0) / 60.0
            if elapsed_minutes > self.maximum_run_minutes:
                raise ValueError('HEC-RAS did not finish within {} minutes'.format(self.maximum_run_minutes))
            if elapsed_minutes > 5.0 and (time.time() - self.latest_modification_time()) > 300.0:
                raise ValueError('HEC-RAS stopped without writing complete results')
            time.sleep(5)

    def run_hecras(self):
        """
        Runs the plan and, if the first run stops before the simulation (HEC-RAS 7 rebuilds the removed pipe tables on
        that run but does not write the pipe network settings), deletes its results and runs the plan a second time.
        Raises a ValueError if neither run finishes successfully.
        """
        log_file = os.path.join(self.model_folder, "hecras_run_log.txt")
        messages = ""
        for rx in range(2):
            self.remove_old_results()
            run_result = self.run_hecras_once(log_file)
            messages = run_result[1]
            if "finished successfully" in run_result[0].lower():
                print("HEC-RAS simulation finished successfully in", round(run_result[2], 0), "seconds")
                return
            if rx == 0:
                print("HEC-RAS pipe network tables rebuilt in", round(run_result[2], 0), "seconds; starting the simulation run")
        last_lines = [line.strip() for line in messages.splitlines() if line.strip() != ""][-8:]
        raise ValueError('HEC-RAS did not finish successfully in two runs. Last compute messages: ' + " | ".join(last_lines))

    def check_results_use_new_network(self, f, expected_rise, expected_orifice_area, expected_weir_length, start_time):
        """
        Takes the open plan HDF and raises a ValueError if the pipe diameters or inlet sizes stored with the results
        differ from the ones written for this evaluation, or if the pipe network tables were not computed during this
        evaluation (which would mean HEC-RAS reused tables built for other pipe sizes).
        """
        stored_rise = f["Geometry/Pipe Conduits/Attributes"]["Rise"][()]
        if not np.allclose(stored_rise, expected_rise, atol=1e-4):
            raise ValueError('the pipe diameters stored with the results differ from the ones written for this evaluation')
        stored_inlets = f["Geometry/Pipe Nodes/Top Inlets/Attributes"][()]
        if not (np.allclose(stored_inlets["Orifice Area"], expected_orifice_area, rtol=1e-4)
                and np.allclose(stored_inlets["Weir Length"], expected_weir_length, rtol=1e-4)):
            raise ValueError('the inlet sizes stored with the results differ from the ones written for this evaluation')
        computed = self.decode(f["Geometry/Pipe Networks/" + self.pipe_network_name].attrs["Property Tables Last Computed"])
        computed_time = datetime.datetime.strptime(computed, "%d%b%Y %H:%M:%S")
        if computed_time < start_time - datetime.timedelta(minutes=2):
            raise ValueError('the pipe network tables were computed at {}, before this evaluation started'.format(computed))

    def check_run_quality(self, f):
        """
        Takes the open plan HDF and raises a ValueError if the overall volume accounting error exceeds
        self.maximum_volume_error_percent. Returns the volume accounting error (%).
        """
        volume_error_percent = float(f["Results/Unsteady/Summary/Volume Accounting"].attrs["Error Percent"])
        print("volume accounting error =", round(volume_error_percent, 4), "%")
        if abs(volume_error_percent) > self.maximum_volume_error_percent:
            raise ValueError('volume accounting error of {} % exceeds the maximum of {} %'.format(
                round(volume_error_percent, 4), self.maximum_volume_error_percent))
        return volume_error_percent

    def pipe_velocity_measures(self, f, network):
        """
        Takes the open plan HDF and the path of the network's time series, and returns the low-flow velocity, the lowest
        peak velocity of any pipe, and the highest peak velocity of any pipe. The low-flow velocity is the
        self.low_flow_velocity_percentile percentile of the absolute velocities at both ends of every pipe and every
        output time, keeping only the samples where the pipe is carrying flow: the absolute flow at that end must reach
        both self.flow_cutoff_minimum and self.flow_cutoff_fraction times that end's peak flow. Dry and trickle states
        are therefore left out. Pipes without results (modelled as "Instantaneous") are ignored.
        """
        kept_velocities = []
        peak_velocities = []
        for ex, end in enumerate(["US", "DS"]):
            flow = np.abs(f[network + "Pipes/Pipe Flow " + end][()])
            velocity = np.abs(f[network + "Pipes/Vel " + end][()])
            peak_flow = np.nanmax(flow, axis=0)
            flowing = (flow >= np.maximum(self.flow_cutoff_minimum, self.flow_cutoff_fraction * peak_flow)) & ~np.isnan(velocity)
            kept_velocities.append(velocity[flowing])
            peak_velocities.append(np.nanmax(velocity, axis=0))
        kept_velocities = np.concatenate(kept_velocities)
        if len(kept_velocities) == 0:
            raise ValueError('no pipe carries flow above the cut-off, so the low-flow velocity cannot be computed')
        low_flow_velocity = float(np.percentile(kept_velocities, self.low_flow_velocity_percentile))
        peak_velocity = np.nanmax(np.vstack(peak_velocities), axis=0)
        peak_velocity = peak_velocity[~np.isnan(peak_velocity)]
        return low_flow_velocity, float(peak_velocity.min()), float(peak_velocity.max())

    def read_objectives_from_results(self, expected_rise, expected_orifice_area, expected_weir_length, start_time):
        """
        Reads the plan HDF results and returns a dictionary with the flooded area, the pipe velocity measures, and
        diagnostics (overflow volume from the pipes to the surface, nodes with water above ground, maximum pipe
        velocity, volume error). The flooded area is the total area of 2D cells whose maximum water surface rises more
        than self.flood_depth_threshold above the cell's lowest point. The low-flow velocity is described in
        pipe_velocity_measures. Areas are in acres and volumes in acre-feet for US
        customary models, hectares and cubic metres for SI models.
        """
        objectives = {}
        base = "Results/Unsteady/Output/Output Blocks/Base Output/"
        network = base + "Unsteady Time Series/Pipe Networks/" + self.pipe_network_name + "/"
        with h5py.File(self.plan_hdf_file, "r") as f:
            self.check_results_use_new_network(f, expected_rise, expected_orifice_area, expected_weir_length, start_time)
            volume_error_percent = self.check_run_quality(f)
            si_units = self.decode(f["Geometry"].attrs.get("SI Units", b"False")).lower() == "true"
            area_divisor = 10000.0 if si_units else 43560.0
            volume_divisor = 1.0 if si_units else 43560.0

            flooded_area = 0.0
            for ax, area_name in enumerate(self.flow_area_names):
                bed = f["Geometry/2D Flow Areas/" + area_name + "/Cells Minimum Elevation"][()]
                cell_area = f["Geometry/2D Flow Areas/" + area_name + "/Cells Surface Area"][()]
                maximum_ws = f[base + "Summary Output/2D Flow Areas/" + area_name + "/Maximum Water Surface"][()]
                if maximum_ws.ndim == 2:
                    maximum_ws = maximum_ws[0]
                depth = maximum_ws[:len(bed)] - bed
                flooded = depth > self.flood_depth_threshold
                flooded_area = flooded_area + float(np.nansum(cell_area[flooded]))
            objectives["flooded_area"] = flooded_area / area_divisor

            times = f[base + "Unsteady Time Series/Time"][()]
            output_seconds = float(np.mean(np.diff(times))) * 86400.0 if len(times) > 1 else 0.0
            inlet_flow = f[network + "Nodes/Top + Side Inlet Flow"][()]
            objectives["overflow_volume"] = -float(np.nansum(np.clip(inlet_flow, None, 0.0))) * output_seconds / volume_divisor
            nodes = f["Geometry/Pipe Nodes/Attributes"][()]
            node_ws = f[network + "Nodes/Water Surface"][()]
            objectives["nodes_above_ground"] = float((np.nanmax(node_ws, 0) > nodes["Terrain Elevation"] + 0.01).sum())
            velocity_measures = self.pipe_velocity_measures(f, network)
            objectives["low_flow_velocity"] = velocity_measures[0]
            objectives["min_peak_velocity"] = velocity_measures[1]
            objectives["max_pipe_velocity"] = velocity_measures[2]
            objectives["volume_error_percent"] = volume_error_percent
        return objectives

    def compute_cost(self, rise, length, inlet_factor, number_of_inlet_nodes):
        """
        Returns the network cost: the sum over conduits of length x pipe_cost_coefficient x diameter^pipe_cost_exponent,
        plus inlet_cost_per_node x inlet_factor for every node with a top inlet.
        """
        pipe_cost = float(np.sum(length * self.pipe_cost_coefficient * np.power(rise, self.pipe_cost_exponent)))
        inlet_cost = self.inlet_cost_per_node * inlet_factor * number_of_inlet_nodes
        return pipe_cost + inlet_cost

    def write_objective_values(self, objectives):
        """
        Writes objective_values.csv (columns Name, Value) in the model folder. Optienv reads only the objectives declared
        in objective_declaration.csv; the other values are kept for inspection.
        """
        with open(os.path.join(self.model_folder, "objective_values.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Value"])
            for name in objectives:
                writer.writerow([name, objectives[name]])

    def run_evaluation(self):
        """
        Applies the decision variables, runs HEC-RAS, and writes the objective values. A failed run or unusable results
        are written as penalty values, because an exception here would stop the whole Optienv search.
        """
        start_time = datetime.datetime.now()
        variables = self.read_variable_values()
        print("evaluating trunk size steps =", variables[0], "|lateral size steps =", variables[1], "|inlet capacity factor =", round(variables[2], 3))
        pipes = self.apply_pipe_sizes(variables[0], variables[1])
        inlets = self.apply_inlet_capacity(variables[2])
        self.remove_compiled_pipe_tables()
        self.set_plan_preprocessor_flags()
        # a failed design gets the penalty on every objective, cost included; with its real cost a cheap failed design
        # would stay non-dominated on the cost axis
        try:
            self.run_hecras()
            objectives = self.read_objectives_from_results(pipes[0], inlets[0], inlets[1], start_time)
            objectives["cost"] = self.compute_cost(pipes[0], pipes[1], variables[2], inlets[2])
        except Exception as error:
            print("evaluation failed and penalty values were written:", error)
            objectives = dict(self.penalty_values)
        objectives["trunk_size_steps"] = variables[0]
        objectives["lateral_size_steps"] = variables[1]
        objectives["inlet_capacity_factor"] = variables[2]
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
    HecRasModel = HecRasPipeNetworkWrapper(json_file=find_wrapper_config(model_folder), model_folder=model_folder)
    HecRasModel.setup()
    HecRasModel.run_evaluation()
