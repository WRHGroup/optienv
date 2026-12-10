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
    This class includes methods for applying zone-based storm drainage decision variables (a pipe size step and an
    inlet capacity factor for every zone of the network) to a HEC-RAS 7 pipe network coupled with a 2D rain-on-grid
    model, running the model, and extracting the objective values that Optienv expects in objective_values.csv.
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

        if loaded_file.get('number_of_branch_zones') is None:
            print('number_of_branch_zones set to 6. If you wish to change this default value, add number_of_branch_zones to the inputs provided in the JSON file', flush=True)
            self.number_of_branch_zones = 6
        else:
            self.number_of_branch_zones = int(loaded_file.pop('number_of_branch_zones'))

        if loaded_file.get('minimum_cover') is None:
            print('minimum_cover set to 1.0 (model units, ft here). If you wish to change this default value, add minimum_cover to the inputs provided in the JSON file', flush=True)
            self.minimum_cover = 1.0
        else:
            self.minimum_cover = float(loaded_file.pop('minimum_cover'))

        if loaded_file.get('flood_depth_threshold') is None:
            print('flood_depth_threshold set to 0.5 (model units). If you wish to change this default value, add flood_depth_threshold to the inputs provided in the JSON file', flush=True)
            self.flood_depth_threshold = 0.5
        else:
            self.flood_depth_threshold = float(loaded_file.pop('flood_depth_threshold'))

        if loaded_file.get('low_flow_velocity_percentile') is None:
            print('low_flow_velocity_percentile set to 5. If you wish to change this default value, add low_flow_velocity_percentile to the inputs provided in the JSON file', flush=True)
            self.low_flow_velocity_percentile = 5.0
        else:
            self.low_flow_velocity_percentile = float(loaded_file.pop('low_flow_velocity_percentile'))

        if loaded_file.get('flow_cutoff_fraction') is None:
            print('flow_cutoff_fraction set to 0.1. If you wish to change this default value, add flow_cutoff_fraction to the inputs provided in the JSON file', flush=True)
            self.flow_cutoff_fraction = 0.1
        else:
            self.flow_cutoff_fraction = float(loaded_file.pop('flow_cutoff_fraction'))

        if loaded_file.get('flow_cutoff_minimum') is None:
            print('flow_cutoff_minimum set to 0.1 (model units, cfs here). If you wish to change this default value, add flow_cutoff_minimum to the inputs provided in the JSON file', flush=True)
            self.flow_cutoff_minimum = 0.1
        else:
            self.flow_cutoff_minimum = float(loaded_file.pop('flow_cutoff_minimum'))

        if loaded_file.get('maximum_run_minutes') is None:
            print('maximum_run_minutes set to 30 minutes. If you wish to change this default value, add maximum_run_minutes to the inputs provided in the JSON file', flush=True)
            self.maximum_run_minutes = 30.0
        else:
            self.maximum_run_minutes = float(loaded_file.pop('maximum_run_minutes'))

        if loaded_file.get('maximum_volume_error_percent') is None:
            print('maximum_volume_error_percent set to 1.0 %. If you wish to change this default value, add maximum_volume_error_percent to the inputs provided in the JSON file', flush=True)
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
        Reads variable_values.csv written by Optienv in the model folder and returns a dictionary of decision variable
        names and values.
        """
        variable_values = {}
        with open(os.path.join(self.model_folder, "variable_values.csv"), "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                variable_values[str(row["Name"])] = float(row["Value"])
        return variable_values

    def decode(self, value):
        """
        Returns a stripped text value from an HDF fixed-width byte string.
        """
        if isinstance(value, bytes):
            value = value.decode("latin-1")
        return str(value).strip()

    def define_zones(self, conduits, nodes):
        """
        Takes the conduit and node tables and returns the zone names (in a fixed order), the zone of every conduit, and
        the zone of every node. Trunk zones are the conduits sharing a Major Group label (one zone per label, in
        alphabetical order: trunk_1, trunk_2, ...). A branch is a lateral conduit whose downstream node lies on the
        trunk or is the outlet, together with every conduit upstream of it. Branches are ranked by total conduit length;
        the self.number_of_branch_zones longest become branch_1, branch_2, ... and all other lateral conduits form
        branch_other. A node belongs to the zone of the conduit leaving it; a node with no conduit leaving it (the
        outlet) belongs to the zone of the trunk conduit entering it, or of the first conduit entering it.
        """
        upstream_nodes = [self.decode(value) for value in conduits["US Node"]]
        downstream_nodes = [self.decode(value) for value in conduits["DS Node"]]
        major_groups = [self.decode(value) for value in conduits["Major Group"]]
        lengths = np.array(conduits["Conduit Length"], dtype=float)

        trunk_labels = sorted(set([label for label in major_groups if label != ""]))
        conduit_zones = ["" for cx in range(len(conduits))]
        for cx in range(len(conduits)):
            if major_groups[cx] != "":
                conduit_zones[cx] = "trunk_" + str(trunk_labels.index(major_groups[cx]) + 1)

        trunk_nodes = []
        for cx in range(len(conduits)):
            if conduit_zones[cx] != "":
                trunk_nodes.append(upstream_nodes[cx])
                trunk_nodes.append(downstream_nodes[cx])
        conduits_entering = {}
        for cx in range(len(conduits)):
            conduits_entering.setdefault(downstream_nodes[cx], []).append(cx)
        outlet_nodes = [node for node in set(downstream_nodes) if node not in upstream_nodes]

        branches = []
        for cx in range(len(conduits)):
            if conduit_zones[cx] == "" and (downstream_nodes[cx] in trunk_nodes or downstream_nodes[cx] in outlet_nodes):
                members = [cx]
                stack = [upstream_nodes[cx]]
                while len(stack) > 0:
                    node = stack.pop()
                    for ux in conduits_entering.get(node, []):
                        if conduit_zones[ux] == "" and ux not in members:
                            members.append(ux)
                            stack.append(upstream_nodes[ux])
                branches.append([float(lengths[members].sum()), self.decode(conduits["Name"][cx]), members])
        branches.sort(key=lambda branch: (-branch[0], branch[1]))
        for bx, branch in enumerate(branches):
            name = "branch_" + str(bx + 1) if bx < self.number_of_branch_zones else "branch_other"
            for mx in branch[2]:
                conduit_zones[mx] = name
        for cx in range(len(conduits)):
            if conduit_zones[cx] == "":
                conduit_zones[cx] = "branch_other"

        zone_names = ["trunk_" + str(tx + 1) for tx in range(len(trunk_labels))]
        zone_names = zone_names + ["branch_" + str(bx + 1) for bx in range(min(self.number_of_branch_zones, len(branches)))]
        if "branch_other" in conduit_zones:
            zone_names.append("branch_other")

        node_zones = []
        for nx in range(len(nodes)):
            name = self.decode(nodes["Name"][nx])
            zone = ""
            for cx in range(len(conduits)):
                if upstream_nodes[cx] == name:
                    zone = conduit_zones[cx]
            if zone == "":
                entering = conduits_entering.get(name, [])
                for ex in entering:
                    if conduit_zones[ex].startswith("trunk") and zone == "":
                        zone = conduit_zones[ex]
                if zone == "" and len(entering) > 0:
                    zone = conduit_zones[entering[0]]
            node_zones.append(zone)
        return zone_names, conduit_zones, node_zones

    def cover_limited_sizes(self, conduits, nodes):
        """
        Returns, for every conduit, the largest standard size whose crown stays self.minimum_cover below the ground at
        both of its end nodes. A conduit whose original size already exceeds this limit keeps its original size as the
        limit, so the original design is never forced to change.
        """
        ground = {}
        for nx in range(len(nodes)):
            ground[self.decode(nodes["Name"][nx])] = float(nodes["Terrain Elevation"][nx])
        limits = []
        for cx in range(len(conduits)):
            room_us = ground[self.decode(conduits["US Node"][cx])] - float(conduits["US Elevation"][cx])
            room_ds = ground[self.decode(conduits["DS Node"][cx])] - float(conduits["DS Elevation"][cx])
            room = min(room_us, room_ds) - self.minimum_cover
            fitting = [size for size in self.standard_sizes if size <= room + 1e-6]
            limit = fitting[-1] if len(fitting) > 0 else self.standard_sizes[0]
            limits.append(max(limit, float(conduits["Rise"][cx])))
        return limits

    def apply_pipe_sizes(self, zone_names, conduit_zones, variable_values):
        """
        Sets the conduit diameters from the size steps of their zones (variable size_steps_<zone>, rounded down; 0 if
        not declared) and writes them to the geometry HDF with the table's own compound type. Each conduit moves that
        many sizes along self.standard_sizes from the nearest standard size to its original diameter. Conduits modelled
        as "Instantaneous" are left unchanged. Two repairs follow: (1) from upstream to downstream, a conduit is raised
        to the largest conduit entering its upstream node, so no conduit is smaller than one draining into it; (2) from
        downstream to upstream, a conduit is limited to its cover limit and to the conduit it drains into, which keeps
        the size order while respecting the cover. Returns the new diameters, the conduit lengths, and the number of
        conduits changed by each repair.
        """
        conduit_path = "Geometry/Pipe Conduits/Attributes"
        with h5py.File(self.geometry_hdf_file, "r") as f:
            conduits = f[conduit_path][()]
            nodes = f["Geometry/Pipe Nodes/Attributes"][()]
        limits = self.cover_limited_sizes(conduits, nodes)
        upstream_nodes = [self.decode(value) for value in conduits["US Node"]]
        downstream_nodes = [self.decode(value) for value in conduits["DS Node"]]
        fixed = [self.decode(value).lower() == "instantaneous" for value in conduits["Modeling Approach"]]

        sizes = []
        for cx in range(len(conduits)):
            old_rise = float(conduits["Rise"][cx])
            if fixed[cx]:
                sizes.append(old_rise)
                continue
            steps = int(math.floor(variable_values.get("size_steps_" + conduit_zones[cx], 0.0)))
            nearest = int(np.argmin([abs(size - old_rise) for size in self.standard_sizes]))
            sizes.append(self.standard_sizes[min(max(nearest + steps, 0), len(self.standard_sizes) - 1)])

        # order the conduits from upstream to downstream (the network is a tree: one conduit leaves each node)
        leaving = {}
        for cx in range(len(conduits)):
            leaving[upstream_nodes[cx]] = cx
        entering = {}
        for cx in range(len(conduits)):
            entering.setdefault(downstream_nodes[cx], []).append(cx)
        order = []
        remaining = list(range(len(conduits)))
        while len(remaining) > 0:
            progressed = False
            for cx in list(remaining):
                if all([ex in order for ex in entering.get(upstream_nodes[cx], [])]):
                    order.append(cx)
                    remaining.remove(cx)
                    progressed = True
            if not progressed:
                raise ValueError('the pipe network is not a tree, so the size order cannot be repaired')

        raised = 0
        for cx in order:
            incoming = [sizes[ex] for ex in entering.get(upstream_nodes[cx], []) if not fixed[ex]]
            if not fixed[cx] and len(incoming) > 0 and max(incoming) > sizes[cx] + 1e-6:
                sizes[cx] = max(incoming)
                raised = raised + 1
        lowered = 0
        for cx in reversed(order):
            if fixed[cx]:
                continue
            ceiling = limits[cx]
            if downstream_nodes[cx] in leaving and not fixed[leaving[downstream_nodes[cx]]]:
                ceiling = min(ceiling, sizes[leaving[downstream_nodes[cx]]])
            if sizes[cx] > ceiling + 1e-6:
                sizes[cx] = ceiling
                lowered = lowered + 1

        for cx in range(len(conduits)):
            conduits["Rise"][cx] = sizes[cx]
            conduits["Span"][cx] = sizes[cx]
        with h5py.File(self.geometry_hdf_file, "r+") as f:
            dataset = f[conduit_path]
            dataset.id.write(h5py.h5s.ALL, h5py.h5s.ALL, conduits, mtype=dataset.id.get_type())
        return np.array(sizes, dtype=float), np.array(conduits["Conduit Length"], dtype=float), raised, lowered

    def apply_inlet_capacity(self, variable_values):
        """
        Multiplies the orifice area and weir length of every top inlet type in the network by the variable inlet_factor
        (1 if not declared), in place. Surcharge-only inlet types (manholes) are left unchanged. Returns the inlet table
        and the node inlet types as written, and the inlet factor of every node with a top inlet. One factor per zone
        would need a separate inlet type per zone; HEC-RAS 7.0.2 stops without a message when inlet types are added to
        the table outside the program, so that option is not used.
        """
        inlet_path = "Geometry/Pipe Nodes/Top Inlets/Attributes"
        with h5py.File(self.geometry_hdf_file, "r") as f:
            inlets = f[inlet_path][()]
            nodes = f["Geometry/Pipe Nodes/Attributes"][()]
        inlet_names = [self.decode(value) for value in inlets["Name"]]
        factor = float(variable_values.get("inlet_factor", 1.0))
        for ix in range(len(inlets)):
            if self.decode(inlets["Surcharge Only"][ix]).lower() != "true":
                inlets["Orifice Area"][ix] = float(inlets["Orifice Area"][ix]) * factor
                inlets["Weir Length"][ix] = float(inlets["Weir Length"][ix]) * factor
        node_factors = []
        for nx in range(len(nodes)):
            original = self.decode(nodes["Top Inlet Type"][nx])
            if original in inlet_names and self.decode(inlets["Surcharge Only"][inlet_names.index(original)]).lower() != "true":
                node_factors.append(factor)
        with h5py.File(self.geometry_hdf_file, "r+") as f:
            dataset = f[inlet_path]
            dataset.id.write(h5py.h5s.ALL, h5py.h5s.ALL, inlets, mtype=dataset.id.get_type())
        return inlets, [self.decode(value) for value in nodes["Top Inlet Type"]], node_factors

    def check_template_geometry(self):
        """
        Raises a ValueError if the geometry HDF has lost the 2D mesh property tables or the terrain link of any 2D flow
        area, or if the terrain file is missing. HEC-RAS updates the 2D mesh at the start of every command-line run and
        needs the terrain for that, so every evaluation would fail. The error stops the search, because the template
        model folder has to be fixed once in HEC-RAS.
        """
        problems = []
        with h5py.File(self.geometry_hdf_file, "r") as f:
            areas = f["Geometry/2D Flow Areas"]
            for ax, area_name in enumerate(areas):
                if not isinstance(areas[area_name], h5py.Group):
                    continue
                if "Cells Volume Elevation Info" not in areas[area_name]:
                    problems.append('2D flow area "{}" has no mesh property tables'.format(area_name))
                if "Terrain Filename" not in areas[area_name].attrs:
                    problems.append('2D flow area "{}" is not linked to a terrain'.format(area_name))
                else:
                    terrain_file = self.decode(areas[area_name].attrs["Terrain Filename"]).replace("\\", "/")
                    if not os.path.exists(os.path.normpath(os.path.join(self.model_folder, terrain_file))):
                        problems.append('the terrain file "{}" of 2D flow area "{}" does not exist'.format(terrain_file, area_name))
        if len(problems) > 0:
            raise ValueError('the geometry HDF of the template model is not ready to run: ' + "; ".join(problems) +
                             '. Open the project in HEC-RAS, run the plan once with the terrain in place, close HEC-RAS, '
                             'remove the run results from the template folder, and start the search again')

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
                print("HEC-RAS simulation finished successfully in", round(run_result[2], 0), "seconds", flush=True)
                return
            if rx == 0:
                print("HEC-RAS pipe network tables rebuilt in", round(run_result[2], 0), "seconds; starting the simulation run", flush=True)
        last_lines = [line.strip() for line in messages.splitlines() if line.strip() != ""][-8:]
        raise ValueError('HEC-RAS did not finish successfully in two runs. Last compute messages: ' + " | ".join(last_lines))

    def check_results_use_new_network(self, f, expected_rise, expected_inlets, expected_node_inlets, start_time):
        """
        Takes the open plan HDF and raises a ValueError if the pipe diameters, the top inlet table, or the node inlet
        types stored with the results differ from the ones written for this evaluation, or if the pipe network tables
        were not computed during this evaluation (which would mean HEC-RAS reused tables built for other pipe sizes).
        """
        stored_rise = f["Geometry/Pipe Conduits/Attributes"]["Rise"][()]
        if not np.allclose(stored_rise, expected_rise, atol=1e-4):
            raise ValueError('the pipe diameters stored with the results differ from the ones written for this evaluation')
        stored_inlets = f["Geometry/Pipe Nodes/Top Inlets/Attributes"][()]
        if len(stored_inlets) != len(expected_inlets) or not (
                np.allclose(stored_inlets["Orifice Area"], expected_inlets["Orifice Area"], rtol=1e-4)
                and np.allclose(stored_inlets["Weir Length"], expected_inlets["Weir Length"], rtol=1e-4)):
            raise ValueError('the inlet table stored with the results differs from the one written for this evaluation')
        stored_node_inlets = [self.decode(value) for value in f["Geometry/Pipe Nodes/Attributes"]["Top Inlet Type"][()]]
        if stored_node_inlets != expected_node_inlets:
            raise ValueError('the node inlet types stored with the results differ from the ones written for this evaluation')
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
        print("volume accounting error =", round(volume_error_percent, 4), "%", flush=True)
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

    def read_objectives_from_results(self, expected_rise, expected_inlets, expected_node_inlets, start_time):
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
            self.check_results_use_new_network(f, expected_rise, expected_inlets, expected_node_inlets, start_time)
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

    def compute_cost(self, rise, length, node_factors):
        """
        Returns the network cost: the sum over conduits of length x pipe_cost_coefficient x diameter^pipe_cost_exponent,
        plus inlet_cost_per_node x the inlet factor of every node with a top inlet.
        """
        pipe_cost = float(np.sum(length * self.pipe_cost_coefficient * np.power(rise, self.pipe_cost_exponent)))
        inlet_cost = self.inlet_cost_per_node * float(np.sum(node_factors))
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
        self.check_template_geometry()
        variable_values = self.read_variable_values()
        with h5py.File(self.geometry_hdf_file, "r") as f:
            zones = self.define_zones(f["Geometry/Pipe Conduits/Attributes"][()], f["Geometry/Pipe Nodes/Attributes"][()])
        pipes = self.apply_pipe_sizes(zones[0], zones[1], variable_values)
        inlets = self.apply_inlet_capacity(variable_values)
        print("evaluating", len(variable_values), "variables|pipes raised by the size-order repair:", pipes[2], "|pipes lowered by the cover or size-order limit:", pipes[3], flush=True)
        self.remove_compiled_pipe_tables()
        self.set_plan_preprocessor_flags()
        # a failed design gets the penalty on every objective, cost included; with its real cost a cheap failed design
        # would stay non-dominated on the cost axis
        try:
            self.run_hecras()
            objectives = self.read_objectives_from_results(pipes[0], inlets[0], inlets[1], start_time)
            objectives["cost"] = self.compute_cost(pipes[0], pipes[1], inlets[2])
        except Exception as error:
            print("evaluation failed and penalty values were written:", error, flush=True)
            objectives = dict(self.penalty_values)
        objectives["pipes_raised_by_repair"] = pipes[2]
        objectives["pipes_lowered_by_limits"] = pipes[3]
        self.write_objective_values(objectives)

    def write_zone_tables(self, output_folder):
        """
        Writes zone_conduits.csv (conduit name, zone, length, original diameter, cover-limited diameter) and
        zone_nodes.csv (node name, zone, top inlet type) to output_folder, for mapping the zones in RAS Mapper or GIS and
        for writing variable_declaration.csv.
        """
        with h5py.File(self.geometry_hdf_file, "r") as f:
            conduits = f["Geometry/Pipe Conduits/Attributes"][()]
            nodes = f["Geometry/Pipe Nodes/Attributes"][()]
        zones = self.define_zones(conduits, nodes)
        limits = self.cover_limited_sizes(conduits, nodes)
        with open(os.path.join(output_folder, "zone_conduits.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["conduit", "zone", "length", "original_diameter", "cover_limited_diameter"])
            for cx in range(len(conduits)):
                writer.writerow([self.decode(conduits["Name"][cx]), zones[1][cx], float(conduits["Conduit Length"][cx]),
                                 float(conduits["Rise"][cx]), limits[cx]])
        with open(os.path.join(output_folder, "zone_nodes.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["node", "zone", "top_inlet_type"])
            for nx in range(len(nodes)):
                writer.writerow([self.decode(nodes["Name"][nx]), zones[2][nx], self.decode(nodes["Top Inlet Type"][nx])])
        print("zones:", zones[0], flush=True)
        print("zone tables written to", output_folder, flush=True)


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


if __name__ == "__main__":
    # python wrapper_hecras_pipes.py  ->  writes zone_conduits.csv and zone_nodes.csv next to wrapper_config.json
    model_folder = os.path.dirname(os.path.abspath(__file__))
    HecRasModel = HecRasPipeNetworkWrapper(json_file=find_wrapper_config(model_folder), model_folder=model_folder)
    HecRasModel.setup()
    HecRasModel.write_zone_tables(os.path.dirname(model_folder))
