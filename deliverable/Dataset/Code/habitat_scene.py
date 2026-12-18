"""Configure Habitat-Sim and read RGB, optical depth, and actual sensor poses."""

import json

import habitat_sim
import numpy as np
import quaternion


def dataset_config(scene, workspace, directory):
    """Resolve the frozen scene's assets without changing the source dataset."""
    navmesh = str(workspace / scene["navmeshRelativeToWorkspace"])
    if scene["collection"] == "Replica":
        (directory / "stages").mkdir()
        (directory / "scenes").mkdir()
        stage = dict(scene["stageConfigSnapshot"])
        stage.update(render_asset=str(workspace / scene["assetDirectoryRelativeToWorkspace"] / "mesh.gltf"),
                     nav_asset=navmesh)
        instance = {"stage_instance": {"template_name": scene["scene"], "translation": [0, 0, 0],
                    "rotation": [1, 0, 0, 0], "translation_origin": "asset_local"},
                    "default_lighting": "no_lights", "navmesh_instance": scene["scene"]}
        (directory / "stages" / (scene["scene"] + ".stage_config.json")).write_text(json.dumps(stage))
        (directory / "scenes" / (scene["scene"] + ".scene_instance.json")).write_text(json.dumps(instance))
        config = {"stages": {"paths": {".json": [str(directory / "stages")]}},
                  "scene_instances": {"paths": {".json": [str(directory / "scenes")]}}}
    else:
        assets = workspace / scene["assetDirectoryRelativeToWorkspace"]
        config = json.loads((assets / "replicaCAD_selected.scene_dataset_config.json").read_text())
        for section in config.values():
            if isinstance(section, dict) and "paths" in section:
                for extension, paths in section["paths"].items():
                    section["paths"][extension] = [str(assets / path) for path in paths]
    config["navmesh_instances"] = {scene["scene"]: navmesh}
    path = directory / "dataset.scene_dataset_config.json"
    path.write_text(json.dumps(config))
    return path


def simulator(config_path, anchor, width, height):
    settings = anchor["renderSettings"]
    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_dataset_config_file = str(config_path)
    backend.scene_id = anchor["scene"]
    backend.enable_physics = anchor["collection"] == "ReplicaCAD"
    sensors = []
    for name, kind in (("rgb", habitat_sim.SensorType.COLOR), ("depth", habitat_sim.SensorType.DEPTH)):
        sensor = habitat_sim.CameraSensorSpec()
        sensor.uuid, sensor.sensor_type = name, kind
        sensor.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
        sensor.resolution, sensor.position = [height, width], [0., 0., 0.]
        sensor.hfov = settings["horizontalFovDegrees"]
        sensor.near, sensor.far = settings["nearClipMeters"], settings["farClipMeters"]
        sensors.append(sensor)
    agent = habitat_sim.agent.AgentConfiguration()
    agent.sensor_specifications = sensors
    sim = habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent]))
    sim.seed(int(settings["seed"]))
    sim.initialize_agent(0)
    return sim


def capture(sim, pose):
    agent = sim.get_agent(0)
    state = habitat_sim.AgentState()
    state.position = pose[:3, 3]
    state.rotation = quaternion.from_rotation_matrix(pose[:3, :3])
    agent.set_state(state, reset_sensors=True)
    observation = sim.get_sensor_observations()
    sensor = agent.get_state().sensor_states["rgb"]
    actual = np.eye(4)
    actual[:3, :3] = quaternion.as_rotation_matrix(sensor.rotation)
    actual[:3, 3] = sensor.position
    depth = observation["depth"].copy()
    depth[~np.isfinite(depth) | (depth <= 0) | (depth >= 49.9)] = 0
    
    return observation["rgb"][..., :3].copy(), depth, actual
