import json
import logging
import time
from functools import cached_property
from itertools import count
from pathlib import Path

import numpy as np
from metadrive.component.map.base_map import BaseMap
from metadrive.component.map.pg_map import MapGenerateMethod
from metadrive.envs.metadrive_env import MetaDriveEnv

import utils
from ads_policy import AdaptivePolicy, ExpertPolicy, IDMPolicy

WORLD_FPS = 60


class MetaDriveJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.float32):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, type):
            return obj.__name__
        return super().default(obj)


def scenario_file_exists(file_path: Path) -> bool:
    try:
        utils.import_object(file_path)
        return True
    except (json.JSONDecodeError, FileNotFoundError, IOError):
        return False


def max_touching_distance(ego, npc):
    ego_length, ego_width = ego.get_state()["length"], ego.get_state()["width"]
    npc_length, npc_width = npc.get_state()["length"], npc.get_state()["width"]

    # Pythagorean theorem
    dist = np.sqrt((ego_length / 2 + npc_length / 2) ** 2 + (ego_width / 2 + npc_width / 2) ** 2)

    # add 10% just in case
    dist = dist * 1.1
    return dist


class ScenarioRunner:
    def __init__(self, policy, save_dir: str | Path, seed: int = 0) -> None:
        start_ts = time.perf_counter()

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.file_path = self.save_dir / f"{seed}_{policy}.pkl.zst"

        self.seed = int(seed)
        self.crashed_vehicles = set()

        # initialize
        self.env = MetaDriveEnv(config=self.get_config())
        _, reset_info = self.env.reset()

        assert self.env.config["decision_repeat"] == 1, "Decision repeat must be 1"

        self.scenario_data = self.initialize_scenario_data()
        self.scenario_data["def.reset_info"] = reset_info

        self.timings = {"init_time": time.perf_counter() - start_ts, "agent_time": 0.0}

        if policy == 'adaptive':
            self.policy = AdaptivePolicy(self.env.agent)
        elif policy == 'expert':
            self.policy = ExpertPolicy(self.env.agent)
        elif policy == 'rule':
            self.policy = IDMPolicy(self.env.agent)
        else:
            raise ValueError(f"{policy} is not valid policy.")

        self.policy_name = policy

    def __del__(self):
        self.env.close()

    def get_crashed_vehicles(self) -> set:
        ret = set()
        ego = self.env.agent
        npcs = self.env.agent_manager.get_objects()

        # iterate over npc vehicles
        for npc in npcs.values():
            npc_state = npc.get_state()

            # if npc crashed
            if npc_state["crash_vehicle"]:

                # calculate the distance between them
                distance = np.linalg.norm(ego.position - npc.position)

                # calculate max_touching_distance, (collision threshold)
                max_dist = max_touching_distance(ego, npc)

                if npc.id is not ego.id and distance < max_dist:
                    ret.add(npc.id)

        return ret

    def get_vehicles_state(self) -> dict:
        vehicles = self.env.agent_manager.get_objects()
        return {k: v.get_state() for k, v in vehicles.items()}

    @cached_property
    def max_steps(self) -> int:
        distance = self.env.agent.navigation.total_length
        v_min = 2.0  # [m/s] # set minimal velocity to 2 m/s
        max_time = distance / v_min  # [s] maximum time allowed to reach the destination
        max_steps = round(max_time * WORLD_FPS)  # maximum number of simulation steps frames

        return max_steps

    def get_config(self, dr=1) -> dict:

        dt = 1 / WORLD_FPS
        # ===== Termination Scheme =====
        termination_scheme = dict(
            out_of_route_done=False,
            on_continuous_line_done=False,
            crash_vehicle_done=False,
            crash_object_done=False,
            crash_human_done=False,
        )
        # ===== Map Config =====
        map_config = {
            BaseMap.GENERATE_TYPE: MapGenerateMethod.BIG_BLOCK_NUM,
            BaseMap.GENERATE_CONFIG: 5,  # 20 blocks
        }

        return dict(
            # use_render=True,
            log_level=logging.DEBUG,  # logging.INFO # logging.DEBUG
            traffic_density=0.01,
            traffic_mode="respawn",
            # traffic_mode="hybrid",
            random_traffic=False,
            map_config=map_config,
            **termination_scheme,
            decision_repeat=dr,
            physics_world_step_size=dt,
            start_seed=self.seed,
            image_on_cuda=True,
        )

    def initialize_scenario_data(self) -> dict:
        """Get data from the environment"""
        data = {
            "def.seed": self.seed,
            "def.map_seq": self.env.current_map.get_meta_data()["block_sequence"],
            "def.vehicles_data": self.get_vehicles_state(),
            "def.spawn_lane_index": self.env.agent.config["spawn_lane_index"][-1],
            "def.distance": self.env.agent.navigation.total_length,
            "def.max_steps": self.max_steps,
            "def.env_config": self.env.config.get_serializable_dict()
        }

        return data

    def run_scenario(self, repeat=False):
        """
        run a scenario and save the results.

        Parameters:
        - repeat (bool): If True, runs the scenario even if data already exists. Default is False.
        """
        if scenario_file_exists(self.file_path) and not repeat:
            return

        scenario_start = time.perf_counter()
        steps_infos = self.state_action_loop()

        self.timings["scenario_time"] = time.perf_counter() - scenario_start

        # Close the env
        cleanup_start = time.perf_counter()
        self.env.close()
        self.timings["closing_time"] = time.perf_counter() - cleanup_start

        # save execution metadata
        self.scenario_data.update(self.timings)

        self.scenario_data["eval.steps_infos"] = steps_infos
        self.scenario_data["eval.n_crashed_vehicles"] = len(self.crashed_vehicles)

        json_string = json.dumps(self.scenario_data, indent=4, cls=MetaDriveJSONEncoder)
        utils.store_object(json_string, self.file_path)

    def state_action_loop(self) -> list:
        """Runs the simulation steps until max_steps limit hit"""
        steps_infos = []

        for _ in count():
            agent_start = time.perf_counter()
            action = self.policy.act()
            self.timings["agent_time"] += time.perf_counter() - agent_start

            obs, reward, terminated, truncated, info = self.env.step(action)

            if info["episode_length"] == self.max_steps:
                truncated = True
                info["max_step"] = True

            if info["crash_vehicle"]:
                self.crashed_vehicles.update(self.get_crashed_vehicles())

            steps_infos.append(info)

            if terminated or truncated:
                break

        return steps_infos


if __name__ == "__main__":
    pass
