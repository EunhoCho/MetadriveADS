import csv
import json
import logging
import multiprocessing
import warnings

from tqdm import tqdm

import utils

warnings.simplefilter(action='ignore', category=FutureWarning)

from scenario_runner import ScenarioRunner

for logger_name in logging.root.manager.loggerDict:
    logger = logging.getLogger(logger_name)
    logger.handlers = []
    logger.propagate = False

logging.getLogger().handlers = []


def summarize(seeds, ads_list):
    with open(f'summarize_{seeds[0]}_{seeds[-1] + 1}.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['seed']
        for ads in ads_list:
            header.append(f'{ads}_score')
            header.append(f'{ads}_efficiency')

        writer.writerow(header)

        for seed in seeds:
            row = [seed]

            for ads in ads_list:
                print(f"Seed {seed}, ADS {ads}")
                json_string = utils.import_object(f'result/{seed}_{ads}.pkl.zst')
                result = json.loads(json_string)
                route_ratio = 1.0
                penalty_point = 1.0
                crash_types = ['crash_vehicle', 'crash_object', 'crash_building', 'crash_human', 'crash_sidewalk']

                crashed = {}
                for crash in crash_types:
                    crashed[crash] = False

                for i, step in enumerate(result['eval.steps_infos']):
                    for crash in crash_types:
                        if crashed[crash] != step[crash]:
                            if not crashed[crash]:
                                print(f"{crash} at step {i + 1}")
                                if crash == 'crash_vehicle':
                                    penalty_point += 0.7
                                elif crash == 'crash_human':
                                    penalty_point += 1.0
                                else:
                                    penalty_point += 0.6

                            crashed[crash] = step[crash]

                    # FINAL
                    if step['out_of_road']:
                        print(f"Out of Road at step {i + 1}")
                        route_ratio = step['route_completion']
                    if step['arrive_dest']:
                        print(f"Arrive Destination at step {i + 1}")
                    if step['max_step']:
                        print(f"Max Step at step {i + 1}")
                        route_ratio = step['route_completion']
                        penalty_point += 0.4

                score = route_ratio / penalty_point
                efficiency = len(result['eval.steps_infos']) / result['agent_time']

                print(f"Driving Score: {route_ratio / penalty_point:.2f}")
                print(f"Inference Speed: {len(result['eval.steps_infos']) / result['agent_time']:.2f}steps per second")

                row.append(score)
                row.append(efficiency)

            writer.writerow(row)


def run_single_scenario(args):
    ads, seed = args  # 인자를 풀어서 사용
    runner = ScenarioRunner(ads, 'result', seed)
    runner.run_scenario(repeat=False)
    del runner


def main():
    start = 10000
    end = 100000
    seeds = list(range(start, end))

    ads_list = ['expert', 'rule']
    tasks = [(ads, seed) for seed in seeds for ads in ads_list]

    with multiprocessing.Pool(processes=16) as pool:
        list(tqdm(pool.imap_unordered(run_single_scenario, tasks), total=len(tasks), desc="Running Simulation"))

    summarize(seeds, ads_list)


if __name__ == "__main__":
    multiprocessing.set_start_method('spawn')
    main()
