import json

import pandas as pd
from tqdm import tqdm

import utils


def read_scenario(seed, ads):
    json_string = utils.import_object(f'result/{seed}_{ads}.pkl.zst')
    result = json.loads(json_string)

    ret = {'seed': result['def.seed'], 'map_seq': result['def.map_seq'], 'vehicles_data': result['def.vehicles_data'],
           'distance': result['def.distance'], 'max_steps': result['def.max_steps']}

    return ret


def distance_3d(x1, y1, z1, x2, y2, z2):
    return ((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2) ** 0.5


def parse_vehicles_dict(data: dict):
    vehicle_list = list(data.values())
    ego = vehicle_list[0]
    assert ego["type"] == "DefaultVehicle", "Error parsing"

    ret_vehicles = []
    for v in vehicle_list:
        vehicle = {}
        vehicle["distance_to_ego"] = distance_3d(*ego["position"], *v["position"])
        x, y, z = v["position"]
        vehicle["position_x"] = x
        vehicle["position_y"] = y
        vehicle["position_z"] = z
        vehicle["type"] = v["type"]
        vehicle["heading_theta"] = v["heading_theta"]
        vehicle["length"] = v["length"]
        vehicle["width"] = v["width"]
        vehicle["height"] = v["height"]
        vehicle["spawn_road"] = str(v["spawn_road"])
        vehicle["destination"] = str(v["destination"])
        ret_vehicles.append(vehicle)

    ret_vehicles = sorted(ret_vehicles, key=lambda x: x["distance_to_ego"])
    ret = {
        (f"vehicle_{i}_{key}" if i > 0 else f"ego_{key}"): value
        for i, vehicle in enumerate(ret_vehicles)
        for key, value in vehicle.items()
    }
    return ret


def normalize_vehicles_data(df: pd.DataFrame) -> pd.DataFrame:
    vehicles_data = df["vehicles_data"].apply(parse_vehicles_dict)
    vehicles_df = pd.json_normalize(vehicles_data).add_prefix("vehicles_data.")
    df = pd.concat([df, vehicles_df], axis=1)
    df = df.drop(columns=["vehicles_data"])

    return df


def normalize_map_data(df: pd.DataFrame) -> pd.DataFrame:
    map_df = pd.json_normalize(df["map_seq"])
    map_df = pd.concat(
        [pd.json_normalize(map_df[col]).add_prefix(f"{col}.") for col in map_df], axis=1
    )

    map_df = map_df.set_index(df.index)
    df = pd.concat([df, map_df.add_prefix("map_seq.")], axis=1)
    df = df.drop(columns=["map_seq"])
    return df


def main():
    start = 0
    end = 100000

    seeds = list(range(start, end))

    df = pd.DataFrame([read_scenario(seed, 'expert') for seed in tqdm(seeds)])
    df = normalize_vehicles_data(df)
    df = normalize_map_data(df)

    result = json.loads(df.to_json(orient='records'))
    utils.store_object(result, f'feature_{start}_{end}.pkl.zst')


if __name__ == "__main__":
    main()
