"""Compare three handover rules on a generated route and cell layout."""

import csv
import sys

import numpy as np

from toponet.baselines.controllers import (
    A3StyleController,
    ImmediateSignalController,
    LoadAwareController,
)
from toponet.data.graph import build_neighbor_graph
from toponet.data.movement import RouteMotion
from toponet.envs.handover import HandoverEnvironment
from toponet.envs.radio import RadioSettings


def run(controller):
    xy = np.array([[0.0, 0.0], [140.0, 20.0], [280.0, 0.0]])
    cells = [
        {
            "site_id": index,
            "assumed_load_fraction": load,
            "prb_capacity": 100,
            "downlink_frequency_mhz": 1815.0,
            "tx_power_dbm": 43.0,
            "height_m": 30.0,
        }
        for index, load in enumerate((0.15, 0.80, 0.35), start=1)
    ]
    motion = RouteMotion([[0.0, 0.0], [295.0, 0.0]], [0.0, 295.0])
    neighbors, _ = build_neighbor_graph(xy, radius_m=185.0)
    env = HandoverEnvironment(
        cells, xy, neighbors, motion,
        radio_settings=RadioSettings(shadowing_std_db=0.0),
    )
    obs = env.reset(traffic_seed=7, radio_seed=107)
    done = False
    while not done:
        obs, done, _ = env.step(controller.act(obs))
    stats = env.summary()
    return (
        controller.name,
        f'{stats["elapsed_s"]:.1f}',
        f'{stats["mean_user_delivered_mbps"]:.3f}',
        stats["handovers"],
        stats["ping_pongs"],
    )


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("controller", "duration_s", "throughput_mbps", "handovers", "ping_pongs"))
    for controller in (A3StyleController(), ImmediateSignalController(), LoadAwareController()):
        writer.writerow(run(controller))


if __name__ == "__main__":
    main()
