"""Read local joint telemetry only. Keep episodes intact across splits."""
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HISTORY = 32
HORIZON = 20
STRIDE = 4
JOINTS = ["left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw",
          "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw"]
Q = "observation.left_arm.q"


def read_h2(path):
    import pyarrow.parquet as pq

    episodes = []
    columns = [Q, Q + ".valid", "frame_index", "timestamp", "annotation.phase",
               "recording.segment_id", "recording.original_grid_frame"]
    with ZipFile(path) as archive:
        meta = json.loads(archive.read(next(n for n in archive.namelist()
                                            if n.endswith("/meta/info.json"))))
        if meta["robot_type"] != "unitree_h2" or meta["features"][Q]["names"] != JOINTS:
            raise ValueError("Unexpected robot or joint order in H2 archive")
        members = sorted(n for n in archive.namelist() if re.search(r"/data/.+/episode_\d+\.parquet$", n))
        for member in members:
            # Read a single Parquet member at a time, with no extraction or video access.
            table = pq.read_table(io.BytesIO(archive.read(member)), columns=columns, use_threads=False)
            values = table.to_pydict()
            order = np.argsort(values["frame_index"], kind="stable")
            q = np.asarray(values[Q], dtype=np.float32)[order]
            valid = (np.asarray(values[Q + ".valid"], dtype=np.float32)[order] > 0.5).all(1)
            valid &= np.isfinite(q).all(1)
            segment = np.asarray(values["recording.segment_id"])[order]
            frame = np.asarray(values["frame_index"])[order]
            original = np.asarray(values["recording.original_grid_frame"])[order]
            ts = np.asarray(values["timestamp"])[order]
            dt = np.diff(ts)
            continuous = ((np.diff(frame) == 1) & (np.diff(original) == 1)
                          & (segment[1:] == segment[:-1]) & (dt > 0)
                          & (dt < 1.5 / meta["fps"]))
            episode = int(Path(member).stem.split("_")[-1])
            episodes.append((episode, q, valid, continuous, np.asarray(values["annotation.phase"])[order]))
    return episodes, float(meta["fps"])


def synthetic():
    """Controlled approach, wrist turn and retreat; deterministic independent episodes."""
    rng = np.random.default_rng(725)
    t = np.arange(330) / 30
    episodes = []
    for i in range(107):
        times = t * rng.uniform(0.85, 1.25) + rng.uniform(-0.35, 0.35)
        step = lambda center, width: (1 + np.tanh((times - center) / width)) / 2
        reach = step(2.5, 0.55) - step(8, 0.65)
        turn = step(5.4, 0.27) - step(7.2, 0.38)
        angles = rng.normal(0, 0.10, 7) + reach[:, None] * np.array(
            [.6, -.4, .35, .85, .1, -.15, .1]) * rng.uniform(.74, 1.26, 7)
        angles += turn[:, None] * np.array([.04, .08, -.03, .12, .62, .26, -.27])
        ripple = np.exp(-((times - 5.4) / .6) ** 2) * np.sin(2 * np.pi * 3 * times)
        angles[:, 4:] += .035 * ripple[:, None]
        angles += rng.normal(0, .002, angles.shape)
        phase = np.select([times < 4.6, times < 7.6], ["approach", "turn"], "retreat")
        episodes.append((i, angles.astype(np.float32), np.ones(t.size, bool),
                         np.ones(t.size - 1, bool), phase))
    return episodes, 30.


def make_splits(episodes):
    """Group eligible sliding windows by source episode before assignment."""
    windows = {}
    size = HISTORY + HORIZON
    for ep, q, valid, continuous, phase in episodes:
        starts = [i for i in range(0, len(q) - size + 1, STRIDE)
                  if valid[i:i + size].all() and continuous[i:i + size - 1].all()]
        if starts:
            windows[ep] = (np.stack([q[i:i + size] for i in starts]), starts,
                           [str(phase[i + HISTORY - 1]) for i in starts])
    ids = np.random.default_rng(42).permutation(sorted(windows)).tolist()
    if len(ids) < 10:
        raise ValueError(f"Only {len(ids)} episodes have valid windows")
    n_train, n_val = int(.70 * len(ids)), int(.15 * len(ids))
    groups = [ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]]
    result = {}
    for label, group in zip(("train", "val", "test"), groups):
        values, indexes, phases = [], [], []
        for ep in group:
            q, starts, phase = windows[ep]
            values.append(q)
            indexes.extend((ep, start) for start in starts)
            phases.extend(phase)
        result[label] = (np.concatenate(values), np.array(indexes), np.array(phases))
    return result, dict(zip(result, groups))

