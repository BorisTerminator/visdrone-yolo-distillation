"""Run the portable attitude controller against a MuJoCo rigid body."""

import argparse
from contextlib import contextmanager
import csv
import ctypes
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import mujoco


CONTROL_HZ = 250
FLIGHT_DIR = Path(__file__).resolve().parent
STATE = ctypes.c_float * 6
MOTORS = ctypes.c_float * 4


@contextmanager
def controller(cc="gcc"):
    with TemporaryDirectory(prefix="sg2002-flight-") as directory:
        library_path = Path(directory) / ("stabilizer.dll" if os.name == "nt" else "stabilizer.so")
        link_flags = ["-shared"] if os.name == "nt" else ["-shared", "-fPIC"]
        subprocess.run([cc, "-std=c99", "-Os", "-Wall", "-Wextra", "-Werror", *link_flags,
                        str(FLIGHT_DIR / "stabilizer.c"), "-o", str(library_path)], check=True)
        library = ctypes.CDLL(str(library_path))
        function = library.stabilize
        function.argtypes = [STATE, ctypes.c_float, ctypes.c_int, MOTORS]
        function.restype = None

        def step(state, collective, enabled=True):
            motors = MOTORS()
            function(STATE(*state), collective, enabled, motors)
            return tuple(motors)

        try:
            yield step
        finally:
            if os.name == "nt":
                # Windows locks a mapped DLL until it is unloaded.
                import _ctypes

                _ctypes.FreeLibrary(library._handle)


def attitude(quaternion):
    w, x, y, z = quaternion
    return (
        math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        math.asin(max(-1, min(1, 2 * (w * y - z * x)))),
        math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    )


def simulate(stabilize):
    model = mujoco.MjModel.from_xml_string((FLIGHT_DIR / "quad.xml").read_text(encoding="utf-8"))
    data = mujoco.MjData(model)
    initial_roll = math.radians(18)
    data.qpos[3:7] = [math.cos(initial_roll / 2), math.sin(initial_roll / 2), 0, 0]
    mujoco.mj_forward(model, data)

    target_height = 1.0
    max_total_thrust = model.actuator_gear[:, 2].sum()
    hover = -model.opt.gravity[2] * model.body_mass[1] / max_total_thrust
    physics_steps = round(1 / (CONTROL_HZ * model.opt.timestep))
    disturbance_step = 2 * CONTROL_HZ
    rows = []
    for tick in range(5 * CONTROL_HZ):
        if tick == disturbance_step:
            data.qvel[3:6] += [8.0, -6.0, 1.0]
        roll, pitch, yaw = attitude(data.qpos[3:7])
        # Ideal altitude and attitude measurements serve as a simulation fixture.
        # In a physical test the estimator must supply them from sensors.
        collective = hover + 0.20 * (target_height - data.qpos[2]) - 0.10 * data.qvel[2]
        data.ctrl[:] = stabilize((roll, pitch, yaw, *data.qvel[3:6]), collective)
        rows.append((data.time, data.qpos[2], math.degrees(roll), math.degrees(pitch),
                     math.degrees(yaw), *data.ctrl))
        mujoco.mj_step(model, data, nstep=physics_steps)

    return {
        "control_hz": CONTROL_HZ,
        "initial_tilt_deg": math.degrees(initial_roll),
        "post_disturbance_peak_tilt_deg": max(math.hypot(*row[2:4]) for row in rows[disturbance_step:]),
        "final_tilt_deg": math.hypot(*rows[-1][2:4]),
        "height_rmse_m": math.sqrt(sum((row[1] - target_height) ** 2 for row in rows) / len(rows)),
        "min_motor_command": min(min(row[5:]) for row in rows),
        "max_motor_command": max(max(row[5:]) for row in rows),
        "horizontal_drift_m": math.hypot(*data.qpos[:2]),
    }, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", default=os.environ.get("CC", "gcc"))
    parser.add_argument("--csv", type=Path, help="write the simulation trace")
    args = parser.parse_args()
    try:
        with controller(args.cc) as stabilize:
            summary, rows = simulate(stabilize)
    except (OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Could not build the host controller with {args.cc}: {error}")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["time_s", "height_m", "roll_deg", "pitch_deg", "yaw_deg",
                             "front_left", "front_right", "rear_right", "rear_left"])
            writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
