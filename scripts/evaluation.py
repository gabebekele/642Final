import csv
import json
import math
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "data" / "evaluation"

HEADERS = [
    "run_id", "track", "controller", "trial", "start_label",
    "start_x", "start_y", "start_heading_rad", "completed",
    "lap_time_s", "trial_duration_s", "line_loss_events", "failure_reason",
]
SECTOR_HEADERS = ["sector_1_s", "sector_2_s", "sector_3_s"]
HEADERS += SECTOR_HEADERS


def make_gate(node):
    # Position and forward direction of the gate
    x, y = node.getPosition()[:2]
    r = node.getOrientation()
    length = math.hypot(r[0], r[3])
    return (x, y), (r[0] / length, r[3] / length)


def crossed(prev, cur, gate, half_width):
    # Check if bot crossed gate forward
    (gx, gy), (tx, ty) = gate
    d0 = (prev[0] - gx) * tx + (prev[1] - gy) * ty
    d1 = (cur[0] - gx) * tx + (cur[1] - gy) * ty
    if not d0 < 0 <= d1:
        return False

    fraction = -d0 / (d1 - d0)
    px = prev[0] + fraction * (cur[0] - prev[0])
    py = prev[1] + fraction * (cur[1] - prev[1])
    side = (py - gy) * tx - (px - gx) * ty
    return abs(side) <= half_width


class EvaluationLogger:
    def __init__(self, robot, controller_name):
        self.robot = robot
        self.controller = controller_name

        settings = json.loads((RESULTS_DIR / "settings.json").read_text(encoding="utf-8"))
        self.track = str(settings["track"]).strip().lower()
        self.trial = int(settings["trial"])
        self.start_label = str(settings["start_label"])
        self.timeout = float(settings["max_trial_s"])
        self.loss_s = float(settings["line_loss_s"])
        self.fail_s = float(settings["persistent_loss_failure_s"])
        self.half_width = float(settings["gate_half_width_m"])
        self.threshold = float(settings.get("sensor_threshold", 700))

        self.me = robot.getSelf()
        if self.me is None:
            raise RuntimeError("Set supervisor TRUE in the .wbt world.")

        names = ("FINISH_GATE", "SECTOR_1_GATE", "SECTOR_2_GATE")
        gates = [robot.getFromDef(name) for name in names]
        if any(node is None for node in gates):
            raise RuntimeError("Missing FINISH_GATE, SECTOR_1_GATE, or SECTOR_2_GATE in the world.")
        self.finish = make_gate(gates[0])
        self.checkpoints = [make_gate(node) for node in gates[1:]]

        pos = self.me.getPosition()
        rot = self.me.getOrientation()
        self.start_xy = (pos[0], pos[1])
        self.start_heading = math.atan2(rot[3], rot[0])
        self.prev = self.start_xy
        self.start_time = robot.getTime()

        self.lap_start = None
        self.times = []
        self.lost_since = None
        self.loss_counted = False
        self.loss_events = 0
        self.finished = False
        self.run_id = uuid.uuid4().hex[:8]

        print(f"[EVAL] {self.track} | {controller_name} | trial {self.trial} | "
              f"start {self.start_label} | run {self.run_id}")

    def save(self, completed, now, reason=""):
        self.finished = True
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / f"{self.track}_results.csv"
        is_new = not path.exists() or path.stat().st_size == 0

        if not is_new:
            with path.open(newline="", encoding="utf-8") as f:
                existing_headers = next(csv.reader(f), [])
            if existing_headers != HEADERS:
                raise ValueError(f"Unexpected CSV columns in {path}")

        row = {
            "run_id": self.run_id,
            "track": self.track,
            "controller": self.controller,
            "trial": self.trial,
            "start_label": self.start_label,
            "start_x": round(self.start_xy[0], 6),
            "start_y": round(self.start_xy[1], 6),
            "start_heading_rad": round(self.start_heading, 6),
            "completed": int(completed),
            "lap_time_s": round(now - self.lap_start, 3) if completed else "",
            "trial_duration_s": round(now - self.start_time, 3),
            "line_loss_events": self.loss_events,
            "failure_reason": reason,
        }

        # Record the times between the start, sector gates, and finish
        marks = [self.lap_start] + self.times + ([now] if completed else [])
        parts = [round(b - a, 3) for a, b in zip(marks, marks[1:])]
        parts += [""] * (3 - len(parts))
        row.update(zip(SECTOR_HEADERS, parts))

        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=HEADERS)
            if is_new:
                writer.writeheader()
            writer.writerow(row)
        print(f"[EVAL] saved to {path}: {row}")

    def update(self, left, center, right):
        # Returns True when the evaluation run should stop
        if self.finished:
            return True
        now = self.robot.getTime()
        elapsed = now - self.start_time

        if min(left, center, right) >= self.threshold:
            if self.lost_since is None:
                self.lost_since = now
            lost_for = now - self.lost_since
            if lost_for >= self.loss_s and not self.loss_counted:
                self.loss_events += 1
                self.loss_counted = True
                print(f"[EVAL] line loss #{self.loss_events} at {elapsed:.2f}s")
            if lost_for >= self.fail_s:
                self.save(False, now, "persistent_line_loss")
                return True
        else:
            self.lost_since = None
            self.loss_counted = False

        pos = self.me.getPosition()
        xy = (pos[0], pos[1])
        prev, self.prev = self.prev, xy

        # First finish crossing starts the timer; next two gates mark sectors
        if self.lap_start is None:
            if crossed(prev, xy, self.finish, self.half_width):
                self.lap_start = now
        elif len(self.times) < len(self.checkpoints):
            if crossed(prev, xy, self.checkpoints[len(self.times)], self.half_width):
                self.times.append(now)
        elif crossed(prev, xy, self.finish, self.half_width):
            self.save(True, now)
            return True

        if elapsed >= self.timeout:
            self.save(False, now, "timeout")
            return True
        return False