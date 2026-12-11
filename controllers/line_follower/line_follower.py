import csv
import uuid
from pathlib import Path
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_SETTINGS_PATH = PROJECT_ROOT / "data" / "evaluation" / "settings.json"
EVALUATION_ENABLED = False
if EVALUATION_SETTINGS_PATH.is_file():
    evaluation_settings = json.loads(EVALUATION_SETTINGS_PATH.read_text(encoding="utf-8"))
    EVALUATION_ENABLED = bool(evaluation_settings.get("enabled", False))

from controller import Robot, Supervisor
robot = Supervisor() if EVALUATION_ENABLED else Robot()

if EVALUATION_ENABLED:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from evaluation import EvaluationLogger
timestep = int(robot.getBasicTimeStep())

# Ground sensors
left = robot.getDevice("gs0")
center = robot.getDevice("gs1")
right = robot.getDevice("gs2")

left.enable(timestep)
center.enable(timestep)
right.enable(timestep)

# Wheel motors
left_motor = robot.getDevice("left wheel motor")
right_motor = robot.getDevice("right wheel motor")

left_motor.setPosition(float("inf"))
right_motor.setPosition(float("inf"))

THRESHOLD = 700
SPEED = 0.8
TURN_SPEED = 0.0
SEARCH_SPEED = 0.6

TRACK_NAME = "Monza"
DIRECTION = "clockwise"
START_POSITION = "bottom_straight"
# Set False for validation/test tracks
COLLECT_TRAINING_DATA = False

# Generate id
RUN_ID = uuid.uuid4().hex[:8]

last_action = None
last_turn = None
lost_since = None

evaluator = EvaluationLogger(robot, "rule_based") if EVALUATION_ENABLED else None

data_dir = PROJECT_ROOT / "data" / "demonstrations"

log_file = None
writer = None

if COLLECT_TRAINING_DATA:
    data_dir.mkdir(parents=True, exist_ok=True)
    filename = (
        f"{TRACK_NAME}_{DIRECTION}_"
        f"{START_POSITION}_{RUN_ID}.csv"
    )
    csv_path = data_dir / filename
    log_file = open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    )

    writer = csv.writer(log_file)
    writer.writerow([
        "time",
        "left_sensor",
        "center_sensor",
        "right_sensor",
        "action",
        "track",
        "direction",
        "start_position",
        "run_id"
    ])
    log_file.flush()

    print("=" * 50)
    print("TRAINING DATA COLLECTION ENABLED")
    print(f"Track: {TRACK_NAME}")
    print(f"Direction: {DIRECTION}")
    print(f"Start position: {START_POSITION}")
    print(f"Run ID: {RUN_ID}")
    print(f"Saving to: {csv_path}")
    print("=" * 50)

try:
    while robot.step(timestep) != -1:
        # Read ground sensors
        l = left.getValue()
        c = center.getValue()
        r = right.getValue()

        if c < THRESHOLD:
            left_speed = SPEED
            right_speed = SPEED
            action = "straight"
            lost_since = None

        elif l < THRESHOLD:
            left_speed = TURN_SPEED
            right_speed = SPEED
            action = "left"
            last_turn = "left"
            lost_since = None

        elif r < THRESHOLD:
            left_speed = SPEED
            right_speed = TURN_SPEED
            action = "right"
            last_turn = "right"
            lost_since = None

        else:

            # Remember when the line was first lost
            if lost_since is None:
                lost_since = robot.getTime()

            # Search for the line
            if robot.getTime() - lost_since < 1.0:
                if last_turn == "left":
                    left_speed = -SEARCH_SPEED
                    right_speed = SEARCH_SPEED
                    action = "search left"

                elif last_turn == "right":
                    left_speed = SEARCH_SPEED
                    right_speed = -SEARCH_SPEED
                    action = "search right"

                else:
                    left_speed = 0.0
                    right_speed = 0.0
                    action = "lost"

            else:
                left_speed = 0.0
                right_speed = 0.0
                action = "lost"

        left_motor.setVelocity(left_speed)
        right_motor.setVelocity(right_speed)

        if writer is not None:
            # Only record the three steering classes
            if action in ("left", "straight", "right"):
                writer.writerow([
                    robot.getTime(),
                    l,
                    c,
                    r,
                    action,
                    TRACK_NAME,
                    DIRECTION,
                    START_POSITION,
                    RUN_ID
                ])
                log_file.flush()

        if action != last_action:
            print(
                f"Action: {action} | "
                f"Sensors: {l:.0f}, {c:.0f}, {r:.0f}"
            )
            last_action = action

        if evaluator is not None and evaluator.update(l, c, r):
            left_motor.setVelocity(0.0)
            right_motor.setVelocity(0.0)
            break

finally:
    # Close CSV file at ends
    if log_file is not None:
        log_file.close()
        print("Training data CSV saved successfully.")
