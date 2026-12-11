from pathlib import Path
import pickle
import numpy as np
import json
import sys
from controller import Robot, Supervisor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_SETTINGS_PATH = PROJECT_ROOT / "data" / "evaluation" / "settings.json"
EVALUATION_ENABLED = False
if EVALUATION_SETTINGS_PATH.is_file():
    evaluation_settings = json.loads(EVALUATION_SETTINGS_PATH.read_text(encoding="utf-8"))
    EVALUATION_ENABLED = bool(evaluation_settings.get("enabled", False))

robot = Supervisor() if EVALUATION_ENABLED else Robot()

if EVALUATION_ENABLED:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from evaluation import EvaluationLogger
timestep = int(robot.getBasicTimeStep())

left = robot.getDevice("gs0")
center = robot.getDevice("gs1")
right = robot.getDevice("gs2")
for sensor in (left, center, right):
    sensor.enable(timestep)

left_motor = robot.getDevice("left wheel motor")
right_motor = robot.getDevice("right wheel motor")
left_motor.setPosition(float("inf"))
right_motor.setPosition(float("inf"))

THRESHOLD = 700
SPEED = 0.8
TURN_SPEED = 0.0
SEARCH_SPEED = 0.6

model_path = PROJECT_ROOT / "models" / "mlp_pipeline.pkl"
if not model_path.is_file():
    raise FileNotFoundError(f"Trained model not found: {model_path}. Run scripts/train_mlp.py first.")
with model_path.open("rb") as f:
    model = pickle.load(f)
print(f"Loaded MLP from {model_path}")

last_action = None
last_turn = None
lost_since = None

evaluator = EvaluationLogger(robot, "mlp") if EVALUATION_ENABLED else None

while robot.step(timestep) != -1:
    l = left.getValue()
    c = center.getValue()
    r = right.getValue()

    # search behavior if sensors can't see the line
    if l >= THRESHOLD and c >= THRESHOLD and r >= THRESHOLD:
        if lost_since is None:
            lost_since = robot.getTime()
        if robot.getTime() - lost_since < 1.0:
            if last_turn == "left":
                left_speed, right_speed, action = -SEARCH_SPEED, SEARCH_SPEED, "search left"
            elif last_turn == "right":
                left_speed, right_speed, action = SEARCH_SPEED, -SEARCH_SPEED, "search right"
            else:
                left_speed, right_speed, action = 0.0, 0.0, "lost"
        else:
            left_speed, right_speed, action = 0.0, 0.0, "lost"
    else:
        lost_since = None
        readings = np.array([[l, c, r]], dtype=np.float64)
        action = str(model.predict(readings)[0])
        if action == "straight":
            left_speed, right_speed = SPEED, SPEED
        elif action == "left":
            left_speed, right_speed = TURN_SPEED, SPEED
            last_turn = "left"
        elif action == "right":
            left_speed, right_speed = SPEED, TURN_SPEED
            last_turn = "right"
        else:
            raise ValueError(f"Unexpected MLP action: {action!r}")

    left_motor.setVelocity(left_speed)
    right_motor.setVelocity(right_speed)

    if action != last_action:
        print(f"MLP action: {action} | Sensors: {l:.0f}, {c:.0f}, {r:.0f}")
        last_action = action

    if evaluator is not None and evaluator.update(l, c, r):
        left_motor.setVelocity(0.0)
        right_motor.setVelocity(0.0)
        break
