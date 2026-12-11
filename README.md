# Learning-Based Line Following Across F1-Inspired Circuits

**MSML 642 — Self-Learning Line-Following Robot**  
**Repository:** https://github.com/gabebekele/642Final

This project tests whether a multilayer perceptron (MLP) can learn steering decisions from a rule-based line follower and use them on unfamiliar tracks. I used the standard **Webots e-puck** with three ground sensors, collected demonstrations on an Oval and an S-Curve, and compared the learned controller with its teacher on Monza-, Rio-, and Bahrain-inspired circuits.

The objective is **imitation and generalization**, not making the MLP faster than its teacher. Offline action prediction and actual lap completion are evaluated separately.

## Project files

```text
642Final/
├── controllers/
│   ├── line_follower/line_follower.py   # Rule-based teacher and data collection
│   └── mlp_controller/mlp_controller.py # MLP steering and line-loss recovery
├── data/
│   ├── demonstrations/                 # 16 labeled CSV demonstrations
│   └── evaluation/
│       ├── settings.json
│       ├── monza_results.csv
│       ├── rio_results.csv
│       └── bahrain_results.csv
├── models/
│   ├── mlp_pipeline.pkl                # Frozen model used for final evaluation
│   └── training_metrics.json           # Held-out classification metrics
├── scripts/
│   ├── train_mlp.py
│   └── evaluation.py
├── textures/                           # Track images referenced by worlds
├── worlds/                             # Webots worlds (.wbt)
├── notebooks/
│   └── results_analysis.ipynb          # Analysis of saved evaluation results
├── requirements.txt
└── README.md
```

## 1. Requirements and installation

The worlds were created for **Webots R2025a**, and the recorded Python environment used **Python 3.12**. The Python dependencies are pinned in `requirements.txt`:

| Package | Version |
| --- | --- |
| NumPy | 2.5.5 |
| pandas | 3.1.1 |
| SciPy | 1.18.1 |
| scikit-learn | 1.9.1 |

Install Webots and Python 3.12 separately. From PowerShell, open the project root (the directory containing `requirements.txt`) and create an environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

In **Webots → Tools → Preferences → General**, set the **Python command** to the full path of your new interpreter, for example:

```text
C:\path\to\642Final\.venv\Scripts\python.exe
```

Do not include quotation marks in that preference. Open the `.wbt` files from this project's `worlds` directory, so Webots can find the sibling `controllers` directory.

To check that the included model is loadable with the environment:

```powershell
.\.venv\Scripts\python.exe -c "import pickle; from pathlib import Path; model=pickle.loads(Path('models/mlp_pipeline.pkl').read_bytes()); print(type(model).__name__)"
```

Only load pickle files from sources you trust. The checkpoint, demonstration CSVs, track textures, and evaluation CSVs are all included here; no separate dataset or pretrained-model download is necessary. The Webots worlds reference **standard Webots PROTO assets** from the Webots R2025a GitHub release, so Webots may need an internet connection when first resolving those assets.

## 2. Tracks and experiment split

| World | Role | Trial count |
| --- | --- | --- |
| `worlds/oval_training.wbt` | Oval demonstrations | 8 Oval runs total (both directions) |
| `worlds/oval_training_reverse.wbt` | Reverse Oval demonstrations | Included in the 8 Oval runs |
| `worlds/SS_training.wbt` | S-Curve demonstrations | 8 S-Curve runs total (both directions) |
| `worlds/monza_eval.wbt` | Validation | 5 trials per controller |
| `worlds/rio.wbt` | Final testing | 10 trials per controller |
| `worlds/bahrain.wbt` | Final testing | 10 trials per controller |
| `worlds/bahrain_presentation_marked.wbt` | Optional demonstration world with visible gate markers | Not used for the reported numeric results |

The circuit textures were drawn using real F1 layouts as references, then adapted for the scale and line-following setup in Webots. The worlds use the standard e-puck model, without changes to its physical properties or ground sensor placement.

The Oval and S-Curve runs were recorded **clockwise and counterclockwise** so the teacher demonstrations include left and right turns. The Monza, Rio, and Bahrain layouts introduce different corners and more complex sequences than the training tracks.

## 3. Data collection and MLP training

### Demonstration format

The rule-based teacher logs the three sensor readings and the selected steering action (`left`, `straight`, or `right`) to the CSVs in `data/demonstrations/`. There are **16 runs / 178,246 observations** in the supplied dataset.

The training code reserves four entire demonstrations as its offline holdout set:

| Track | Direction | Start position |
| --- | --- | --- |
| Oval | Clockwise | `top_straight` |
| Oval | Counterclockwise | `curve_2` |
| S-Curve | Clockwise | `curve_1` |
| S-Curve | Counterclockwise | `bottom_straight` |

The other 12 runs are used for offline training. The training script keeps every third observation from training runs to reduce repeated, similar sensor readings, but evaluates on **all 47,611 held-out observations**. After that evaluation, it creates a new final model trained on every third observation from **all 16 demonstrations (59,419 training samples)**.

### Model configuration

| Setting | Value |
| --- | --- |
| Features | `left_sensor`, `center_sensor`, `right_sensor` |
| Outputs | `left`, `straight`, `right` |
| Pipeline | `StandardScaler` → `MLPClassifier` |
| Hidden layers | `(32, 16)` |
| Activation / solver | ReLU / Adam |
| Batch size | 256 |
| Max iterations | 100 |
| `n_iter_no_change` | 10 |
| Random seed | **42** |

### Reproduce offline training

**Important:** Training overwrites `models/mlp_pipeline.pkl` and `models/training_metrics.json`. Those checked-in files are the model and metrics associated with the reported experiments. To retain the exact checkpoint for closed-loop evaluation, **make a separate copy of the repository before rerunning training**.

From the root of that separate copy:

```powershell
.\.venv\Scripts\python.exe scripts\train_mlp.py
```

Expected offline results (allowing for software/platform differences): **99.9664% action accuracy**, **0.9995 macro F1**, and **47,611 held-out samples**. These figures measure imitation of teacher labels on recorded readings—not lap-completion probability.

### Collecting new demonstrations (Optional)

1. Open a training world in Webots and select the `line_follower` controller.
2. In `controllers/line_follower/line_follower.py`, set `COLLECT_TRAINING_DATA = True`. Change `TRACK_NAME` to `"oval"` or `"s_curve"`, and set `DIRECTION` and `START_POSITION` for the current run.
3. Position and orient the robot for that run. Reset the world and press Play.
4. The controller writes a new CSV in `data/demonstrations/`. Set `COLLECT_TRAINING_DATA = False` when finished.

The published training script **expects exactly 16 demonstration CSVs**. Collect new examples in a separate copy or folder if you want to preserve the reported split and metrics. During original demonstration collection, the teacher's forward wheel speed was **1.2**; the supplied controllers are now set to **0.8** for final evaluation.

## 4. Run the controllers in Webots

1. Open `worlds/monza_eval.wbt`, `worlds/rio.wbt`, or `worlds/bahrain.wbt` in Webots.
2. Select the **E-puck** robot node in the scene tree.
3. Set the robot's `controller` field to `line_follower` (rule-based baseline) or `mlp_controller` (learned controller).
4. Save the world, reset the simulation, and press Play. When using `mlp_controller`, confirm the console prints that the MLP model was loaded.

The final controller settings are:

| Parameter | Value |
| --- | --- |
| Ground sensor threshold | 700 |
| Forward wheel speed | 0.8 |
| Turning inner-wheel speed | 0.0 |
| Line-search wheel speed | 0.6 |
| Rule-based search window | 1.0 simulated second |

Both controllers translate `left`, `straight`, and `right` into the same wheel speeds. The MLP predicts normal steering actions; when all three sensors miss the line, the MLP-based controller uses the same predefined line-search behavior as the baseline.

## 5. Run the automated evaluation

`data/evaluation/settings.json` controls evaluation. **The submitted `settings.json` has `"enabled": true`**, so starting an evaluation world can append new trial records to the results CSVs. Before running a demonstration without recording results, set `"enabled": false` and reset the world. Preserve the supplied results files when reproducing the published analysis.

For a recorded baseline trial on Bahrain, use:

```json
{
  "enabled": true,
  "track": "bahrain",
  "trial": 1,
  "start_label": "baseline",
  "max_trial_s": 600.0,
  "line_loss_s": 0.3,
  "persistent_loss_failure_s": 3.0,
  "gate_half_width_m": 0.05,
  "sensor_threshold": 700
}
```

Before recording new trials, **back up the official CSV files or work in a separate copy**. The evaluator appends records; it does not replace previous rows.

For each evaluation:

1. Open the relevant `.wbt` world in the `worlds/` folder. The robot must have `supervisor TRUE`, which the supplied evaluation worlds already use.
2. Set `track`, `trial`, and `start_label` in `settings.json`. The accepted track names are `monza`, `rio`, and `bahrain`.
3. Place the e-puck at the desired start pose. To reproduce a recorded trial, use its `start_x`, `start_y`, and `start_heading_rad` from the corresponding supplied results CSV. Keep the robot's existing Z height; `start_heading_rad` is the orientation around the Z axis. The initial world pose is a baseline reference, while the offset trials require adjusting the pose manually.
4. Choose one controller (`mlp_controller` or `line_follower`), save/reset the Webots world, and run it.
5. Repeat using the **same starting X, Y, and heading** for the other controller. The official study used five paired trials on Monza and ten on each of Rio and Bahrain.

The evaluator uses `FINISH_GATE`, `SECTOR_1_GATE`, and `SECTOR_2_GATE` in each evaluation world. The **first forward finish-line crossing starts the lap timer**. It then records Sector 1 and Sector 2 crossings; the next forward finish crossing completes the lap and records the three sector times. It also counts sustained line-loss events and ends a run after a persistent loss or timeout.

The data are appended to:

- `data/evaluation/monza_results.csv`
- `data/evaluation/rio_results.csv`
- `data/evaluation/bahrain_results.csv`

**Evaluation settings:** A line-loss event is counted once the line has been missing for at least **0.3 s**. A sustained loss of **3.0 s** ends the run. The maximum trial duration is **600 s**, and gate half-width is **0.05 m**. Durations are simulation time, not elapsed wall-clock time.

**Experimental qualification:** Bahrain pilot testing showed that forward wheel speed 1.2 caused line loss at a tight early turn. The final experiments used **0.8 for both controllers** without retraining the MLP. Bahrain was therefore not an entirely untouched test circuit. The trained controller also retains rule-based recovery behavior.

## 6. Final results

The table below comes from the included `monza_results.csv`, `rio_results.csv`, and `bahrain_results.csv`. Average lap time is calculated from **completed trials only**.

| Track | MLP completion | Rule-based completion | MLP mean lap (s) | Rule-based mean lap (s) |
| --- | ---: | ---: | ---: | ---: |
| Monza | 5/5 (100%) | 5/5 (100%) | 136.832 | 136.832 |
| Rio | 10/10 (100%) | 10/10 (100%) | 369.773 | 369.744 |
| Bahrain | 9/10 (90%) | 9/10 (90%) | 260.007 | 259.968 |

Across the two final testing tracks (Rio and Bahrain), **both controllers completed 19/20 trials (95%)**. Both failed Bahrain Trial 8 (`rotate_-0.1_rad`), showing a shared sensitivity to the starting orientation. Their mean successful lap times differ by less than 0.04 seconds on each circuit.

The saved offline holdout metrics in `models/training_metrics.json` are **99.9664% accuracy**, **0.9995 macro F1**, with the class order `left`, `straight`, `right` and confusion matrix:

| Actual \ Predicted | Left | Straight | Right |
| --- | ---: | ---: | ---: |
| Left | 5,934 | 0 | 0 |
| Straight | 15 | 36,332 | 0 |
| Right | 0 | 1 | 5,329 |

### Reproduce the results in Google Colab

The notebook [`notebooks/results_analysis.ipynb`](notebooks/results_analysis.ipynb) reproduces the completion-rate chart, per-controller results summary, and held-out confusion matrix from the included CSV and JSON files. No separate PowerShell analysis script is required.

1. Open `notebooks/results_analysis.ipynb` from the repository in Google Colab (**File → Open notebook → GitHub**) or upload the notebook file to Colab.
2. In the notebook's first code cell, use the following settings:

   ```python
   SOURCE = "github"
   GITHUB_URL = "https://github.com/gabebekele/642Final"
   COMMIT_OR_TAG = "msml642-final"
   ```

   Create the `msml642-final` tag after committing the final project files. Until the tag exists, set `COMMIT_OR_TAG = ""` to use the default branch; alternatively, supply the exact commit hash.
3. Select **Runtime → Run all**. The notebook reads `monza_results.csv`, `rio_results.csv`, `bahrain_results.csv`, and `training_metrics.json` from GitHub.
4. Inspect the results table and figures in the notebook. The generated files under `report_outputs/` include `results_summary.csv`, `completion_rates.png`, `confusion_matrix.csv`, and `confusion_matrix.png`.

**No manual dataset uploads or separate model downloads are needed to reproduce the reported results.** The Colab workflow reads the repository's saved data and metrics; it does not need to launch Webots.

The notebook checks the expected trial counts (5 per controller on Monza; 10 each on Rio and Bahrain), calculates completion rates and average lap times from completed runs only, and sums line-loss events across all trials. It does **not** retrain the model, launch Webots, or change the supplied data. The circuit illustrations used in the paper are included in `textures/`. Sector data for individual trials are recorded in the `sector_1_s`, `sector_2_s`, and `sector_3_s` columns of the evaluation CSVs.

## 7. Reproducibility and submission

The repository includes the source code, fixed demonstration dataset, evaluation CSVs, Webots worlds and textures, pinned Python dependencies, the Colab analysis notebook, `training_metrics.json`, and the **frozen `mlp_pipeline.pkl` checkpoint used for the reported laps**.

The [GitHub repository](https://github.com/gabebekele/642Final) is publicly accessible, and the final submitted version is identified by the **`msml642-final` Git tag**, which provides a fixed reference to the exact project files, trained model, and evaluation results used in the study.

To retrieve the submitted version, clone the repository and check out the tag:

```powershell
git clone https://github.com/gabebekele/642Final.git
cd 642Final
git checkout msml642-final
```

The setup, training, evaluation, and results analysis instructions above describe how to reproduce the experiments and reported findings.

**Repository maintenance:** The repository excludes `.venv/`, `__pycache__/`, and Webots `.wbproj` temporary files. Since the evaluator appends new trials to the evaluation CSVs, reproduction tests should be performed using a separate copy of the project to preserve the original results.

## Software and related work

- [Webots](https://cyberbotics.com/) — simulator and standard e-puck robot assets.
- [scikit-learn](https://scikit-learn.org/) — preprocessing, MLP classification, and offline metrics.
- Leal, H. M., Barbosa, R. S., and Jesus, I. S. (2025), *Control of a Mobile Line-Following Robot Using Neural Networks*, *Algorithms*, 18(1), 51. https://doi.org/10.3390/a18010051
- Minaya, C., Rosero, R., Zambrano, M., and Catota, P. (2024), *Application of Multilayer Neural Networks for Controlling a Line-Following Robot in Robotic Competitions*, *Journal of Automation, Mobile Robotics and Intelligent Systems*, 18(1), 35–42. https://doi.org/10.14313/JAMRIS/1-2024/4
