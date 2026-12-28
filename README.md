# ParkPilot ML

A reproducible machine learning experimentation platform for autonomous RC parking in a 2D virtual environment. The project uses synthetic camera images and expert demonstrations to train perception and navigation independently, then combines them in an interactive workbench. The virtual car is the testbed for research on generalization and sequential decision-making; hardware deployment is deferred.

## Research questions

| Question | Experiment | Main measure |
| --- | --- | --- |
| Q1. How much training data is necessary? | Train a compact U-Net on nested 10%, 25%, 50%, and 100% subsets of training layouts. | Foreground mean IoU on ID and OOD images |
| Q2. Does synthetic variation improve generalization? | Compare a constant-palette control to randomized RGB images using identical layout splits and masks. | ID vs. OOD foreground IoU, localization error |
| Q4. Can a neural network imitate a classical algorithm? | Behavior-clone the A* motion expert; compare in closed loop on held-out layouts. | Parking success, collisions, timeouts, premature stops, route efficiency |

A fixed color-threshold segmentation baseline helps interpret the learned visual model. Exact reproducibility instructions and caveats are in [vision experiments](VISION_EXPERIMENTS.md), [learned navigation](NAVIGATION.md), and [dataset audit and methods](docs/eda.md).

## Setup

Run the commands from the repository root. Python 3.12 was used for the CPU experiments.

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS or Linux**

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The base dependencies run the generator, EDA, A* simulator, and the exported NumPy navigation model on CPU. For training and neural segmentation inference, install PyTorch in the same environment:

```sh
python -m pip install torch
```

For a GPU installation (including an RTX 5070 on Windows), use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) instead of the generic torch command above. Select Windows, pip, Python and a CUDA build compatible with your GPU and installed NVIDIA driver. Then verify the actual device:

```sh
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Training accepts `--device auto` (use CUDA when available, otherwise CPU), `--device cpu`, or `--device cuda`. The first experiments were run on CPU; GPU execution is supported by the training code but has not been verified on a 5070. SciPy is optional (`python -m pip install scipy`): it can accelerate connected components in the camera integration, which also has a fallback implementation. The fixed-threshold baseline uses NumPy, not OpenCV.

Run the tests:

```sh
python -m unittest -v
```

All 22 tests passed on CPU in the first experiment phase. The local HTTP endpoints and JavaScript syntax were verified; direct browser interaction could not be verified in the cloud environment because loopback browser access was unavailable.

## Interactive workbench

```sh
python interactive.py
```

Open **http://127.0.0.1:8765** in a browser. No external web service is required. Choose **Obstacle** and drag rectangles onto the scene; click to place the car and parking zone, adjusting their heading with the slider. Remove obstacles with the erase tool. Choose a controller and press **Go** to compute a complete closed-loop simulation and replay the resulting wheel commands. Reset the car to rerun the same layout with a different controller.

Four modes:

- **A* expert:** plans using the exact simulated pose and obstacle geometry.
- **Behavior cloning:** predicts wheel actions from exact current geometry using trained model weights; no expert route is supplied at inference.
- **Color CV + behavior cloning:** reconstructs geometry from simple segmentation of the synthetic camera image.
- **U-Net + behavior cloning:** reconstructs geometry from the trained segmentation model, then predicts motion actions.

Camera modes use known synthetic calibration and a visual heading marker; the controller receives estimated scene geometry, not ground-truth positions from labels. Parking and collision outcomes use the actual simulated world. The workbench reports the trial outcome, distance, duration, final heading error, and recent runs; the camera and mask views help diagnose perception failure. Learned controllers can fail, and the demo reports those failures instead of silently switching to A*.

The default checkpoint paths are `navigation-results/navigation_policy.json.gz` and `vision-results/random_100.pt`. A mode that needs a missing checkpoint is unavailable until you train or supply the checkpoint. To override paths or run vision inference on a compatible GPU:

```sh
python interactive.py --policy navigation-results/navigation_policy.json.gz --vision vision-results/random_100.pt --device cuda
```

Use `--device cpu` (default) if CUDA is unavailable. Learned navigation inference itself is NumPy/CPU. The server listens only on localhost; use Ctrl+C in the terminal to stop it.

## Dataset generation and audit

The headless generator is CPU-only. After generating data, inspect a sample expert plan with `python show_route.py dataset/ParkPilot-test.zip --out route.svg` and open the resulting SVG to see the route.

Download the four data ZIPs and the manifest into one folder, without unzipping them, or generate the complete data locally:

```sh
python generate.py --out dataset --seed 78103 --layouts 700 150 150 250 --frames 12 --width 320 --workers 4 --audit-every 12
python validate.py dataset --preview preview.png
```

For a small practice dataset, change the output path to `smoke-data` and use `--layouts 4 2 2 4 --frames 4 --width 256 --workers 2 --audit-every 1`. Output must be a fresh directory. Use `--workers 1` on a laptop if necessary. Layout IDs and all random draws are deterministic by seed, split and layout index, independent of worker count. Require the same Python/dependency versions to compare archive SHA-256 hashes across machines, since image codecs and float implementations can vary. The validation script relies on Python assert statements; don't run it with `python -O`.

## Data and splits

Each split ZIP includes `images/*.jpg` (RGB), `masks/*.png` (uint8 semantic), `instances/*.png` (uint8 per-image instance), `samples.jsonl`, `episodes.jsonl` and `schema.json`. `manifest.json` gives exact counts and checksum per archive. Layout IDs are disjoint, and the validator checks geometry and RGB content hashes for duplicates. Keep all views from the same layout together. Train/validation/test are independently generated from the same recipe; OOD uses more obstacles, different zone heading distribution and stronger appearance/perspective variation. OOD is a deliberate **synthetic** stress test, not real camera footage or evidence of sim-to-real transfer.

- **Perception:** semantic IDs 0 background, 1 car, 2 obstacle, 3 parking zone. In each sample row, `boxes` contains visible instance rectangles with integer xyxy pixel-edge coordinates (right/bottom exclusive), class IDs, and IDs matching the instance PNG. Pixel origin is top left. Metadata gives projected vehicle and goal centres, vehicle nose point, and ground-truth car pose in centimetres/degrees. The registered RGB and masks share the same scene transform; appearance effects alter RGB only. Treat RGB as input and pose/masks/boxes as labels, not additional model features.
- **Navigation:** `episodes.jsonl` contains one trial per base layout, independent from perception frame sampling. Use pose, goal, and obstacle rectangles at the current step as observations for a privileged-state baseline. The array columns in each transition are `x_cm y_cm heading_deg left_cm_s right_cm_s dt_s next_x_cm next_y_cm next_heading_deg`. Use **left/right and duration** as the expert action; duration varies near primitive boundaries. If training a fixed-step policy, resample the rollout first. The next state, route, expert future commands and planner status are evaluation/label data, not inputs to a policy. World origin is bottom-left and positive heading is counterclockwise. The final stopped action marks the terminal state. Failed planner trials retain their geometry and reason, with no expert labels; perception images are still generated from safe poses.
- **Expert:** grid A* searches a conservative vehicle-clearance map and smooths the resulting centre path using collision-safe line-of-sight. A differential-drive expert pivots in place and follows straight segments with exact model integration, then aligns and stops fully within the blue zone. It is not an orientation-state A* or a shortest-time planner. Conservative padding can reject feasible manoeuvres and reported no-path means no route found by this implementation, not physical impossibility. Every successful episode is replayed analytically by validation; a deterministic sample also goes through the original polygon-collision stepping implementation during generation.

Load images without extracting:

```python
from dataset import VisionData, episodes
d = VisionData("dataset/ParkPilot-train.zip")
rgb, mask, labels = d[0]   # HWC uint8, HW uint8, dict
trial = next(episodes("dataset/ParkPilot-train.zip", successful_only=True))
d.close()
```

## Reproduce the experiments

Start by checking the data and inspecting its class/trajectory distribution. The original dataset contains **15,000 annotated images and 44,571 expert transitions across 1,250 distinct layouts**.

```sh
python eda.py dataset --out docs/eda_results.json
```

The [EDA report](docs/eda.md) explains the important findings: exact split integrity, severe segmentation class imbalance, different obstacle and camera distributions, variable-duration motion labels, and expert no-path cases.

### Perception (Q1 and Q2)

```sh
python vision_data.py --data dataset --out local-vision/color_metrics.json
python vision_ml.py --data dataset --out local-vision --epochs 3 --threads 2 --device auto
```

The first command measures a fixed color-threshold baseline. The second trains the four randomized data budgets and the full-size clean control; it also evaluates the baseline and model checkpoints. `--only random_100` can restrict a run to one model. On a GPU, pass `--device cuda` and adjust `--batch` if necessary. Run details, metrics, and limitations are in [VISION_EXPERIMENTS.md](VISION_EXPERIMENTS.md). The grouped subsets contain 70/175/350/700 layouts; larger datasets receive more gradient updates under equal epochs, so the pilot is not a compute-matched causal comparison.

**Measured segmentation results** (foreground mean intersection-over-union, single CPU run):

| Model | ID test | OOD |
| --- | ---: | ---: |
| Fixed color baseline | 76.05% | 67.38% |
| Randomized 10% | 66.78% | 58.58% |
| Randomized 25% | 85.24% | 76.83% |
| Randomized 50% | 92.40% | 85.08% |
| Randomized 100% | 92.09% | 85.67% |
| Clean palette 100% | 50.14% | 48.82% |

Q1: results improve markedly from 10% to 50%, then plateau from 50% to 100%. Only one seed and three equal epochs were tested, so the small differences are not statistically established and the larger dataset also received more optimizer updates. The 50% model had the best validation score; the workbench's 100% checkpoint was predetermined for integration, not selected using test performance. Q2: the randomized full-data model substantially outperformed the matched clean palette control on both test distributions; the control also removes visual object details, so it does not isolate any particular photometric transform. See [full vision results](VISION_EXPERIMENTS.md#results-actual-cpu-run-seed-267-three-epochs).

### Learned navigation (Q4)

```sh
python train_navigation.py dataset --out local-navigation --device auto --epochs 36 --threads 2
python evaluate_navigation.py dataset local-navigation/navigation_policy.json --out local-navigation-eval --workers 3 --splits val test ood
```

Use new output directories. The policy predicts one of four expert motion classes and a duration from the current state. Single-step accuracy is secondary: evaluate full episodes and include navigation failures.

An initial CPU run revealed that features constant in training could become active on denser OOD layouts. After correcting training-only preprocessing, a fresh synthetic layout seed provided a separate evaluation. The corrected checkpoint parked on **109/150 ID** and **115/250 OOD** layouts, compared with **144/150 ID** and **192/250 OOD** for A*. This illustrates a generalization gap and shows why even strong action prediction does not ensure reliable sequential control. See [NAVIGATION.md](NAVIGATION.md) for the audit, exact metrics and fresh-data reproduction.

### Integrated camera and learned policy

```sh
python evaluate_integration.py --data dataset --policy navigation-results/navigation_policy.json.gz --vision vision-results/random_100.pt --segmentation unet --device cpu --count 10 --out local-integration-unet.json
python evaluate_integration.py --data dataset --policy navigation-results/navigation_policy.json.gz --segmentation color --count 10 --out local-integration-color.json
```

This compares the privileged-state controller and a camera-driven controller on the same randomly selected ID/OOD layouts. Ten layouts per split constitute a small diagnostic, not a definitive benchmark. Use the same selection seed when comparing modes, and avoid iterative tuning on held-out examples.

| Controller | ID parked | OOD parked | ID collisions | OOD collisions |
| --- | ---: | ---: | ---: | ---: |
| Privileged-state behavior cloning | 7/10 | 6/10 | 0 | 0 |
| Color CV + behavior cloning | 4/10 | 4/10 | 2 | 2 |
| U-Net + behavior cloning | 4/10 | 3/10 | 0 | 1 |

The U-Net had fewer collisions than color thresholds, but did not improve parking success in this tiny paired pilot. Better segmentation IoU does not guarantee better sequential control. Because there were only ten layouts per split and camera modes use estimated termination criteria, these results do not establish safety or a definitive ranking. See the [workbench methods and outcomes](docs/workbench.md#paired-integration-pilot) for details.

## Scope and limitations

The seven-step phase covers EDA, a fixed visual baseline, neural segmentation, ID/OOD evaluation, behavior cloning and end-to-end simulation. Physical-camera tests and real-world transfer remain future work. No hardware has been validated by these experiments. The generator models a rectangular room, simplified objects and ideal differential-drive physics; it does not reproduce real reflectance, calibrated camera noise, actuator errors, or wheel slip.

Potential next experiments: repeat training across seeds and use layout-level uncertainty estimates; compare equal-update-budget data scaling; vary individual OOD factors independently; collect additional on-policy expert labels to reduce imitation error accumulation. Report any unsuccessful result rather than selecting only favorable trials.

## Background reading

- [Ronneberger, Fischer & Brox, U-Net (2015)](https://arxiv.org/abs/1505.04597): encoder-decoder segmentation architecture with fine spatial detail; motivates the compact perception network.
- [Tobin et al., Domain Randomization (2017)](https://arxiv.org/abs/1703.06907): uses variation in synthetic renderings to study transfer; motivates Q2 without implying real-world transfer for ParkPilot.
- [Ross, Gordon & Bagnell, DAgger (2011)](https://proceedings.mlr.press/v15/ross11a.html): training on observations induced by a learned policy; a natural follow-up to behavior cloning when control errors compound.
