# ParkPilot ML v1

A CPU-only synthetic data lab for autonomous RC parking. The initial learning question is **does training on randomized overhead images improve segmentation and localization on novel layouts and camera conditions?** A second track tests how well a learned policy imitates a classical expert without being handed the route. The physical RC car is a future evaluation platform, not a source of claims in this dataset.

## Setup and entry points

Python 3.12 was used for verification. In this folder create a venv, activate it (`source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` in Windows PowerShell), then install dependencies:

```sh
python -m venv .venv
python -m pip install -r requirements.txt
python -m unittest -v
```

The simulator is headless and uses CPU only. After generating data, inspect an expert plan visually with `python show_route.py dataset/ParkPilot-test.zip --out route.svg`; open the result in a browser. For images and masks, generate a montage with the validator below.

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

For a first model, train a small segmentation network on train RGB/masks, choose checkpoints using validation only, and report per-class IoU on test and OOD. Compare to a simple color threshold baseline, then perform a clean-versus-randomized training ablation using identical base-layout splits. For imitation, use an explicit state representation with relative target/car heading, and test **closed-loop** collision and parking success, not just command prediction error. Keep capture geometry consistent when you collect a small real test set. The data is procedural 2D with simplified rectangular obstacles, ideal wheel dynamics, and no realistic specular reflections or calibrated camera model. Don't infer hardware safety or performance from it.
