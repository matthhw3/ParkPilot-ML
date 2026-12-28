# Interactive parking lab

Run from the repository root with the dependencies in the README installed:

```sh
python interactive.py
```

Open **http://127.0.0.1:8765** in a browser. The server binds only to localhost. Drag to draw rectangular obstacles, use the Car and Parking zone tools to place and rotate them, choose a controller, then press **Go**. The UI replays real differential-drive simulator transitions. Reset car lets you run different controllers on the same geometry; changing the layout clears its run history. It reports actual collision, parking alignment, travel distance, and control steps. A collision or timeout is an experimental outcome, not a hidden fallback to the expert.

Controller modes:

- **A* expert:** exact geometry, conservative grid planner, collision-checked wheel primitives.
- **Behavior cloning:** learned wheel commands using privileged pose and obstacle geometry. No route/planning oracle at inference.
- **Color CV + behavior cloning:** fixed color threshold segmentation baseline (not learned perception), estimated geometry, learned wheel commands.
- **U-Net + behavior cloning:** trained semantic segmentation and estimated geometry, learned wheel commands.

The portable navigation model is `navigation-results/navigation_policy.json.gz`. The U-Net checkpoint is `vision-results/random_100.pt`. Supply alternatives with `--policy PATH --vision PATH`; controllers requiring missing models are disabled. Navigation inference uses NumPy on CPU; U-Net accepts `--device cuda` if PyTorch has CUDA support.

## Camera bridge

There is no hardware camera yet. A simulated overhead camera supplies RGB frames with fixed known calibration per trial. The predicted semantic components are converted to world coordinates using the inverse projection. The largest car component gives position and a principal-axis heading; the bright front marker resolves the 180° ambiguity. Obstacles are estimated as axis-aligned component bounding boxes, and the goal's center and heading are estimated at the start of each trial and held fixed as the scene is static. True obstacle and vehicle geometry are only used by the simulator to generate images, advance physical state, and check collision and success. The controller itself receives estimated geometry and no future expert command.

The privileged rollout terminates on actual parking geometry, whereas the camera rollout terminates on estimated parking geometry or a learned stop command, and is then judged against actual coverage/alignment. This is intentionally more realistic, but it confounds the direct attribution of any success-rate gap solely to perception. Estimates can fail, especially under lighting/texture shift or occlusion. No physical-camera calibration or sim-to-real claim is made.

## Paired integration pilot

Fixed selection seed 8271 samples 10 test layouts and 10 OOD layouts without replacement, including any no-path layouts. Both modes use identical trained navigation weights and the same held-out scenes. Each camera seed is fixed for the episode; OOD also uses the shifted synthetic camera. To reproduce with the generated archives:

```sh
python evaluate_integration.py --data dataset --segmentation color --out integration-results/color_results.json
python evaluate_integration.py --data dataset --segmentation unet --out integration-results/unet_results.json
```

Both integration pilots were run with the corrected navigation checkpoint. U-Net uses the predetermined 100% randomized-data checkpoint, selected by validation epoch (not test/OOD performance).

| Split | Mode | Parked | Collision | Timeout | Premature stop | Perception failure |
|---|---|---:|---:|---:|---:|---:|
| Test | Privileged | 7/10 | 0 | 2 | 1 | 0 |
| Test | Color CV | 4/10 | 2 | 2 | 2 | 0 |
| Test | U-Net | 4/10 | 0 | 4 | 2 | 0 |
| OOD | Privileged | 6/10 | 0 | 4 | 0 | 0 |
| OOD | Color CV | 4/10 | 2 | 2 | 1 | 1 |
| OOD | U-Net | 3/10 | 1 | 4 | 2 | 0 |

The improved pixel segmentation does not automatically improve closed-loop parking: on these small samples the learned visual pipeline had fewer collisions than color thresholds but more timeouts and one fewer OOD success. Error in heading, pose and obstacle estimation may accumulate through control; the privileged and perception modes also differ in whether termination is based on true or estimated parking geometry. The sample is too small to rank the perception methods conclusively.

These are preliminary, small-sample comparisons on the original held-out splits, not the subsequent fresh navigation-only holdout; inspect the JSON's per-layout outcomes and do not treat them as a production safety estimate. The comprehensive navigation evaluation uses the full test and OOD splits and should be cited separately.

## Verified

Six workbench tests cover successful/no-path expert cases, invalid input, known camera calibration and heading on exact masks, and missing segmentation. The local HTTP server served its HTML, configuration, and actual expert and learned rollouts. A real U-Net smoke trial returned its camera and predicted mask with a reported collision. JavaScript passed syntax verification. Browser UI automation could not be completed in the cloud shell because the Chromium executable was missing; direct client-side interaction remains unverified.
