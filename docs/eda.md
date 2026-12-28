# Dataset audit and experiment design

This is the first experiment phase for ParkPilot ML: visual perception and learned navigation are separate learning tasks, evaluated separately before integration. The car is the testbed, not the scientific contribution. All data and outcomes here come from a simulator, not physical vehicle trials.

## 1. Dataset exploration (completed)

Reproduce from the repository root with the four original ZIPs plus their manifest together in a directory:

```sh
python eda.py dataset --out docs/eda_results.json
python validate.py dataset
```

The EDA script independently verifies archive/RGB SHA-256 hashes, recomputes geometry fingerprints, checks IDs and joins, validates that mask values and dimensions are valid, and counts transitions and class pixels. It does not replace the full annotation and motion audit in `validate.py`. The committed numerical report is [eda_results.json](eda_results.json), produced on the original seed-78103 dataset.

### Data and expert demonstration counts

| Split | Layouts | Labeled images | Expert transitions | Expert parked | No route found |
|---|---:|---:|---:|---:|---:|
| Train | 700 | 8,400 | 25,634 | 683/700 (97.57%) | 17 |
| Validation | 150 | 1,800 | 5,699 | 149/150 (99.33%) | 1 |
| Test (ID) | 150 | 1,800 | 5,393 | 145/150 (96.67%) | 5 |
| OOD | 250 | 3,000 | 7,845 | 202/250 (80.80%) | 48 |
| **Total** | **1,250** | **15,000** | **44,571** | **1,179/1,250 (94.32%)** | **71** |

All archive checksums matched. Exactly 1,250 distinct layout IDs and scene geometry fingerprints (target and obstacles), 15,000 sample IDs and image SHA-256 hashes were found. Every image belongs to an episode of its own split, and each layout contributes 12 camera images. Thus no exact scene or image duplicates cross the splits. Exact equality checks cannot rule out near-duplicate scenes or a general synthetic-renderer shortcut.

Images from an individual scene are correlated, and 12 camera views are not 12 independent environments. Sampling or cross-validation at the **layout** level prevents same-scene leakage. Some frames are alternate safe poses rather than expert trajectory states; only `episodes.jsonl` contains the imitation labels. No-route layouts still contribute valid perception images, but have no imitation actions.

### Semantic segmentation class imbalance

These are pixel frequencies after decoding all original semantic masks (not resized training tensors):

| Split | Background | Car | Obstacles | Parking zone |
|---|---:|---:|---:|---:|
| Train | 92.620% | 0.555% | 5.311% | 1.514% |
| Validation | 92.445% | 0.556% | 5.487% | 1.513% |
| Test | 92.551% | 0.556% | 5.379% | 1.514% |
| OOD | 89.419% | 0.472% | 8.812% | 1.297% |

The all-background predictor would obtain 92.62% pixel accuracy on train and 92.55% on ID test despite never finding a car, obstacle or goal. Report per-class intersection-over-union (IoU) and foreground mean IoU, not accuracy alone. Class-weighted cross entropy or a Dice-style overlap loss may help balance the rare classes; excessively aggressive weighting could raise false positives. Resize masks with nearest-neighbor interpolation so label IDs remain discrete; small car pixels may be lost by excessive downsampling.

### How the OOD split differs

| Split | Mean obstacles per layout | Mean occupied world area | Mean abs. camera yaw | Mean abs. camera tilt |
|---|---:|---:|---:|---:|
| Train | 4.46 | 6.23% | 1.50° | 0.0226 |
| Validation | 4.49 | 6.45% | 1.50° | 0.0222 |
| Test | 4.56 | 6.30% | 1.47° | 0.0225 |
| OOD | 9.12 | 12.24% | 3.50° | 0.0646 |

OOD means out of the training distribution: obstacle counts are 7–11 instead of 3–6, the camera is more perturbed, and color, blur, and exposure variation are stronger. The goal heading also varies over integer angles rather than six fixed orientations. Because several factors change together, a performance drop cannot be attributed to any one factor without additional factor-isolated test sets.

### Imitation labels

Of the 25,634 training transitions, 16,521 are forward (64.45%), 4,191 pivot left (16.35%), 4,239 pivot right (16.54%), and 683 stop (2.66%). The stop action appears once per successful expert trajectory. No reverse or curved-wheel commands appear in these labels. Median successful training episode has 35 transitions, a 122.59 cm route, and 5.30 simulated seconds including the final stop. Expert command duration varies up to 0.16 s because the last step of a motion primitive may be shorter.

This is **behavior cloning**: learn to predict demonstrations, not optimize a reward as in reinforcement learning. A model that always predicts forward can classify many individual actions correctly while failing at cornering, obstacle avoidance and parking. When learning wheel commands, either learn duration as well or construct well-defined fixed-step supervision; silently forcing 0.16 s on all original labels introduces a dynamics mismatch. Terminal behavior is important: parking requires the body fully inside the zone, heading within 8° of either zone axis, and a stopped vehicle.

The expert is conservative grid A* with geometric clearance followed by pivot-and-drive motion primitives. Its failures are "route not found" under these constraints, not a theorem that parking is impossible. The OOD expert's 80.8% success is a critical reference: learned policies must not be assessed only on easy successful examples, nor should inability to train on no-route episodes be misrepresented as inability to evaluate them.

## 2–4. Visual perception and generalization experiments

**Goal:** use an overhead camera to predict semantic labels for the vehicle, obstacles and parking zone.

- Step 2: establish a non-learning color-threshold baseline using only train/validation choices. It may exploit distinctive procedural colors; use the same held-out images as the U-Net.
- Step 3: train a small PyTorch U-Net on RGB and semantic masks. Its encoder learns multiscale features; decoder skip connections retain spatial detail while reconstructing the pixel labels. No RGB metadata, mask or ground-truth pose should become model input.
- Step 4: evaluate on ID and synthetic OOD, after choosing hyperparameters/checkpoints on validation only. IoU = true positives / (true positives + false positives + false negatives). Report class IoUs, foreground mean IoU, localization error (pixels, including missed-detection count), and inference latency with device and batch size documented. A segmentation mask is not yet a metric pose estimate; the center of visible goal pixels can shift if the car covers part of the zone.

### Q1 — How much training data is necessary?

Compare models trained on nested, deterministic subsets of complete training layouts:

| Budget | Layouts | Images |
|---|---:|---:|
| 10% | 70 | 840 |
| 25% | 175 | 2,100 |
| 50% | 350 | 4,200 |
| 100% | 700 | 8,400 |

Use a fixed architecture, optimization protocol, preprocessing, validation set, and identical test/OOD evaluations. Keep the stopping rule explicit. Equal epochs give the larger dataset more gradient updates; therefore this comparison measures a practical data-plus-compute budget, not a pure causal data-size effect. A follow-up equal-update-budget comparison would separate these effects. For stronger evidence repeat with multiple independent seeds, report variability, and form uncertainty intervals using layouts instead of individual frames.

**Interpretation:** inspect both ID and OOD learning curves. A plateau suggests additional similar data may yield diminishing returns under the chosen model/training budget, not that more data never helps. A persistent OOD gap suggests more diverse training data or a better model may matter.

### Q2 — Does synthetic variation improve generalization?

Train comparable models on the same base layout and pose examples, one with reduced appearance variation and one with randomized appearance. Keep label geometry, image count, split, architecture, training protocol and model-selection rule as close as possible. Use an explicitly described clean renderer/control; don't claim to isolate a particular camera transformation unless only that transformation is varied.

Measure ID and OOD IoUs and localization failures separately. A possible trade-off is slightly lower ID performance yet stronger OOD robustness under randomization. OOD can still share shortcuts with the renderer, such as distinctive colors or shapes; successful synthetic generalization is not evidence of physical transfer.

## 5. Q4 — Can a neural policy imitate a classical expert?

Train behavior cloning using current observations and expert action targets. A privileged-state input containing pose, goal and obstacle positions is a fair first control experiment: it removes perception error. Do not include expert route, future commands, next state or the expert's planner status in the model input at inference. Log validation choices and test the same navigation constraints, start/goal layouts, dynamics and parking criterion as the expert.

Report both supervised prediction error and **closed-loop** episode metrics. In closed loop the model's own commands alter the next input, so small errors can accumulate into unfamiliar states. Count the mutually exclusive termination categories on all ID and OOD layouts:

- successful parking, collision, timeout/stop outside goal, and expert no-route;
- path length and simulated duration, especially on layouts where both park successfully;
- success conditioned on the expert having found a route, alongside the all-layout denominator.

Do not count an expert no-route as an expert collision. Do not silently provide the learned policy an expert route or an A* fallback and call the result neural navigation; if hybrid planning is evaluated, name it separately. Compare exact results across shared layouts. The single-seed CPU pilot can establish feasibility and identify failure modes, but cannot claim population-level superiority.

## 6. Interactive system and integrated evaluation

The end-to-end demonstration is a user-configured simulated map: place the car, goal zone and obstacles, press Go, and let a selected autonomy mode control the vehicle while reporting what happened. Keep perception and control separate so three useful evaluations are possible: expert (geometry known), learned policy (geometry known), and learned policy with geometry estimated from the camera. When the latter requires calibration or an approximate transform, document it.

A successful interactive example is useful for understanding the system but is not a representative quantitative result. For benchmarks, use frozen held-out layouts, store per-trial results, and report collision/timeout/parking failures rather than hand-pick successful examples. A learned system may perform worse than the A* expert; the difference is a research finding, not something to hide.

## 7. Sim-to-real (deferred)

No physical robot or real camera data was used in this phase. Real evaluation will require calibrating the camera (pixel-to-world coordinates), labeled real images, accounting for tracking and motion noise, and repeatable test conditions. Compare real-data scores before and after fine-tuning with a held-out real test split. A simulated car is not evidence of real-world vehicle safety or real parking performance.
