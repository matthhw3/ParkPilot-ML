# ParkPilot vision experiment methodology

**Questions.** Does more synthetic training data improve semantic segmentation?
Does photometric domain randomization help transfer to synthetic distribution
shift, compared with a simple clean rendering? Color threshold segmentation
is a non-learned baseline.

## Reproduce

Install the project's existing simulation requirements plus PyTorch, then run:

```sh
python vision_data.py --data dataset --out vision-results/color_metrics.json
python vision_ml.py --data dataset --out vision-results --epochs 3 --threads 2
# On a compatible NVIDIA GPU, add --device cuda and adjust batch size as needed.
```

Replace `dataset` with your archive directory if stored elsewhere. The dataset consists of four disjoint layout-level splits. All 12 images of
any training layout belong together. Using seed 267, the nested training sets
contain 70, 175, 350, and 700 layouts (840, 2100, 4200, 8400 images).
No validation, test, or OOD images enter training. Validation selects the
checkpoint with highest foreground mIoU. The paired clean condition uses
the exact same geometry and masks as the 100% randomized condition but renders
each semantic class in a constant RGB palette, with no shadows, noise, texture
or variable lighting. This isolates photometric complexity, not geometric
camera variation, and intentionally simplifies car markings and object edges.
It is not a method for obtaining real-world labels.

All models resize input to 128 x 88, use a compact two-level U-Net with 8 base
channels, weighted four-class cross entropy, AdamW (LR 0.002), batch size
32, the same initialization seed, and a fixed number of epochs. Larger
datasets therefore receive more optimizer updates: this is a practical
fixed-epochs scaling pilot, not a compute-matched causal data-size study.
A more rigorous follow-up would equalize gradient updates, sweep multiple
seeds, and confidence-interval estimates grouped by scene.

## Metrics and interpretation

Report micro-aggregated pixel IoU for all four classes, foreground mean IoU
(car/obstacle/zone; excludes background), pixel accuracy, and projected car
and target center error in original image pixels. Center estimates are
centroids of each predicted class; occlusion, false components, and missing
predictions affect them. Missing rates are reported separately. Center errors
are conditional on detecting some pixels of the class and do not imply
physical localization accuracy. Latency is batched network inference including
argmax and output transfer, excluding dataset I/O and image preprocessing;
color baseline is single-image thresholding. This is not a matched real
deployment latency benchmark. The OOD split changes geometry, obstacle
density, camera transform and photometric range jointly, so results cannot
attribute degradation to any single shift. No real-world generalization
claim is warranted.

The NumPy baseline uses fixed color-difference thresholds for car/target and
relative luminance to median image brightness for obstacles. It is not tuned
using test annotations. Training masks are never used as randomized RGB
inputs. Metrics use resized semantic masks (nearest-neighbor) and therefore
do not directly measure native-resolution boundary accuracy.

A model checkpoint can be loaded with
`from vision_ml import load_vision, predict_mask`; use
`model=load_vision('vision-results/random_100.pt')`; then
`mask=predict_mask(model, rgb)`. The returned mask uses the original image
dimensions and semantic class IDs 0-3.

## Results: actual CPU run, seed 267, three epochs

| Model | Train layouts / images | Val foreground mIoU | IID test | OOD |
|---|---:|---:|---:|---:|
| color | none | 74.01% | 76.05% | 67.38% |
| random_10 | 70 / 840 | 66.95% | 66.78% | 58.58% |
| random_25 | 175 / 2100 | 85.35% | 85.24% | 76.83% |
| random_50 | 350 / 4200 | 92.53% | 92.40% | 85.08% |
| random_100 | 700 / 8400 | 92.20% | 92.09% | 85.67% |
| clean_100 | 700 / 8400 | 50.16% | 50.14% | 48.82% |

### Per-class IoU (IID and OOD)

| Model | IID bg/car/obstacle/zone | OOD bg/car/obstacle/zone |
|---|---|---|
| color | 98.2% / 72.8% / 72.1% / 83.3% | 95.3% / 70.6% / 53.5% / 78.0% |
| random_10 | 96.6% / 60.3% / 70.2% / 69.8% | 91.5% / 56.5% / 52.6% / 66.6% |
| random_25 | 99.1% / 75.3% / 91.5% / 89.0% | 96.4% / 70.8% / 72.0% / 87.7% |
| random_50 | 99.5% / 88.9% / 94.9% / 93.4% | 97.3% / 85.1% / 78.1% / 92.0% |
| random_100 | 99.6% / 86.3% / 95.3% / 94.7% | 97.9% / 81.7% / 81.9% / 93.5% |
| clean_100 | 76.1% / 51.1% / 18.6% / 80.7% | 74.7% / 46.6% / 21.8% / 78.1% |

### Localization and latency

Mean projected center error in native camera pixels, conditional on class pixels present.

| Model | Test car/zone px | OOD car/zone px | Test car/zone missing | OOD car/zone missing | Test ms/image |
|---|---|---|---|---|---:|
| color | 1.31 / 4.84 | 1.41 / 7.25 | 2.3% / 0.0% | 2.8% / 0.0% | 0.39 |
| random_10 | 1.58 / 2.70 | 2.16 / 3.75 | 0.0% / 0.0% | 0.0% / 0.0% | 4.35 |
| random_25 | 1.19 / 1.21 | 1.33 / 1.23 | 0.0% / 0.0% | 0.0% / 0.0% | 6.70 |
| random_50 | 0.68 / 1.24 | 0.66 / 1.27 | 0.0% / 0.0% | 0.0% / 0.0% | 4.72 |
| random_100 | 0.93 / 1.01 | 0.99 / 1.01 | 0.0% / 0.0% | 0.0% / 0.0% | 4.24 |
| clean_100 | 3.87 / 3.09 | 6.42 / 4.55 | 8.7% / 1.2% | 11.9% / 1.2% | 4.05 |

### Findings

- Increasing randomized training data from 10% to 50% substantially improved IID and OOD segmentation. At 100% the gains plateaued: 50% had the best validation score, while 100% had slightly better OOD mIoU. These smaller differences are not statistically established.
- The randomized 100% model beat the paired clean palette model by 41.95 percentage points on IID and 36.85 points on OOD. This supports using photometric variability for synthetic shift, not a claim of real-world sim-to-real transfer. Since the clean treatment also removes object detail, a finer-grained ablation is a worthwhile follow-up.
- Color thresholds remain very fast and surprisingly strong because the rendering uses semantically distinct colors. Learning is valuable chiefly for obstacle boundaries and lighting/texture robustness. Even the randomized model still loses OOD obstacle accuracy.
- The unbalanced foreground means overall pixel accuracy is misleading. The OOD split has more obstacle pixels, while the car is only ~0.47% of its pixels.
- Full per-class counts, conditional center-error p90, missing rates, selected checkpoint validation curves and exact training layout IDs are saved in `vision-results/vision_metrics.json`. Each .pt is a real trained checkpoint.

No result establishes physical parking safety or sim-to-real accuracy. The
validation-best model is random_50; random_100 is a useful separately reported
model for the intended larger-data experiment. A final production model
should be selected before looking at new external evaluation data.
