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
