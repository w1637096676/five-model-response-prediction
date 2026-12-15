# Prepared training data

## Source and scope

These are the prepared numerical inputs and measured response targets from
the revised manuscript's 318-photo experiment, exported from the frozen
`第一阶段_五模型响应预测` archive. The arrays are numerically unchanged; the
container is losslessly compressed and only X/y are included. No global
StandardScaler is applied to the delivered arrays.

The original acquisition pipeline read illumination measurements, patch
reflectance measurements, camera sensitivity data, exposure/camera parameters
and measured patch RGB responses from the experiment's Excel files. This
package starts after that preparation step. Original photographs, acquisition
interfaces and raw Excel workbooks are outside its scope. Acquisition equipment
and physical measurement conditions are those described in the accompanying
manuscript; this package does not independently validate acquisition metadata.

## Files

| File | Contents |
|---|---|
| training_data.npz | float64 X: (52152,179); float64 y: (52152,3), RGB order |
| sample_metadata.csv | Row identities, zero-based sample_id, photo_id, scene, card_type and patch_id |
| photo_metadata.csv | 318 photo IDs, scene labels and one-based outer test fold |
| outer_splits.json | Exact ordered train/val/test photo IDs for each outer fold |
| checksums.json | SHA-256 integrity checks for the data files |

Each photo contributes 140 reference-card patches followed by 24 other-card
patches. `card_type` is the string `140` or `24`; `patch_id` restarts at 1 for
each card. `photo_id` ranges from 1 to 318. Array row i corresponds to
sample_id i in the sample metadata. All 164 patches are used in training and
validation; predictions retain both card types for downstream use.

Scene photo counts: A=120, B=30, C=102, D=44, E=22.
Original scene mapping: indoor -> A; out3 -> B; out4--out9 -> C;
out1 and out10--out14 -> D; out2 -> E.

## Feature order (zero-based X column indices)

| Columns | Meaning |
|---|---|
| 0--30 | 31-band illumination values, in original workbook band order and supplied scale |
| 31--61 | 31-band reflectance values for the patch, original band order and supplied scale |
| 62--154 | Camera sensitivity matrix flattened row-major: band1 R/G/B, band2 R/G/B, ... |
| 155 | ISO value |
| 156 | Original exposure duration, seconds |
| 157 | Aperture value as supplied in the experiment |
| 158 | Focal-length value as supplied in the experiment |
| 159 | Card flag: 0 for 140-card, 1 for 24-card |
| 160--178 | The 19 original derived features, below |

Illumination, reflectance and sensitivity scales are retained from the source;
do not substitute newly normalized measurements into these columns and expect
the identical experiment. The supplied y contains the original measured RGB
response values, not JPEG-display RGB and not globally standardized targets.

For derived features let I=ISO, a=the supplied aperture value, f=the supplied
focal length, and t=the exposure duration after the original shutter matching:
snap to the nearest of 1/{320,250,200,160,125,100,80,60,50,40,30,25,20,15,10,8,6,5,4,3}
seconds if the absolute difference is below 0.0002 seconds; otherwise retain
the supplied duration. If t <= 0, the original code substitutes 1/1000 second.
This affects derived features; column 156 retains the original duration.

| Index | Original formula |
|---|---|
| 160 | log2(a^2/t) |
| 161 | I/100 |
| 162 | ln(1/t + 0.001) |
| 163 | I*t/a^2 |
| 164 | I*t |
| 165 | ln(I*t + 1) |
| 166 | I/t |
| 167 | a/t |
| 168 | I*a |
| 169 | t*a |
| 170 | I*t |
| 171 | Raw-scene code: indoor=0, out1=1, ..., out14=14 |
| 172 | Indoor indicator: 1 for indoor, otherwise 0 |
| 173 | I*t/a^2 |
| 174 | I*t |
| 175 | sqrt(I) |
| 176 | sqrt(t) |
| 177 | a^2 |
| 178 | sqrt(f) |

Repeated derived columns are intentionally retained to match the reported
experiment. Raw-scene and indoor indicators were actual model inputs; the
evaluation therefore concerns held-out photos within the represented scenes,
not an unseen-scene evaluation.
