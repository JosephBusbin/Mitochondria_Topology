# Reproducible Protocol: Training the ilastik Pixel Classifier (current target: `bestman_mito_2d_v4.ilp`)

> **Status:** this is how v4 was trained (December 2026), so the numbers and the sample are those of v4. The recordings are described and not named, because they are unpublished. For a next classifier, use new names, and compare with your latest run where Step 9 says `$RUN1`.

| | |
|---|---|
| **In production now** | `bestman_mito_2d_v4.ilp` (since 2026-12-07). The first full run used v3. |
| **Trained with this protocol** | `bestman_mito_2d_v4.ilp` (done). For a v5, use a new file name. **Never overwrite or "Save As" over v3 or v4.** |
| **ilastik version** | **1.4.2**, Pixel Classification workflow (the same version SciClone runs headless) |
| **Training data** | 11 stacks in `/sciclone/data10/<user>/mito_pipeline/ilastik_training/v4_sample_2026-12-03/` (1.2 GB) |
| **Updated** | 2026-12-04 |

**The whole path at a glance** (each step is explained below):

| Step | Where | What |
|---|---|---|
| 1 | Windows | Download the 11 stacks and check they arrived intact |
| 2 | ilastik | New Pixel Classification project `bestman_mito_2d_v4.ilp`; add all 11 stacks; check the axes; copy the data into the project |
| 3 | ilastik | Features: the v3 set, computed in 2D |
| 4 | ilastik | Labels: `Mitochondria` first, `Background` second; label every stack, at several time points |
| 5 | ilastik | Live-prediction checks on every stack |
| 6 | ilastik | Save, close |
| 7 | Windows → SciClone | Upload into the models folder; compare size and SHA-256 |
| 8 | SciClone | Pre-flight check (`check_ilastik_project.py`): must say **READY** |
| 9 | SciClone | Validate v4 against v3 on 20 movies in an isolated test run (does NOT touch production results) |
| 10 | SciClone | Only if Step 9 passes: switch `CLASSIFIER` to v4 |
| 11 | Notebook | Fill in the reproducibility record |

Conventions: blocks marked **PowerShell (Windows)** run on your lab PC. Blocks marked **bash (SciClone)** run in a terminal on `dev.sciclone.wm.edu` (never on a login node such as `bora`), from the repository folder.

---

## Before you start: what the classifier must learn, and how the stacks were chosen

### Crucial rule: train on Stage 3 normalized stacks, not raw `.sld` exports
`stage3_preprocess.py` (Stage 3) strips out extracellular autofluorescence, removes rolling-ball haze, corrects photobleaching, and standardizes every movie's non-zero intensity range to `[0, 50000]` (`uint16`). Everything outside the (dilated) cell mask is set to exactly 0. Stage 4 runs ilastik on these `<movie_id>_mito_norm.tif` files, so the classifier must be trained on the same kind of image. The v4 stacks below are exactly that: first / middle / last frame of each movie's `mito_norm`.

Only movies whose Stage 3 raw-signal QC did **not** fail are used. A movie whose mito channel is indistinguishable from camera noise (`qc_status` = `FAIL_NO_SIGNAL`, contrast < 3 σ) still produces a `mito_norm.tif`, because normalization stretches noise into apparent texture; a classifier trained on it learns nothing useful (this happened with v1, see History). `QC_WARNING` (low SNR or drift > 15 µm) is acceptable when the movie was chosen on purpose: one v4 stack is `QC_WARNING` because of drift, at very high contrast.

### Training-sample design: stratified, not random (method used for this pipeline)

**General recommendation:** train on the widest variation of images the classifier will meet. A pixel classifier only generalizes inside the range of appearance it was shown. Variation it never saw (a different objective, construct, expression level, depth, frame interval or acquisition year) is where it silently over- or under-calls.

**What this pipeline did (v4 sample):** a **stratified** sample, not a random one.
- **Why stratify:** the archive spans several years. Imaging settings, constructs, objectives and operators changed over that span. Pooling across years is only valid if the classifier performs comparably in every year.
- **Why random sampling fails here:** it would over-draw the biggest group of recordings and could miss whole years.
- **Strata:**
  - **Acquisition year:** every year with qualifying 4D movies is represented.
  - **The previous classifier's failure modes**, taken from the first full run (v3):
    - noise over-call: low contrast (5–8 σ) with more than 1,000 objects/frame;
    - dense/crowded shafts;
    - under-call: high contrast but very few objects / foreground < 0.6 % of the cell.
  - **Well-behaved references** from each major group.
  - **Acquisition-variable coverage:**
    - mito in channel 2 with a cytosolic RFP cell channel;
    - a different mito marker (TOMM20);
    - a different objective (0.289 µm/px);
    - long frame intervals (60–300 s) next to fast ones (≈ 10 s);
    - z-steps of 0.5–2 µm.
- **Frames:** first / middle / last frame of each movie, so late-frame degradation (bleaching, drift) is in the training set.
- **Exclusions:**
  - movies that failed raw-signal QC (see "Crucial rule" above);
  - known duplicates;
  - QC-suspect movies.
- **Record:**
  - `$MITO_DATA_ROOT/ilastik_training/v4_sample_2026-12-03/selection.csv` gives the reason and stratum per movie.
  - `training_manifest.csv` holds the run metrics, the v3 foreground fraction and the sha256 of each stack.
  - Built with an earlier version of `scripts/make_training_sample.py`.
- **Validation of the next classifier:** compare against v3 on the same strata (objects/frame and foreground per movie in `training_manifest.csv`). Do not compare on a single pooled number.

You do not need to label every stack exhaustively. Label a few regions in every stack rather than many regions in one: breadth across strata matters more than depth.

### The 11 v4 stacks

In ilastik each stack has **3 time points** (t = 0, 1, 2): the first, middle and last frame of the movie. Every file name is `<movie_id>_mito_norm_t<frames>.tif`.

| # | Stratum | What is special | What v3 did with it |
|---|---|---|---|
| 1 | noise over-call | very low contrast | more than 1,000 objects/frame |
| 2 | noise over-call | low contrast, dz 0.5 µm, 300 s between frames | more than 1,000 objects/frame |
| 3 | dense / crowded | crowded shaft | more than 1,000 objects/frame |
| 4 | under-call | high contrast, dz 2 µm | fewer than 25 objects/frame |
| 5 | under-call | high contrast, dz 2 µm, 60 s between frames | fewer than 25 objects/frame |
| 6 | reference, long movie | 200 frames, one about every 10 s | plausible |
| 7 | reference | 60 s between frames | plausible |
| 8 | reference | moderate contrast, dz 0.5 µm | plausible |
| 9 | mito in channel 2 + cytosolic RFP | 120 s between frames, QC_WARNING for drift | plausible |
| 10 | TOMM20 marker | 0.188 µm/px, about 2 min between frames | plausible |
| 11 | other objective, 0.289 µm/px | only 4 frames | plausible |

All other stacks are 0.184 µm/px in XY. Note the over-call: movies 1–3 have only a few percent of the cell as foreground, yet more than 1,000 objects per frame. v3 breaks texture and crowded regions into many tiny fragments; it does not flood the cell.

---

## Step 1: Download the training stacks (Windows)

**Prerequisites on the lab PC:**
- **ilastik 1.4.2** (check *Help → About*). Do not train in a newer version: SciClone runs 1.4.2 headless (installed by `scripts/setup_hpc_env.bash`), and the pre-flight check fails any other version.
- **About 5 GB free disk**: 1.2 GB of stacks, plus the project. "Copy into project file" (Step 2) puts the stacks inside the `.ilp`, so expect it to be roughly 1.3–2 GB (v3 was 128 MB for one 86 MB stack).
- **16 GB RAM or more** is comfortable. ilastik computes features only for what is on screen and for labelled pixels.
- `scp` in PowerShell (built into Windows 10/11), and the same network access you used for earlier uploads to SciClone.

**PowerShell (Windows)**: download and verify.
```powershell
$WM   = "<your_username>"                                  # your W&M username
$Work = "$env:USERPROFILE\ilastik_v4"             # working folder for this training session
New-Item -ItemType Directory -Force $Work | Out-Null
Set-Location $Work
scp -r "${WM}@dev.sciclone.wm.edu:/sciclone/data10/${WM}/mito_pipeline/ilastik_training/v4_sample_2026-12-03" .

# Every stack must print OK (compares the SHA-256 with training_manifest.csv)
$S = "$Work\v4_sample_2026-12-03"
Import-Csv "$S\training_manifest.csv" | ForEach-Object {
    $h = (Get-FileHash "$S\$($_.training_stack)" -Algorithm SHA256).Hash.ToLower()
    if ($h -eq $_.sha256) { "OK   $($_.training_stack)" } else { "BAD  $($_.training_stack)" }
}
```
If any line says `BAD`, delete that file and run the `scp` line again. You should have 11 `.tif` files plus `selection.csv` and `training_manifest.csv`.

---

## Step 2: Create the project and check the axes (`Input Data` applet)

1. Start ilastik 1.4.2 → *Create New Project* → **Pixel Classification**. When asked for a file name, save it in your working folder as **`bestman_mito_2d_v4.ilp`**.
   - Start a **new** project. Do not open v3 and "Save As": that would carry v3's practice-movie lane and labels into v4.
2. In **1. Input Data**, click **Add New... → Add separate Image(s)...**, and select **all 11** `.tif` files in `v4_sample_2026-12-03` at once. You get 11 rows (one "lane" per stack). The order does not matter.
3. **Check the axes of every row.** This is a reproducibility check.
   - The **Axes** column must read **`tzyx`**, and the **Shape** column must be **`(3, Z, Y, X)`**, for example `(3, 85, 575, 644)`. v3's stored lane had exactly these axes (`t, z, y, x`).
   - If a row shows anything else (for example `zyx` with 3×Z slices, `ztyx`, or a `c` axis of size 3), right-click the row → **Edit properties...** → set **Axes** to **`tzyx`**, and check that the shape now starts with 3. Set **Display Mode** to **Grayscale**.
   - Why it matters: the pipeline gives ilastik the whole movie (all frames) as T, Z, Y, X and requires the probability map to have exactly that shape. Mixing up T and Z during training teaches the classifier on the wrong planes.
4. **Make the project self-contained**: select every row, right-click → **Edit properties...** → **Storage** → **Copy into project file**. By default the `.ilp` only stores a *link* to `C:\Users\<you>\...\*.tif`, a path SciClone cannot see. If the saved classifier is ever invalidated, headless ilastik has to retrain from your labels and needs the images. The pre-flight check warns about any lane that is not stored inside.

---

## Step 3: Features (`Feature Selection` applet)

The pipeline does not choose features on SciClone: headless ilastik uses whatever is saved in the `.ilp`. So the selection made here is the one that runs in production. Use the **same set as v3**, so that the v3 → v4 comparison measures your labels and not a feature change.

1. Click **2. Feature Selection → Select Features...**.
2. **Compute every scale in 2D**: set each σ column to **2D** (the 2D/3D toggle at the bottom of the column).
   - Why: Z-steps are 0.5–2 µm against ≈ 0.18 µm pixels in XY (3–11× anisotropy). 3D filters blur across planes where a mitochondrion does not exist. Computing per slice keeps tubule edges sharp.
   - The pre-flight check (Step 8) reads this back from the project (`ComputeIn2d`) and warns if any scale is 3D.
3. **Tick exactly this matrix.** Rule: every feature at σ = 0.7, 1.0, 1.6, 3.5 and 5.0; plus Gaussian Smoothing at σ = 0.3 (ilastik only offers that one at 0.3); nothing at σ = 10.0.

| Feature Category | Specific Filter | $\sigma = 0.3$ | $\sigma = 0.7$ | $\sigma = 1.0$ | $\sigma = 1.6$ | $\sigma = 3.5$ | $\sigma = 5.0$ | $\sigma = 10.0$ | Why it helps for radial-glia mitochondria |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Color / Intensity** | **Gaussian Smoothing** | `[x]` | `[x]` | `[x]` | `[x]` | `[x]` | `[x]` | `[ ]` | Local normalized brightness of puncta ($\sigma \le 1.0$) and tubules ($\sigma \le 3.5$); $\sigma = 5.0$ gives the local background level. |
| **Edge** | **Laplacian of Gaussian (LoG)** | `[ ]` | `[x]` | `[x]` | `[x]` | `[x]` | `[x]` | `[ ]` | **Blob detector**: peaks at the center of punctate mitochondria and cross-sections of rods. |
| **Edge** | **Gaussian Gradient Magnitude** | `[ ]` | `[x]` | `[x]` | `[x]` | `[x]` | `[x]` | `[ ]` | **Boundary detector**: steep intensity drop-offs at the organelle edge. |
| **Edge** | **Difference of Gaussians (DoG)** | `[ ]` | `[x]` | `[x]` | `[x]` | `[x]` | `[x]` | `[ ]` | Band-pass filter that isolates organelle-sized structures from residual background fluctuations. |
| **Texture** | **Structure Tensor Eigenvalues** | `[ ]` | `[x]` | `[x]` | `[x]` | `[x]` | `[x]` | `[ ]` | Local directional coherence along elongated rods. |
| **Texture** | **Hessian of Gaussian Eigenvalues** | `[ ]` | `[x]` | `[x]` | `[x]` | `[x]` | `[x]` | `[ ]` | **Tubular ridge detector**: recognizes thin tubules and keeps narrow gaps between passing mitochondria open. |

*Leave $\sigma = 10.0$ unchecked: at ≈ 0.18 µm/px it is ≈ 1.8 µm, wider than the whole radial glial shaft. It slows computation and blurs neighbouring mitochondria together.*

> This matrix was read from the saved `bestman_mito_2d_v3.ilp` (2026-12-04).

---

## Step 4: Labels (`Training` applet)

### 4a. Label names and ORDER (critical)
Switch to **3. Training**. There are two default labels. Rename them by double-clicking the names:

| Position | Rename to | Default colour |
|---|---|---|
| **Label 1 (first)** | **`Mitochondria`** | yellow |
| **Label 2 (second)** | **`Background`** | blue |

- **Use exactly these two labels, in this order. Do not add a third label.**
- Why: on SciClone, ilastik exports one probability channel per label, in label order. The pipeline takes **channel 0** as "mitochondria" (`MITO_CLASS` at the top of `scripts/stage4_segment.py`). If `Background` were first, the pipeline would segment the background as mitochondria. Renaming does not change the order; only the position in the list does.
- The pre-flight check fails the project if the first label's name does not start with "Mito" or the second's does not start with "Back".

### 4b. Navigating 11 stacks
- **Current View** (drop-down at the top of the left panel) selects which stack you see and label.
- Move through Z with the mouse wheel or the z box, and through **time** with the **t** box in the viewer's position controls (next to x/y/z). Every stack has t = 0, 1, 2.
- Press **`t`** (or click the Window Leveling icon) and drag to adjust display contrast, so dim tubules are easy to see. This only changes the display, never the pixel values.
- Label in the **xy** view.

### 4c. Labelling rules (all stacks)

**What you will see when scrolling through Z**:
- Small bright objects appear, move across a few slices and disappear. These are mitochondria passing through the focal planes, because they're 3D objects. Label their **brightest core**.
- Near the endfoot they join a large, bright, unmoving patch. Only its **brightest parts** are mitochondria (a dense cluster).
- A few slices further, a dim grainy texture fills the **whole cell outline** (soma, process, endfoot) and then fades. That texture is *not* mitochondria. It is leftover cytoplasmic signal and noise that Stage 3 normalisation makes visible, and it is exactly what must be painted as **`Background`**.
- Rule of thumb: **Mitochondria = distinct spots and rods clearly brighter than the texture around them** (including dim ones along the process). **Background = the even texture that traces the cell's shape.** If a label would also fit the cell outline, it's Background.

**Rules:**
- **Rule A: never paint across an entire mitochondrion.** Use **`Brush Size = 1`** and draw a thin 1-pixel line down the **bright core/spine** of the mitochondrion. If you paint fuzzy outer halos as `Mitochondria`, the classifier bloats organelle volumes and merges neighbours.
- **Rule A1 (new for v4): label inside saturated clusters too.** In a large, saturated cluster (for example at the endfoot), put `Mitochondria` strokes *inside* the bright core, not only around its rim. v3 left the core unlabelled and predicts a ring around it.
- **Rule A2: cover the full brightness range, not just the brightest cores.** At least half of your `Mitochondria` strokes should be on **dim** mitochondria (in the shaft, deep Z-slices, later time points). Otherwise the Random Forest learns "brighter than X" rather than "shaped like a mitochondrion" (that is what v1 did; see History).
- **Rule A3: the in-cell Background rule.** Most `Background` strokes go **inside the cell**: on the grainy cytoplasm of soma, process and endfoot, and on noise speckles inside the cell. That is what teaches the classifier that noise and cytoplasm are not mitochondria. Outside the cell (beyond a slightly enlarged cell mask), Stage 3 has set every pixel to exactly 0, so **one** broad stroke (`Brush Size = 3`) per stack in the black area is enough. (v2 had 0 % of its Background inside the cell and called 99.4 % of the cell "mitochondria".)
- **Rule B: paint the clefts between closely spaced mitochondria.** Zoom in (400 %) where two mitochondria sit end-to-end or side-by-side. With `Background` and `Brush Size = 1`, put a 1–2 pixel dot or stroke in the **dim gap between them**, and a stroke along the immediate outer edge of the tubule. The seeded watershed (Stage 4B) draws the boundary between organelles where the probability dips, so a clean dip matters.
- **Rule C: leave ambiguous regions unlabelled.** If you can't tell what a structure is (for example, a mitochondrion that runs into an amorphous bright mass), don't paint it as either class. Some uncertainty there is better than training on guesses. Stage 4B and the volume filter handle what remains.

### 4d. What to teach on each kind of stack

| Stack(s) | Stratum | What v3 got wrong / what is special | What to label |
|---|---|---|---|
| 1, 2 | noise over-call | Low contrast (5–8 σ). Stage 3 stretched the noise into a grainy texture, and v3 split it into > 1,000 objects/frame. | **Mostly `Background`**: many short strokes on the grainy in-cell texture and on isolated speckles, at all 3 time points. `Mitochondria` only on unmistakable objects: a spot or rod that is clearly brighter than its surroundings **and** is still there in the next Z-slice. If a region has no unmistakable mitochondrion, paint only Background there. |
| 3 | dense / crowded | High contrast but a crowded shaft; v3 gave > 1,000 fragments/frame. | Rule B on many clefts (Background dots in the gaps between neighbours), `Mitochondria` along the spines of individual organelles, and Rule A1 inside any saturated cluster. |
| 4, 5 | under-call | Very high contrast, but v3 found fewer than 25 objects/frame (< 0.6 % of the cell). v3 learned "very bright = mitochondrion". | **Mostly `Mitochondria` on dim objects** (Rule A2) next to the bright ones, in deep Z-slices and at later time points. Both have 2 µm Z-steps, so an organelle spans only 1–2 slices: label it where it is sharpest. A few Background strokes on in-cell texture. |
| 6, 7, 8 | references | v3 behaved plausibly. They anchor what "normal" looks like. | A few strokes of each class per stack. On stack 6, label **t = 2** (movie frame 199, after 200 frames of bleaching) as well as t = 0. Stack 8 has 0.5 µm Z-steps, so an organelle spans more slices. |
| 9 | mito in channel 2 + cytosolic RFP | Different fluorophore; flagged QC_WARNING for drift only. Stage 3 already took the correct (mito) channel. | Label as usual. Watch for a diffuse cytosolic haze: it is Background. |
| 10 | TOMM20 (outer-membrane marker), 2025 | Different construct: an organelle can look like a small ring or a fuzzier blob instead of a filled rod. | Treat the whole ring or blob as one mitochondrion: a stroke through it is `Mitochondria`. Never paint the dim centre of a ring as Background. |
| 11 | other objective, 0.289 µm/px | Pixels are about 1.6× larger, so mitochondria are only 1–2 px wide and look smaller. | `Mitochondria` on small 1–2 px puncta with Brush 1; Background on the texture as usual. Only 4 frames in the movie. |

### 4e. How much to label
- **Every stack gets both classes**, at **at least 2 of its 3 time points** (all 3 is better), spread over several Z-slices and regions. v3's labels were all at a single time point (t = 0), on one movie.
- A reasonable budget is **3–6 short `Mitochondria` strokes and 6–10 `Background` strokes per stack**. In total that is well above the pre-flight minimum of **150 `Mitochondria` and 300 `Background` voxels** (v3 had only 58 and 262).
- Breadth across stacks matters more than depth in one stack. Over-labelling hundreds of pixels in one place slows training without improving accuracy.

### 4f. Live Update and the Uncertainty layer
- Click **Live Update**. In the layer list (bottom left), switch on **Uncertainty** and the **Prediction**/**Segmentation** layers (`I` toggles the overlays).
- **Active-learning loop**: go through each stack and time point. Wherever **Uncertainty** glows brightly (the trees are split about 50/50), turn **Live Update OFF**, add a 1-pixel corrective stroke following the rules above, and turn it **ON** again.
- Stop when Step 5 passes on every stack.

---

## Step 5: Live-prediction checks before saving

With Live Update ON, go through **every stack at t = 0 and t = 2** and look at the `Mitochondria` prediction. A good classifier shows **sparse puncta and short rods, never a filled cell outline**.

| Stack(s) | Pass when |
|---|---|
| All | The prediction is sparse puncta and rods. The grainy texture that traces the cell outline is **not** predicted as mitochondria. The black area outside the cell is Background. |
| 1, 2 (noise) | Most of the grainy in-cell texture is Background. Only a modest number of distinct objects remain, not a dense speckle field. |
| 3 (crowded) | Neighbouring mitochondria are separated by a visible Background gap wherever you can see one by eye. |
| 4, 5 (under-call) | Dim mitochondria next to the bright ones are now predicted, not just the brightest few. |
| 6–11 | Looks like the references: plausible puncta/rods. On stack 6, t = 2 (late, bleached) still shows the dim mitochondria. On stack 10 (TOMM20), rings are predicted as whole objects. Any saturated cluster is filled, not a ring (Rule A1). |

If a stack fails, add a few corrective strokes there (Step 4f) and check the others again, because every stroke changes the whole classifier.

---

## Step 6: Save and close (no GUI export needed)

**You do NOT need the `Prediction Export` applet.** On SciClone, Stage 4A runs ilastik headless and chooses the export format itself (see the note below). The `.ilp` only has to carry the trained classifier.

1. With **Live Update ON**, wait until the prediction has finished drawing for the current view. The Random Forest is then trained, and saving stores it in the project.
   - **If you removed a stack (lane) or changed labels after the last Live Update, the trained classifier is discarded.** Turn Live Update on again and wait for the prediction before saving. Otherwise the project is saved without a classifier and Step 8 fails with *"no trained classifier stored"* (this happened with the first v4 upload, 2026-12-04).
2. **Project → Save Project** (`bestman_mito_2d_v4.ilp`). The first save after "Copy into project file" writes about 1.2 GB of image data and can take a minute.
3. **Project → Close Project** (or quit ilastik) **before copying the file.** ilastik keeps the `.ilp` (an HDF5 file) open while the project is loaded; close it first so the file on disk is complete.

> **Why the GUI export fails with `tif` / `multipage tiff`**: ilastik's `tif` export writes **2D only**, and `multipage tiff` writes **3D only**. The probabilities for a `tzyx` stack are 5D (`t, z, y, x, class`), so both fail with *"You are attempting to export a 4D result into a 2D file format"*. The pipeline runs headless with `--export_source=Probabilities --output_format=numpy --output_axis_order=tzyxc --export_dtype=float32` (see `scripts/stage4_segment.py`), which handles any dimensionality. Export settings saved in the project are overridden there.
>
> *Optional QC only*: to inspect probabilities in Fiji, choose **Format = `hdf5`** in *Choose Export Image Settings...* and open the result with Fiji's ilastik plugin. Usually it is enough to look at the prediction layers in the Training applet.

---

## Step 7: Transfer the `.ilp` to SciClone and check it arrived intact

Destination: the models folder, **`/sciclone/data10/<user>/mito_pipeline/models/`** (`$MITO_MODELS_DIR`; on SciClone, `source scripts/mito_env.bash && echo $MITO_MODELS_DIR` prints it). `bestman_mito_2d_v3.ilp` stays there untouched.

**PowerShell (Windows)**: size, checksum, upload.
```powershell
$WM  = "<your_username>"                                         # your W&M username
$ilp = "$env:USERPROFILE\ilastik_v4\bestman_mito_2d_v4.ilp"
(Get-Item $ilp).Length                                   # write this down
(Get-FileHash $ilp -Algorithm SHA256).Hash.ToLower()     # write this down
scp $ilp "${WM}@dev.sciclone.wm.edu:/sciclone/data10/${WM}/mito_pipeline/models/bestman_mito_2d_v4.ilp"
```
- A trained project is never 0 bytes. If `Length` is `0`, the project was never saved: reopen it in ilastik and repeat Step 6.
- Use `scp` (it reports errors). Dragging files in Windows Explorer or VS Code can silently leave a 0-byte file if the transfer is interrupted or the source is still locked.

**bash (SciClone)**: both numbers must match the Windows ones.
```bash
cd ~/mito-topology
source scripts/mito_env.bash
ls -l "$MITO_MODELS_DIR"                                  # v3 and v4 both present
stat -c %s "$MITO_MODELS_DIR/bestman_mito_2d_v4.ilp"      # size in bytes = Windows Length
sha256sum  "$MITO_MODELS_DIR/bestman_mito_2d_v4.ilp"      # = Windows Get-FileHash
head -c 4 "$MITO_MODELS_DIR/bestman_mito_2d_v4.ilp" | tail -c 3; echo   # prints HDF
```
`run_pipeline.bash` and Stage 4A also refuse a missing, empty or non-HDF5 `.ilp`, so a bad upload stops with a clear message.

**Naming rule:** once a file has been uploaded and its SHA-256 recorded, a changed model gets a **new** name (`bestman_mito_2d_v5.ilp`, ...). Never reuse a name for different contents. Before the upload, you can re-save v4 as often as you like.

---

## Step 8: Pre-flight check (SciClone)

Run the checker with ilastik's own Python (it has `h5py`; nothing to install). It only reads the file and takes a few seconds, so dev is fine.

**bash (SciClone)**
```bash
cd ~/mito-topology
source scripts/mito_env.bash
"$MITO_TOOLS_DIR/ilastik-1.4.2-Linux/bin/python" scripts/check_ilastik_project.py \
    "$MITO_MODELS_DIR/bestman_mito_2d_v4.ilp"
```
The project is ready only if the last line begins with **`READY`**. Expected lines:
- `[PASS]` ilastik version 1.4.2; workflow Pixel Classification;
- `[PASS]` label order `['Mitochondria', 'Background']`;
- `[PASS]` trained classifier stored;
- `[PASS]` features computed in 2D;
- `[PASS]` one line per stack (`lane lane0000`, `lane0001`, …): storage `ProjectInternal`. There are 11 if you kept every stack; v4 was trained on 9 (see History);
- `[PASS]` at least 150 Mitochondria and 300 Background voxels;
- `[WARN] in-cell Background not checked`. **This WARN is expected for v4; do not pass `--cell-mask`.** The option takes the cell mask of *one* movie and tests the Background strokes of *all* stacks against it, so with 11 stacks the percentage would be meaningless. The in-cell rule is checked instead by the Stage 4 foreground fraction in Step 9, and the pipeline stops any movie where more than 50 % of the cell is called mitochondria (exit 5).

**Per-stack label count** (for the record in Step 11). Every stack should have both classes and at least 2 time points:
```bash
"$MITO_TOOLS_DIR/ilastik-1.4.2-Linux/bin/python" -I - "$MITO_MODELS_DIR/bestman_mito_2d_v4.ilp" <<'PY'
import sys, h5py, numpy as np
s = lambda x: x.decode() if isinstance(x, bytes) else str(x)
with h5py.File(sys.argv[1], "r") as f:
    infos, sets = f["Input Data/infos"], f["PixelClassification/LabelSets"]
    for lane, ls in zip(sorted(infos), sorted(sets)):
        name = s(infos[lane]["Raw Data/nickname"][()])
        n = {1: 0, 2: 0}; tps = set()
        for b in sets[ls].values():
            d = b[()]
            for v in (1, 2): n[v] += int((d == v).sum())
            t0 = int(s(b.attrs["blockSlice"]).strip("[]").split(",")[0].split(":")[0])
            tps |= {t0 + int(t) for t in np.nonzero(d.reshape(d.shape[0], -1).any(axis=1))[0]}
        print(f"{name[:55]:55} Mito {n[1]:6d}  Background {n[2]:6d}  time points {sorted(tps)}")
PY
```
(Label value 1 = Mitochondria, 2 = Background. The first entry of each label block's `blockSlice` is its time range.)

---

## Step 9: Validate v4 against v3 BEFORE switching the pipeline

**Goal:** run Stages 3–5 with v4 on 20 movies and compare, stratum by stratum, with what v3 produced in the first full run.
- The **11 training-sample movies** (whole movies, all frames). v4 has seen 3 frames of each, so good numbers here are expected but not proof.
- The **9 held-out canary movies of that run** (the 10 canary movies minus one excluded duplicate). v4 has never seen these. They are the honest test.

**Everything goes to a separate folder, `/sciclone/scr30/$USER/ilastik_v4_val/`.** The production config, the production scratch (`mito_work`) and the production outputs are not touched. The test uses a copy of `pipeline_config.yaml` that differs only in the classifier. For a fair comparison, the run you compare with must have used the same code and settings otherwise.

This is a cluster run: **ask before submitting** if you are not the person who decides on cluster use. It takes about 1.5–3 h including queueing and about 50 GB on scr30. Every command below is a dry run until `--execute` is added.

### 9a. Set up (bash, SciClone; once per terminal)
Run these lines in **every new terminal** you use for Step 9. Without the two `MITO_*` exports, the jobs would write into the production folders.
```bash
cd ~/mito-topology
export VAL=/sciclone/scr30/$USER/ilastik_v4_val
export RUN1=/sciclone/scr30/$USER/mito_runs/EARLIER_RUN      # the name of the run to compare with
export SAMPLE=/sciclone/data10/$USER/mito_pipeline/ilastik_training/v4_sample_2026-12-03
export VAL_RUN=ilastik_v4_val
export MITO_SCRATCH_ROOT=$VAL/work MITO_OUTPUT_ROOT=$VAL/outputs   # isolate the test run
source scripts/mito_env.bash
echo "scratch=$MITO_SCRATCH_ROOT  outputs=$MITO_OUTPUT_ROOT"       # both must be under ilastik_v4_val
```
Run dir: `$VAL/mito_runs/ilastik_v4_val/`. Slurm logs: `/sciclone/scr30/$USER/mito_logs/ilastik_v4_val/`.

### 9b. Make the test config and the movie list (once)
```bash
mkdir -p "$VAL"
# Puts the classifier to test under "overrides:"
sed 's/^overrides:$/&\n  stage4_segment:\n    CLASSIFIER: "bestman_mito_2d_v4.ilp"/' pipeline_config.yaml > "$VAL/pipeline_config_v4_val.yaml"
diff pipeline_config.yaml "$VAL/pipeline_config_v4_val.yaml"      # exactly these two lines

python3 - "$SAMPLE/training_manifest.csv" "$RUN1" "$VAL/movies_v4_val.txt" <<'PY'
import csv, sys
manifest, run1, out = sys.argv[1:4]
sample_ids = [r["movie_id"] for r in csv.DictReader(open(manifest))]
excluded = {r["movie_id"] for r in csv.DictReader(open(run1 + "/movie_exclusions.csv"))
            if not r["reason"].startswith("cell_out_of_view")}   # edge exclusions stay: classifier test only
path_of = {r["movie_id"]: r["movie_path"] for r in csv.DictReader(open(run1 + "/results/qc_dashboard.csv"))}
id_of = {p: i for i, p in path_of.items()}
canary = [l.strip() for c in "SML" for l in open(run1 + "/lists/canary_" + c + "_c1.txt") if l.strip()]
held_out = [p for p in canary if id_of.get(p) not in excluded and id_of.get(p) not in sample_ids]
open(out, "w").write("\n".join([path_of[i] for i in sample_ids] + held_out) + "\n")
print(len(sample_ids), "training-sample movies +", len(held_out), "held-out canary movies ->", out)
PY
```
Expected: the `diff` shows the two new lines, and the script prints `11 training-sample movies + 9 held-out canary movies`. Only the duplicate exclusions are skipped. Two held-out movies whose cell leaves the frame stay in: they still test the classifier on unseen images.

### 9c. Submit Stage 3, Stages 4–5 and the aggregate
Run each command first **as shown** (dry run: read it), then again with **`--execute`** added at the end. The three phases can be submitted one right after the other: the dependencies make Stages 4–5 wait for Stage 3.
```bash
# Stage 3: expect "20 movie(s) found" and three arrays (S 8, M 10, L 2 on hima)
bash scripts/submit_run.bash stage3 --run-id "$VAL_RUN" --config "$VAL/pipeline_config_v4_val.yaml" \
    --movie-list "$VAL/movies_v4_val.txt" --inventory "$RUN1/scan/merged/sld_4d_inventory.csv" --no-refit

# Stages 4-5 with v4: there must be NO "[WARN] no valid ilastik project" line
bash scripts/submit_run.bash stage45 --run-id "$VAL_RUN" --config "$VAL/pipeline_config_v4_val.yaml"

# Cohort tables + QC dashboard, after all Stage 4-5 tasks
bash scripts/submit_run.bash aggregate --run-id "$VAL_RUN" --config "$VAL/pipeline_config_v4_val.yaml"
```
- Progress (one call, no need to poll more often than every few minutes): `bash scripts/submit_run.bash status --run-id "$VAL_RUN" --config "$VAL/pipeline_config_v4_val.yaml"`.
- If tasks end `TIMEOUT` or `OUT_OF_MEMORY`: `bash scripts/submit_run.bash retry --phase stage3 --run-id "$VAL_RUN" --config "$VAL/pipeline_config_v4_val.yaml" --execute` (or `--phase stage45`), then submit `aggregate` again.
- `FG_IMPLAUSIBLE(exit5)` in the status means v4 called more than half of a cell "mitochondria" on that movie. That is a failed validation, not something to retry.

### 9d. Compare v4 with v3 (bash, SciClone; light, fine on dev)
After the aggregate job has finished (`$VAL/mito_runs/ilastik_v4_val/results/qc_dashboard.csv` exists):
```bash
python3 - "$SAMPLE/training_manifest.csv" "$RUN1" "$VAL/mito_runs/$VAL_RUN" "$MITO_SCRATCH_ROOT" <<'PY'
import csv, glob, json, os, re, sys
manifest, run1, val_run, val_work = sys.argv[1:5]

def stratum(reason):                      # "year=2020; overcall_noise: ..." -> "overcall_noise"
    m = re.search(r";\s*(\w+)", reason)
    return m.group(1) if m else "?"

strata = {r["movie_id"]: stratum(r["reason"]) for r in csv.DictReader(open(manifest))}

def dashboard(run_dir):
    return {r["movie_id"]: r for r in csv.DictReader(open(run_dir + "/results/qc_dashboard.csv"))}

def stage4(row, work_root):               # (foreground fraction of cell, status, .ilp) from provenance
    paths = glob.glob(os.path.join(row.get("final_dir") or "/nonexistent", "*_provenance.json"))
    paths += glob.glob(os.path.join(work_root, row.get("cohort", ""), row["movie_id"], "*_provenance.json"))
    for p in paths:
        prov = json.load(open(p))
        if "stage4a_foreground_fraction_of_cell" in prov:
            model = prov.get("stage4_segmentation_metrics", {}).get("ilastik_model", "-")
            return prov["stage4a_foreground_fraction_of_cell"], prov.get("stage4_status", "ok"), model
    return None, "no Stage 4 result", "-"

v3, v4 = dashboard(run1), dashboard(val_run)
pct = lambda f: "-" if f is None else f"{100 * f:.2f}"
rows = []
print(f"{'group':9} {'stratum':20} {'movie':40} {'v3 obj/fr':>9} {'v4 obj/fr':>9} {'v4/v3':>6} {'v3 fg%':>7} {'v4 fg%':>7}  v4 status / model")
for mid, new in sorted(v4.items(), key=lambda kv: (kv[0] not in strata, strata.get(kv[0], ""), kv[0])):
    old = v3.get(mid)
    fg3 = stage4(old, "/nonexistent")[0] if old else None
    fg4, status, model = stage4(new, val_work)
    o3 = (old or {}).get("mean_objects_per_frame") or ""
    o4 = new.get("mean_objects_per_frame") or ""
    ratio = f"{float(o4) / float(o3):.2f}" if o3 and o4 and float(o3) > 0 else "-"
    group = "sample" if mid in strata else "held-out"
    print(f"{group:9} {strata.get(mid, 'canary'):20} {mid[:40]:40} {o3:>9} {o4:>9} {ratio:>6} {pct(fg3):>7} {pct(fg4):>7}  {status} / {model}")
    rows.append({"movie_id": mid, "group": group, "stratum": strata.get(mid, "canary"),
                 "v3_objects_per_frame": o3, "v4_objects_per_frame": o4, "v4_over_v3": ratio,
                 "v3_fg_fraction_of_cell": fg3, "v4_fg_fraction_of_cell": fg4, "v4_status": status, "v4_model": model})
out = os.path.join(val_run, "v3_vs_v4.csv")
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("saved", out)
PY
```
It prints one line per movie (v3 vs v4 objects per frame, their ratio, and the foreground as % of the cell) and saves the table as `v3_vs_v4.csv` in the run folder.

### 9e. Success criteria
These are rules of thumb for a decision you make, not automatic thresholds. Every number outside them gets a visual check before you accept or reject.

**Must all hold:**
1. All 20 movies finish Stages 4–5. No exit 5 (`FG_IMPLAUSIBLE`), no Stage 4 error.
2. The `model` column says `bestman_mito_2d_v4.ilp` for every movie (proves v4 was really used).
3. The foreground stays a small minority of the cell in every movie. Under v3 it was 0.4–8.5 %. Anything above ~15 % needs a visual check; 50 % stops the pipeline.

**Per stratum:**

| Stratum | v3 baseline | Expected with v4 |
|---|---|---|
| `overcall_noise` (stacks 1, 2) | over 1,000 objects/frame | **Sharp drop**: v4/v3 ≤ 0.5, ideally into the range of the references (tens to ~200 objects/frame). |
| `undercall` (stacks 4, 5) | fewer than 25 objects/frame; 0.4–0.6 % foreground | **Rise**: v4/v3 ≥ 1.5 in objects/frame and foreground. Visually, the new objects must be dim mitochondria, not texture. |
| `dense_crowded` (stack 3) | over 1,000 objects/frame, about 4 % foreground | Fewer fragments: objects/frame falls while the foreground stays similar (about ± 50 %). Judge visually. |
| `reference*` (stacks 6–8) and the **9 held-out canary movies** | 12–199 objects/frame | **Similar**: most within v4/v3 = 0.67–1.5. No systematic shift in one direction across the held-out movies. |
| `channel2_mito`, `cohort_2025`, `objective_variation` (stacks 9–11) | 54–172 objects/frame | No collapse and no blow-up (v4/v3 between 0.5 and 2), unless a visual check shows v3 was wrong there. |

**Visual check** (at least one movie per stratum, plus every movie outside its expected range): open in Fiji the v4 maps in `$VAL/work/<cohort>/<movie_id>/`: `<movie_id>_mito_norm.tif`, `<movie_id>_Probabilities.tif` and `<movie_id>_mito_labels.tif`. The labels must sit on mitochondria, not on the cell outline texture. The same movie's v3 labels are in `/sciclone/scr30/$USER/mito_work/<cohort>/<movie_id>/<movie_id>_mito_labels.tif`.

**Outcome:**
- **Pass**: go to Step 10. Keep `v3_vs_v4.csv` with the record (Step 11).
- **Fail**: go back to ilastik (Steps 4–5) on the strata that failed, save as `bestman_mito_2d_v5.ilp`, and repeat Steps 7–9 with `v5` in place of `v4` (use a new `VAL_RUN` name, for example `ilastik_v5_val`).
- The test folder `$VAL` (about 50 GB on scr30) can be deleted once the decision is recorded. Ask before deleting.

---

## Step 10: Switch the pipeline to v4 (only after Step 9 passes)

1. In `scripts/stage4_segment.py`, change the setting **`CLASSIFIER`** at the top to `"bestman_mito_2d_v4.ilp"`.
2. **What this triggers:** the classifier is part of what a finished Stage 4 is checked against. So **Stages 4 and 5 run again for every recording** the next time it is submitted. Stage 3 does not.
3. If the Stage 3 images of a recording are gone, run Stage 3 again too (`--stages 3,4,5`).
4. Record the switch (date, old → new file, SHA-256 of v4) in `CHANGELOG.md`.

---

## Step 11: Reproducibility record

Fill this in and save it as `bestman_mito_2d_v4_provenance.yaml` next to the `.ilp` in `$MITO_MODELS_DIR`, and paste it into `CHANGELOG.md`.

```yaml
ilastik_classifier_provenance:
  project_filename: "bestman_mito_2d_v4.ilp"
  date_trained: "YYYY-MM-DD"
  trained_by: "<name>"
  ilastik_version: "1.4.2"            # Help -> About; must match the HPC binary (setup_hpc_env.bash)
  workflow: "Pixel Classification"
  started_from: "new project"         # not a copy of v3
  ilp_size_bytes: <from Step 7>
  ilp_sha256: "<sha256sum on SciClone; must equal the Windows Get-FileHash>"
  training_sample:
    folder: "/sciclone/data10/<user>/mito_pipeline/ilastik_training/v4_sample_2026-12-03"
    manifest: "training_manifest.csv"   # per-stack sha256, frames, stratum, v3 metrics
    selection: "selection.csv"
    n_stacks: 11
    all_sha256_ok: true                # Step 1 check
  axes_in_ilastik: "tzyx, shape (3, Z, Y, X) for all 11 lanes"   # note any lane you had to fix
  input_storage: "Copy into project file"
  feature_configuration:
    computation_mode: "2D (per Z-slice), all scales"
    gaussian_smoothing_sigmas: [0.3, 0.7, 1.0, 1.6, 3.5, 5.0]
    laplacian_of_gaussian_sigmas: [0.7, 1.0, 1.6, 3.5, 5.0]
    gaussian_gradient_magnitude_sigmas: [0.7, 1.0, 1.6, 3.5, 5.0]
    difference_of_gaussians_sigmas: [0.7, 1.0, 1.6, 3.5, 5.0]
    structure_tensor_eigenvalues_sigmas: [0.7, 1.0, 1.6, 3.5, 5.0]
    hessian_of_gaussian_eigenvalues_sigmas: [0.7, 1.0, 1.6, 3.5, 5.0]
  class_definitions:
    label_1_channel_0: "Mitochondria (1-px core strokes, dim as well as bright, inside saturated clusters)"
    label_2_channel_1: "Background (in-cell texture and speckles, clefts between mitochondria, one stroke outside the cell)"
  labels_per_stack: |
    <paste the output of the per-stack label count, Step 8>
  preflight_check: "READY (n FAIL, n WARN)"   # last line of check_ilastik_project.py
  validation:
    run: "/sciclone/scr30/<user>/ilastik_v4_val/mito_runs/ilastik_v4_val"
    table: "v3_vs_v4.csv"
    outcome: "<pass / fail, and why, per stratum>"
  export_settings:   # set by stage4_segment.py, not by the GUI
    source: "Probabilities"
    dtype: "float32"
    format: "numpy (.npy), axis order tzyxc; channel 0 = Mitochondria (MITO_CLASS)"
  notes: "<anything unusual: stacks you could not label, ambiguous regions, ilastik warnings>"
```

---

## History: earlier classifiers (for context; do not repeat)

| Version | Date | Trained on | What happened |
|---|---|---|---|
| v1 | 2026-11-23 | 1 movie | Too few labels, painted mostly on saturated cores. The mito channel of that movie turned out to have **no signal** (≈ 0 σ; a photoactivatable construct), so the classifier was effectively an intensity threshold (output correlated 0.97 with raw intensity). Its first upload also arrived as a 0-byte file. Led to: the raw-signal QC (FAIL_NO_SIGNAL, exit 3), Rule A2, and the size/SHA-256 checks in Step 7. |
| v2 | 2026-11-24 | 1 other movie | Only 15 Mitochondria / 16 Background voxels, and **0 % of the Background inside the cell**. It learned "inside the cell = mitochondria" and called 99.4 % of the cell foreground; Stage 4 then tiled the cytoplasm into fake "mitochondria". Led to: the pre-flight check, Rule A3 (in-cell Background) and the exit-5 guard (`MAX_FOREGROUND_SHARE`). |
| v3 | 2026-11-24 | The same stack as v2 | 58 Mitochondria / 262 Background voxels (below the 150/300 rule of thumb, so the current checker says NOT READY), all at time point 0; 44 % in-cell Background; 2D features. Plausible on its own movie. Used for the first full run. Across 85 movies it over-called noise on low-contrast movies, fragmented crowded shafts, under-called some high-contrast movies, and left saturated cores as rings. |
| v4 | 2026-12-04 → | 11 stratified stacks prepared; **9 used**. Stacks 7 and 9 were removed by the trainer: the whole cell glows and there are no distinguishable mitochondria. Both stay in the Step 9 validation as unseen movies. | In use. A handful of movies cannot represent an archive that spans several years, constructs and two objectives. |

---

## Appendix: Why Pixel Classification (evaluation of ilastik's built-in workflows)

ilastik offers several workflows ([overview](https://www.ilastik.org/documentation/)). The pipeline uses only the first and does the rest itself: a watershed splits mitochondria that touch (Stage 4B), and Stage 5A follows them.

| Workflow | What it does | Decision |
|---|---|---|
| **Pixel Classification** | Learns from brush strokes and gives every voxel a probability of being mitochondrion | **Used.** Separates mitochondria from haze with little training |
| Autocontext | The same twice, the second time with the first result as input | Not used. Could sharpen borders in very noisy recordings, but takes twice as long |
| Automatic Tracking | Follows objects over time | Not used. Needs the commercial CPLEX libraries and is made for dividing cells |
| Object Classification | Turns the probabilities into objects with a threshold and sorts them by shape | Not used. A threshold joins mitochondria that touch, as they often do in a thin process |
| Density Counting | Estimates how many objects are in a region | Not used. Works in 2D only and gives no places or volumes |
| Multicut | Cuts an image along visible borders | Not used. Mitochondria are filled spots here, without a visible border |
| Carving, Neural Network | Marks objects one by one; runs a ready-made network | Not used. Carving is manual work for every object |

Cellpose was considered for splitting. On one of our movies its standard model `cyto3`, made for whole cells, covered only 18% of the mitochondria, the watershed 100%. Every run used the watershed.

**What this means for training:** paint `Background` in the dim gaps *between* mitochondria that touch (Rule B). That dip is where the watershed draws the border.
