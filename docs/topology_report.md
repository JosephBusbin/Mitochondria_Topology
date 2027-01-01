# Finding mitochondria by topology: what we learned
*Final report of the topology project (Phases 0-7), 2026-12-26. Recordings are described and not named, because they are unpublished.*

> **Later (2026-12-31):** S0 is the pipeline's default, S2 an option for dim recordings. S2 has drawn whole outlines since 2026-12-29 and was the default for one day (2026-12-30), until pictures of whole cells showed that S0's outlines are better. Final results: [../RESULTS.md](../RESULTS.md). The findings below are those of the report's date; where it says "the current pipeline", it means S0, and S2's outlines were still tight cores.

## In short
- **S2, the new method, finds mitochondria better than the current pipeline (S0) in synthetic movies**, where the answer is known: F1 0.72 against 0.52.
- **In real recordings it leans better, but missed our mark by one.** In a blinded comparison of 19 held-out recordings S2 was no worse in 12; we had asked for 13.
- **Recommendation, by the rule fixed beforehand: keep S2 as a separate tool.** The pipeline stays as it is.
- **Splits and merges cannot be counted** from these recordings with anything we tried. We report none.
- **Both the recordings and the method limit us.** Haze, fading and alignment cost a lot, but better recordings alone would not have met our mark for splits and merges: about 40% of events were lost even in clean synthetic images.

## The question
The current pipeline marks bright pixels with a trained classifier (ilastik) and cuts them into objects. It misses mitochondria in crowded places and outlines noise in dim ones. Could a method built on the *shape* of the brightness do better, and could it show mitochondria splitting and merging?

## The methods in plain words
- **S0** is the current pipeline.
- **S1** is a plain brightness threshold, for comparison.
- **S2** treats the image as a landscape. It lowers a water level from the highest peak, and notes for each peak how far the level falls before it joins a taller one. Peaks that stand out more than noise does in the same recording are kept. Each object is the bright core around its peak, down to 0.7 of its height. The setting was chosen once, on synthetic movies, and not changed during this work.

**What S2's outlines are for:** counting and following positions. They are tight cores, so they do not measure length or volume.

## Step by step: the calls of S0 and S2
*The code as it is today, with its default settings.* In short:

```text
# S0: a classifier marks the area, its shape is split         scripts/stage4_segment.py, scripts/split_touching.py
foreground = ilastik(cleaned) > 0.5
height     = distance_transform_edt(foreground) * brightness
seeds      = h_maxima(height, 0.05)                         # peaks of the SHAPE, fixed limit
objects    = watershed(-height, seeds, mask=foreground)

# S2: peaks of the image are kept if noise cannot explain them          tda/s2.py, tda/merge_tree.py
smooth     = gaussian_filter(even_noise(raw), 1 px)
image      = smooth - grey_opening(smooth, disc of 1 um)
peaks      = find_peaks(image, cell)                        # peaks of the BRIGHTNESS: persistent homology
kept       = peaks where top - saddle >= lowest_height      # limit from the noise of this recording
cores      = watershed(-image, kept, mask=cell), down to 0.7 of each peak
objects    = majority(cores)                                # whole outlines, tda/outlines.py
```

| Step | S0 | S2 | Kind of method in S2 |
|---|---|---|---|
| **Starts from** | the cleaned images of Stage 3 | the original images; from Stage 3 only the cell mask and the drift | |
| **Even out the noise** | | `even_noise`: Anscombe transform, so that noise is equally strong in bright and dark places | statistics |
| **Smooth** | `cv2.medianBlur` (Stage 3) | `ndimage.gaussian_filter`, 1 px within each slice | filter |
| **Remove haze** | top-hat, `cv2.morphologyEx(..., cv2.MORPH_TOPHAT)`, radius 15 px (Stage 3) | image minus its **opening**, `ndimage.grey_opening`, radius 1 µm. This is a top-hat too, but a narrower one | morphology |
| **Where can mitochondria be?** | where ilastik's probability is above 0.5 | everywhere in the cell | |
| **Find candidates** | `distance_transform_edt`, then `h_maxima`: peaks of the *shape* of the area | **`find_peaks`: all peaks of the *brightness*, each with its persistence** | **topology** |
| **Which ones count?** | those that rise 0.05 µm above the dip beside them, a fixed limit | `measure_noise` and `lowest_height`: those that stand out more than noise in the same recording. About 20% false ones are accepted (Benjamini-Yekutieli) | statistics |
| **Separate neighbours** | `watershed` on the shape | `watershed` on the brightness, `grow_objects` | morphology |
| **Outline** | the edge of ilastik's area | `outlines.majority`: at least two of four must agree (below) | vote |
| **Help from other frames** | the objects of the frame before, against flickering | an object below 0.5 µm³ must also be in the frames before and after | |
| **Drop the smallest** | `drop_small`, 0.10 µm³ | the same | |

**The topology step, `find_peaks` in [merge_tree.py](../tda/merge_tree.py)**
1. Sort all voxels of the cell from bright to dim, and let them appear in this order.
2. A voxel without a neighbour that is already there starts a new island: a **peak**. Each voxel has 26 neighbours, those that share only a corner included.
3. A voxel between two islands joins them. The island with the lower peak ends here, at its **saddle**.
4. **Persistence = brightness of the peak minus brightness of its saddle.**

In the language of topology this is *0-dimensional persistent homology of the superlevel sets*, or a merge tree. It is calculated with a union-find in our own code, made fast with Numba, and not with a TDA library such as GUDHI. We use only this part of TDA: connected pieces, no loops and no hollow spaces.

**The four votes for an outline, in [outlines.py](../tda/outlines.py)**
- `halfway`: down to halfway between the peak and its surroundings, after an opening with a wider disc (`cv2.MORPH_OPEN`, 2 µm)
- `classifier`: as far as ilastik sees mitochondria. Only here does the trained classifier decide anything about S2's objects
- `edge`: where the brightness changes fastest (`np.gradient`, then `watershed` on the slope)
- `lower_cut`: down to 0.6 of the peak's brightness

**What is topology here, and what is not**
- **Opening, closing, top-hat and watershed are mathematical morphology,** a neighbour of topology. Openings prepare the image for S2. A *closing* (`ndimage.binary_closing`) is used only in Stage 3: it fills gaps in the cell mask if that is drawn from the mitochondria. Both methods use this mask.
- **S0 has a relative of persistence in it.** `h_maxima` also keeps peaks by how far they rise above their saddle, and for well-behaved functions the two are proven to be the same ([Boutry 2022](https://doi.org/10.1007/s10851-022-01104-z)). So the real difference is *what* the peaks are measured on (the shape of an area that was already marked, or the brightness itself) and *who sets the limit* (a fixed number, or the noise).

Sources for each method: [bibliography](BIBLIOGRAPHY.md#topology).

## What worked
**Synthetic movies with a known answer** (120 movies, scored once):

| | F1 | Precision (found objects that are real) | Recall (real ones found) | F1 in dim movies |
|---|---|---|---|---|
| S0, current pipeline | 0.52 | 0.57 | 0.55 | 0.29 |
| S1, threshold | 0.60 | 0.78 | 0.48 | **0.65** |
| **S2, new** | **0.72** | **0.89** | **0.63** | 0.55 |

S2's gain is mostly in not reporting things that are not there. It has two weak points: touching mitochondria count as one (2% of touching pairs separated, against 16% for S0), and in dim movies it misses many.

## What did not work
- **Splits and merges** (Phase 5). On the tuning movies we found about a quarter of the events (recall 0.24-0.29); the mark was 0.60 at a precision of 0.70. Even with clean images it stayed near 0.43. Haze is the largest loss: S2 often sees one peak where there are two halves.
- **Removing more haze** than S2's opening already does, to see splits and merges (one limited trial of four treatments). None was better.
- **MitoTNT**, an existing tracker, and filling in slices (Phase 6). MitoTNT recovered 27% of the links at a precision of 48%. About half of the traced skeleton points lay on no mitochondrion. On clean scenes the tools work, so the images are the reason.

## Real recordings (Phase 7)
27 recordings, 1,172 frames, every frame measured by S0, S1 and S2. Code and rules were frozen before 19 held-out recordings were opened, once. No job had to be rerun.

| Test on the 19 held-out recordings | Needed | Got |
|---|---|---|
| At least half of S2's objects found again in the next frame | 13 | 19 |
| S2 no worse than S0 by eye, without knowing which was which | 13 | 12 |

- **By eye:** S2 better in 11, the same in 1, S0 better in 5, can't tell in 2. Among the 16 clear answers, 11 to 5 would come up by luck about one time in five. Some of these recordings probably come from the same animal; counted once per name code it is 8 to 5, which luck gives more than half the time. So this is a weak lean, not evidence that S2 is better. The judge put finding the right objects before the shape of the outline, and often noted that the two methods "err differently".
- **The verdict depends on how doubtful answers are read: 11 to 13.** One recording was "can't tell", leaning to what turned out to be S2; counted for S2 it makes 13, and the rule would have recommended S2 as an option in the pipeline. Another was a win for S2 with low confidence; counted as "can't tell" it makes 11. A third, a doubtful win for S0, changes nothing. We fixed the reading before opening the key and keep it.
- **Found again:** 73% of S2's objects in the median held-out recording, 73% of S0's, 53% of S1's; by chance at most 7%. So S2's objects are not random, but S2 is no more repeatable than S0. S0 has an advantage here: it starts from the previous frame's objects and searches a slightly larger region. Half is an easy mark, since all development recordings passed it too. How much is enough is a subjective judgement.
- **What is missing for S2 to enter the pipeline:** a clear win by eye. Seen afterwards, and not tested: in the held-out recordings the user preferred S0 only where S2 found *more* objects than S0 (5 of 11 such recordings), never where it found fewer (0 of 8). One recording that had been set aside goes the other way, and the pattern could be luck. S2 may be adding false objects or cutting some mitochondria in pieces there.

## How to use S2's counts
1. **Do not read a falling count as lost mitochondria.** S2's count falls as the recording fades. In one recording it drops by almost half while the contrast falls to a fifth; S0 stays level. Compare only stretches of similar contrast.
2. **Counts are too low**, most in dim and crowded places. On synthetic movies S2 finds 63%. We do not correct for it.
3. **Counts from different slice spacing can differ by up to about 30%** for that reason alone.
4. **Look at the alignment first.** In two long recordings the end cannot be used: in one the measured drift carries the cell out of the image, in the other two alignment jumps are followed by a sudden drop of the count. Leave out such stretches.
5. **Very dim recordings** give counts that cannot be trusted, and in a few recordings another green marker may be in the image.
6. The 27 recordings come from 19 name codes, probably animals. They are not 27 independent samples.

## Limits
- No real recording has a known answer. "Found again" shows that an object is repeatable, not that it is a mitochondrion.
- One person judged one frame per recording. S0's outlines are often larger and can lie up to 1.5 um outside the cell, so the blinding may not have been perfect.
- S2's objects in the judged pictures are not exactly those in the tables: in 11 of the 19 the count for the same frame differs, mostly by 1-3, but by a third in one. The probable cause is that the picture script measures the noise in a slightly different part of the image. It also shows how much S2 depends on its noise measurement.
- The held-out recordings were not untouched: one frame of each had been measured earlier to choose usable recordings. S2's settings were not based on them.
- Some low percentages come from alignment slips that the jump check does not mark. They are left in.
- The cell outline was derived from the mitochondria themselves in at least the eight development recordings, and the outlines of eight recordings were corrected by eye.

## What to record next time
Best supported first. Exact targets should be tried on a short test recording.
1. **Less haze.** It cost more events than anything else in the synthetic movies: without it about twice as many were found. A sharper optical method should help more than our software did.
2. **Steady alignment.** Keep the cell in the middle of the field and the stack, and correct drift while recording. In one recording jumps make more than a quarter of the frames unusable for matching, and in two the ending is lost.
3. **Light spread over the whole recording.** In several recordings contrast fell to about a third or less, which makes early and late counts incomparable.
4. **Fine slices, about 0.5 um**, at the same spacing in every recording that will be compared.
5. **A second marker that fills the cell**, so that the outline does not depend on the mitochondria.
6. **No second green marker** in the mitochondria channel.
7. **Less time between frames**, as a reasoned wish and not a result. A split takes seconds, so shorter gaps should help. But across our 27 recordings the interval (4.6 to 25 s) shows no link with the share found again, and in our tests it was not the main limit.

These wishes compete: faster, finer and dimmer cannot all be had at once. For counting, put light and steadiness first. For splits and merges, put low haze first.

## After this report: a new blur, and all 67 recordings
On 2026-12-27 S2's blur was raised from 0.7 to 1.0 px, after a check on 120 new synthetic movies (F1 0.671 to 0.683). **Every number above was made with 0.7 px.** In the same 27 recordings the new setting finds 8% more objects,
and they are found again about as often. It has not been compared with S0 by eye, so the verdict of Phase 7 stays. All 67 recordings were counted with it.

## More
- How to run S2: [the guide](manuals/using_the_pipeline.md#6-s0-or-s2-how-the-mitochondria-are-found). The method: `tda/s2.py`. The made-up movies and the score: `tda/benchmark.py`.
- The notes on every phase, the tables and the figures of single recordings are kept with the lab's data.
