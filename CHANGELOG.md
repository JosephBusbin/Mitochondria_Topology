# Changes

What changed, why, and what it does to the results. Newest first. File names are those of the time; since 2026-12-26 many scripts have new names.

## 2027-01-01
- **Ready to be published:** recordings, plasmids and storage folders are no longer named in the code, the tests and the documents. `describe_run.py` takes the groups it compares from the table of recordings,
  skips figures that have no data, and draws a measure that is 0 everywhere. `plot_time_series.py` says when a number is not in the table. No effect on results.
- **The topology report shows S0 and S2 side by side, call by call,** and says which steps are topology and which are not. The README links to it, and the bibliography has the sources.
- **Two recordings count as two cells.** They had been averaged as one, but follow two cells in the same field. *Results:* 14 whole cells instead of 13; mitochondria per cell 90 to 87, total volume 182 to 181 µm³,
  distance from the cell body 7.1 to 5.8 µm, share in the cell body 30 to 33%. Objects, tracks and tables of the recordings are unchanged.
- **`RESULTS.md` says more about its limits:** the share that moves depends on the time between pictures (18% in fast recordings, 7% in slow ones), few cells, slice distance, cells that leave the image, and three smaller weaknesses.
- **"Signal-to-noise" is now called brightness ratio** in all documents, because that is what `estimated_snr` measures. The column keeps its name.

## 2026-12-31
- **S0 is the default of Stage 4 again** (`METHOD: S0`), by the user's decision. Drawn over whole cells in all 67 recordings, its outlines follow the mitochondria better than S2's. S2 stays as an option and suits dim recordings.
- **Final results** made with S0. Five recordings are left out for haze, and one cell that is too dim is out of the main set: 47 recordings instead of 50, 60 kept instead of 65. S0's objects and tracks themselves are unchanged.
- **README and RESULTS.md rewritten** as a short introduction and a short list of results, with broad averages only. Everything about running the pipeline is now in `docs/manuals/using_the_pipeline.md`. The table of all recordings moved to the results folder.
- **`RESULTS.md` compares our averages with published values** for length, volume and movement. New sources in the bibliography.
- **MIT license** added for code and documentation. Images and results are not covered by it.
- **`readme_graphics.py`** makes the four pictures of the README. The push check lets exactly these four through.
- **The review page** (`check_pictures.py`) promises red outlines only if they are drawn.
- **Clean-up:** two settings that no script read are gone from `pipeline_config.yaml` (`primary_cluster`, `partition_max_mem_gb`), and the prompt log is shorter. No effect on results.
- **Repaired after the independent review.** None of it touched a stored result: all records were checked.
  - `run_pipeline.bash`: when a stage runs, all later ones run too. Before, Stage 3 could run without Stage 4, and S2 then lost its correction of the places (up to half a voxel). A stage counts as unfinished from the moment it starts again, so a failed repeat no longer looks complete.
  - Refused now: a misspelled source of the cell mask, a voxel size or frame interval of 0, overrides for scripts that take none, a record without Stage 4 in Stage 5A, and an answer of ilastik in another shape.
  - `stage5b_profile.py` empties its table if there are no tracks, instead of leaving an older one.
  - `plan_run.py` warns again if a job fits no node or the canary still runs, and says when `sacct` does not answer.
  - `slidebook.py`: two jobs that extract the same recording no longer share a folder.
- **More tests** (265 instead of 246), among them all default settings against those of the results, and the whole pipeline with a drifting cell.

## 2026-12-30
- **S2 is the default of Stage 4** (`METHOD: S2`), by the user's decision after comparing the 8 recordings with the largest differences. S0 stays available with `METHOD: S0`. *Results:* the present results are now those of S2,
  described in the new `RESULTS.md`. The default was run again for three recordings: identical objects and tracks.
- **Tools that compare with S0 refuse folders made with S2** (`count_objects.py`, `benchmark.py`). Before, they would have compared S2 with itself.
- **`plot_time_series.py` works again.** It had failed at its start since the refactor of 2026-12-26. The test of the whole pipeline now runs it too.

## 2026-12-29
- **Stage 4 can find the mitochondria with S2** (`METHOD: S2`, with whole outlines). The default is unchanged (S0), and so are its results. Stage 5A corrects the places of S2's objects by up to half a voxel, because S2 works on the original frames.
- **Small objects of S2** (outline below 0.5 um3) stay only if the frames before and after both have them.
- **All 67 recordings run with S2** in a new folder. *Results,* S0 to S2: mitochondria per whole cell 97 to 138, total volume 185 to 268 um3, movement the same. The typical size rises from 0.82 to 1.68 um3 because S2 leaves
  out S0's many tiny pieces; mitochondria found by both have the same size. The two methods do not agree on which recordings have large mitochondria.

## 2026-12-28
- **Trial of larger outlines for S2** (`tda/outlines.py` and three scripts that compare them). S2 and the pipeline are unchanged. *First results:* the same objects with 0.9 to 1.4 times the pipeline's volume instead of 0.54.
  *Chosen:* `majority`, two of four votes. On 240 new made-up movies as many right objects as today (F1 0.692 / 0.735 instead of 0.700 / 0.736) with 1.16 / 0.95 instead of 0.77 / 0.60 times the true volume (thin / varied).
  A rule against objects that blow up was tried and deleted: in real recordings it removed large mitochondria. In blinded sheets of 23 recordings the pipeline was picked 9 times, `majority` 6, S2 today 5.
- Made-up movies can have mitochondria of different width, length and bend (`benchmark.py --varied`), and keep the true shapes. Movies without this option are the same as before.
- `count_objects.py` compares masks and shifts by content. Before, it refused correct ones that were stored in another way. Its counts do not change.

## 2026-12-27
- **S2 blurs by 1.0 px instead of 0.7** (`tda/s2.py`). F1 0.671 to 0.683 on 120 made-up movies made for this check, mostly because more dim mitochondria are found; in bright hazy movies 29% instead of 26% of the objects
  are false. All 67 recordings are counted again in a new folder. The results of Phase 7 were made with 0.7 px and stay as they are. *Results in real recordings:* 8% more objects, found again about as often as before.
- The contrast of a recording has its own blur, still 0.7 px, so that the limit for "dim" changes as little as possible (one recording falls below it).
- **Jobs are told the storage folders by name** (`plan_run.py`). Before, a job used the default folders if `sbatch` handed no variables on. Results do not change.
- The README was rewritten, and outdated statements in the manuals corrected.

## 2026-12-26: Refactor
- **All scripts rewritten:** settings at the top of each script, one place for each setting, unused and stopped code removed (Cellpose, fission and fusion, stopped experiments).
  *Results:* identical images, masks, labels, tracks and tables in five recordings, apart from the removed columns.
- **Changed on purpose:**
  - Gaps between pieces of a cell mask are bridged in a straight line when the distance from the cell body is measured. Before, separate pieces had distance 0 and counted as cell body.
  - Stage 3 records how much of the cell is inside the image in each frame, and warns below 90%.
  - A file without pixel size or frame interval is refused; before, standard values were assumed. No recording was affected.
  - A stopped extraction leaves no unfinished image that a second start would take for finished.
  - Cell masks and labels are compressed. `run_pipeline.bash` no longer deletes images on scratch.
  - Blinded pictures no longer print which method is which, and measure the noise in the same way as the tables.
- **8 recordings repeated with corrected cell masks**, in a new folder; run 3 is unchanged. *Results:* median of the main set, volume 0.870 to 0.824 um3, length 1.68 to 1.66 um,
  movement 0.52 to 0.53 um per min.

## 2026-12-13 to 26: Topology project
The pipeline itself changed only in one point:
- **Pieces of the cell mask can be chosen or joined by hand** (`config/cell_mask_choices.csv`). Stage 3 otherwise keeps only the largest piece, which cut off parts of 8 recordings.

New, beside the pipeline: method S2, a better benchmark (real camera noise, crowding, haze), and counts of 27 recordings. Results: `docs/topology_report.md`. S2 did not replace the pipeline's segmentation, because it missed the mark
set beforehand by one recording.

## 2026-12-09 to 11: Example data and documentation
- **ilastik's limits for threads and memory now work.** It had silently ignored the old options, so runs 1-3 used 8 threads on 4 cores. No effect on results.
- Extracted files are written to storage completely before their size and checksum are recorded. Before, Stage 3 of the last file could run twice.
- Each run records the code version of every phase and whether there were uncommitted changes.
- Example data to test the pipeline with. It was run several times from the instructions and matched run 3 (largest difference 0.007 um3 in total volume).
- A classifier without its training images, for sharing. Same predictions.

## 2026-12-08: Run 3, the present results
- **Fission and fusion switched off.** Most events could not be judged by eye, and their links had joined separate tracks (19% of all tracks). *Results:* the same objects, 25,055 instead of 19,633 tracks in the 73 reviewed recordings.
- The user's review of all recordings is part of the tables. 67 recordings kept; 50 are in the main set (good segmentation and tracks, each recording once).
- New: description of the whole set, check of the cell bodies, one example time series, figure of the pipeline.

| Measure (run 3, one value per recording) | Recordings | Median | Quartiles |
|---|---|---|---|
| Size (um3) | 50 | 0.87 | 0.66-1.21 |
| Length (um) | 50 | 1.68 | 1.26-2.16 |
| Small dots under 1 um (%) | 50 | 29.5 | 20.1-39.6 |
| Moved in about 60 s, sideways (um), only with steady alignment | 22 | 0.32 | 0.21-0.55 |
| Mitochondria per frame, whole cells, one value per cell | 15 | 95 | 66-132 |
| In the cell body (%), one value per cell | 14 | 24 | 16-40 |

## 2026-12-07: Run 2
- **Classifier v4** instead of v3. v3 left out the brightest voxels. *Results:* about 1.9 times as many objects per frame.
- **Lowest accepted signal raised from 3 to 10 noise SDs.** This stops recordings in which noise was outlined: three, one of them already at the old limit.
- 11 recordings with coded names added. 97 recordings, 73 complete.

## 2026-12-01 to 06: Run 1
- **The channel with the mitochondria is read from the file.** With a fixed channel, 7 of 13 two-channel recordings would have been swapped.
- Recordings with one channel get their cell mask from the mitochondria. Recordings with 4 to 9 frames are accepted as a separate group.
- Recordings are left out if the cell is more than 1 um outside the image sideways (18), if they are copies of others (2), or if the mask lies on the wrong thing (1).
- Splitting touching objects is about 16 times faster, with identical labels.
- Jobs of Stages 4-5 are no longer cancelled when the list of finished Stage 3 jobs expires.
- A comparison of 15 variants of Stage 3 gave no reason to change it.

## 2026-11-24: Repairs after the first complete run
- **Stage 3:** haze is removed before the cell is cut out (before, thin processes were saturated and the edge glowed). Drift is measured on structures only (79 px had been reported as at most 5). The signal is checked before scaling,
  so that pure noise is stopped. Matching the brightness of frames no longer pushes the brightest voxels to the maximum. The correction for depth follows the cell channel instead of the mitochondria.
- **Stage 4:** a watershed splits touching objects, helped by the objects of the frame before. A classifier that marks more than half of the cell is refused. The smallest object is 0.10 um3 instead of 0.05.
- **Stage 5:** objects outside the cell mask are moved to it if they are within 1.5 um, otherwise marked as outside. Before, they counted as "basal process" at distance 0.
- New: filter for constructs by file name, planning of large runs, made-up movies with known answers.

## 2026-11-10 to 23: First version
- Extraction from SlideBook 6 files with the maker's own reader; the one in Bio-Formats fails on them. The 2026-09 version of that reader does not load on Linux, so the cluster uses the one of 2025-07-30.
- Module for reading and writing images rewritten: pixel size and interval had been lost silently, and stacks of 3 or 4 slices were stored as colour images.
- ilastik's answers are exported in a format that allows time-lapse stacks. Before, a rough substitute was used without notice.
- One setting for the storage folder; installation by script.
