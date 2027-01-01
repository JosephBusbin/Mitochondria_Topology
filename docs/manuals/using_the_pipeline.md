# Using the pipeline

The full guide, from microscope files to tables. For what the project is about, start with the [README](../../README.md).

1. [What you need](#1-what-you-need)
2. [Install it](#2-install-it)
3. [First try with example data](#3-first-try-with-example-data)
4. [A whole run](#4-a-whole-run)
5. [One recording only](#5-one-recording-only)
6. [S0 or S2: how the mitochondria are found](#6-s0-or-s2-how-the-mitochondria-are-found)
7. [Change a setting](#7-change-a-setting)
8. [What you get](#8-what-you-get)
9. [Check a run](#9-check-a-run)
10. [Before you trust a number](#10-before-you-trust-a-number)
11. [Common problems](#11-common-problems)
12. [The scripts](#12-the-scripts)
13. [Working on the code](#13-working-on-the-code)

---

## 1. What you need

| | |
|---|---|
| **Recordings** | 3D time-lapses in SlideBook files (`.sld`), or OME-TIFF files. At least 15 slices and 10 frames (4 to 9 frames are marked "short"), and mitochondria labelled in one color |
| **A cluster with Slurm** | Written for SciClone at William & Mary. On another cluster, change the `hpc_run` part of `pipeline_config.yaml` |
| **A trained ilastik classifier** | It is not in the repository. Ask for ours, or train one: [ilastik_training_protocol.md](ilastik_training_protocol.md) |
| **Memory and time** | With S2, Stages 3 to 5 took 24 minutes for a typical recording and at most 1.9 hours and 56 GB. The planned requests cover that |

## 2. Install it

From `dev.sciclone.wm.edu`, never from a login node:

```bash
module load slurm/bora
source scripts/mito_env.bash        # storage folders. Set MITO_DATA_ROOT first to use others
srun -p batch -N1 -c4 --mem=16G -t 01:00:00 bash scripts/setup_hpc_env.bash
```

This installs Python, ilastik and the reader for SlideBook files once, into your own storage. On a lab PC with Windows, use `scripts/setup_lab_windows.ps1` ([windows_lab_extraction_guide.md](windows_lab_extraction_guide.md)).

## 3. First try with example data

`EXAMPLE_COPY_test_data` in the project's storage holds one microscope file with three recordings, the commands and the expected results. It takes about an hour, mostly waiting. **Start here:** if your numbers match, the installation works. The example belongs to the lab and is not public.

## 4. A whole run

**Every command only prints what it would do, until you add `--execute`.** Look at the print first.

```bash
module load slurm/bora
source scripts/mito_env.bash
RUN="--run-id my_run"

bash scripts/submit_run.bash scan      $RUN --source-dir SLD_FOLDER --plasmid-csv PLASMIDS.csv
bash scripts/submit_run.bash extract   $RUN
bash scripts/submit_run.bash canary    $RUN
bash scripts/submit_run.bash stage3    $RUN
bash scripts/submit_run.bash stage45   $RUN
bash scripts/submit_run.bash aggregate $RUN
```

| Phase | What happens | Before you go on |
|---|---|---|
| `scan` | Lists every recording in the files, and picks those that show mitochondria by their names | Look at the list, above all at the names marked `REVIEW` |
| `extract` | Saves the recordings as OME-TIFF, with checksums | Wait until it is complete |
| `canary` | Prepares about ten recordings of all sizes, to measure memory and time | Wait until it is complete |
| `stage3` | Undoes drift, finds the cell, cleans the image | |
| `stage45` | Finds, follows and measures the mitochondria | Needs the classifier |
| `aggregate` | Puts everything into common tables | |

- **How far is it?** `bash scripts/submit_run.bash status $RUN --execute`
- **Some jobs failed?** `bash scripts/submit_run.bash retry $RUN --phase stage3` sends them again with more memory and time.
- **Run it again?** Only what changed is done again: recording, settings, code or classifier.
- **Details of every phase,** transferring files, and the resources: [full_run_playbook.md](full_run_playbook.md). Choosing recordings by name: [construct_filter_guide.md](construct_filter_guide.md).

## 5. One recording only

Write its path into a text file, one recording per line, and send that:

```bash
sbatch --array=1-1 --cpus-per-task=4 --mem=48G --time=04:00:00 \
    scripts/run_pipeline.bash pipeline_config.yaml LIST.txt
```

`--stages 4,5` runs only these stages. `--force` runs them even if nothing changed.

## 6. S0 or S2: how the mitochondria are found

| | **S0** (default) | **S2** |
|---|---|---|
| Idea | A trained classifier (ilastik) marks the mitochondria. Those that touch are split | Topology: peaks that stand out more than noise does. ilastik only has one of four votes in the outline |
| Good at | Outlines and volumes in typical recordings | Finding mitochondria in dim recordings |
| Weak at | Dim recordings: many small pieces that are not mitochondria | Outlines: bright mitochondria come out too small, dim ones too large |

**Which one?** Use S0, unless a recording is dim. A sign for that: the brightness ratio is **below about 45** (column `estimated_snr` in `qc_dashboard.csv`: the brightest spots divided by the typical brightness, after haze is removed; despite its name not a signal-to-noise ratio), or S0 finds hundreds of tiny objects. The value 45 was read off our own recordings and has not been tested on others.

**Switch to S2** with a copy of `pipeline_config.yaml` that ends with:

```yaml
overrides:
  stage4_segment:
    METHOD: S2
```

- Use separate output folders for the two methods. Files and columns have the same names.
- **Never mix the two methods in one comparison.** They give different counts and sizes for the same cell.

S2 can also run by itself. It then only counts and locates mitochondria, and draws no whole outlines:

```bash
# LIST.tsv: one recording per line, with label, image and pipeline folder, separated by tabs
sbatch -A ACCOUNT -o LOGS/%A_%a.out --array=1-10 tda/slurm/per_recording.sbatch count_objects LIST.tsv --out RESULTS
```

How it works and how it was tested: [topology_report.md](../topology_report.md).

## 7. Change a setting

Every script has its settings at the top, with units and what a larger or smaller value does. To change one for a single run, name the script and the setting in a copy of `pipeline_config.yaml` and pass it with `--config`:

```yaml
overrides:
  stage4_segment:
    FOREGROUND_PROBABILITY: 0.6
```

The settings used are saved with every recording, in `*_provenance.json`.

## 8. What you get

**For each recording** (in the output folder):

| File | What is in it |
|---|---|
| `*_spots.csv` | Every mitochondrion in every frame: place, volume, brightness, track |
| `*_snt_mitolandscape_tracks.csv` | The same, with length, part of the cell and distance from the cell body |
| `*_tracks.csv`, `*_edges.csv` | One line per track, and one per step from frame to frame |
| `*_process_0.5um_profile.csv` | Amount of mitochondria along the cell, in steps of 0.5 µm |
| `*_cell_mask.tif`, `*_drift_shifts.csv` | The outline of the cell, and how far the image moved |
| `*_provenance.json` | Settings, quality checks and versions |
| `*_mito_labels.tif` | The outlines as an image (large, stays in the scratch folder) |

**For the whole run** (`results/`): `all_*.csv` hold the tables of all recordings, `qc_dashboard.csv` the quality checks, and `failures.csv` what did not finish and why.

**Summaries and figures,** one value per recording:

```bash
python scripts/describe_run.py --results RUN/results --out-dir DIR
python scripts/plot_time_series.py --results RUN/results --work-root WORK --number NUMBER --out-dir DIR
```

`describe_run.py` needs `config/movie_conditions.csv`, where you say what each recording shows: a whole cell, a part of one, or several. The columns are explained at the top of the script. For example, with two made-up recordings of one cell:

```csv
number,movie_id,group,construct,name_code,day,outline,cell_body,same_cell,copy_of,main_set,note,evidence
1,cell_a_first,control,mls-EGFP,,1,whole_cell,right,cell_a,,,,
2,cell_a_later,control,mls-EGFP,,1,whole_cell,too big,cell_a,,,also green,
```

## 9. Check a run

**Look at every recording once. No number replaces this.**

```bash
python scripts/check_pictures.py --run-dir RUN --work-root WORK --out-dir DIR
```

Open `START_HERE.md` in that folder. It shows the outlines and tracks of every recording. Write your verdicts into `visual_check.csv`, save it as `RUN/manual_review.csv`, and run `aggregate` again. Recordings to leave out go into `RUN/movie_exclusions.csv`.

For the quality numbers of one recording, on a compute node: `python scripts/quality_report.py --work-dir WORK/FOLDER/RECORDING --movie-id RECORDING`.

## 10. Before you trust a number

- **What does the outline hold?** Often not one whole cell. Use counts and total volume per cell only for whole cells.
- **Did the cell leave the image?** If `min_mask_in_view` is below 0.9, counts and volumes are too low.
- **Did the alignment fail?** Use movement only from recordings with `alignment_jumps` = 0. If a count drops suddenly and stays low, leave out the frames after the drop.
- **Movement is uncertain in both directions.** Part of it is jitter of the image, but fast mitochondria get lost when pictures are far apart. Compare movement only between recordings with a similar time between frames.
- **Volume is visible volume.** The microscope blurs small things, so they look larger. Good for comparing, not as a true size.
- **Image quality changes the results.** A sharpened copy of a recording gave very different counts and sizes than its original. Compare only recordings with similar settings.
- **Fading can look like loss.** With S2, the count falls when a recording fades.
- **Splits and merges** (fission and fusion) are not measured. In these recordings they can't be told apart reliably, not even by eye.

## 11. Common problems

| You see | It means | Do this |
|---|---|---|
| Exit code 3 | Stage 3 found no signal from mitochondria | Nothing: this is a result. Check that the right channel was read |
| Exit code 5 | The classifier takes more than half of the cell for mitochondria | Train it again with more background examples |
| Job ended with `OUT_OF_MEMORY` or `TIMEOUT` | The recording needs more than planned | `submit_run.bash retry` |
| Hundreds of tiny objects | A dim or hazy recording | Try S2 (section 6), or leave it out |
| `No valid ilastik project` | The classifier is missing or damaged | Put it into the models folder of your installation |
| "made with S2, not S0" | A comparison needs a run with the other method | Use the folder of an S0 run |

## 12. The scripts

**In `scripts/`, in the order of the pipeline:**

| Step | What it does | Script |
|---|---|---|
| Choose files | Decides from file names which recordings show mitochondria | `classify_construct.py` |
| Extract | Lists all SlideBook files, finds the 3D time-lapses and saves them | `collect_recordings.py`, `slidebook.py`, `merge_shards.py` |
| 3. Prepare | Undoes drift, finds the cell, checks the signal, removes haze, evens out depth and bleaching | `stage3_preprocess.py`, `align_frames.py`, `cell_mask.py` |
| 4. Find | Marks the mitochondria and splits those that touch | `stage4_segment.py`, `split_touching.py`; S2 is in `tda/` |
| 5A. Follow | Links mitochondria from frame to frame and closes short gaps | `stage5a_track.py` |
| 5B. Measure | Place along the cell, shape, profiles | `stage5b_profile.py` |
| Combine | Common tables, list of failures, quality overview | `aggregate.py` |
| Describe | One value per recording and measure, summaries, figures | `describe_run.py`, `plot_time_series.py`, `drawing.py` |

**They are run and checked by:**

| Script | What it does |
|---|---|
| `submit_run.bash`, `plan_run.py` | Send a whole run to Slurm, with the right memory and time |
| `run_pipeline.bash`, `fingerprints.py` | Run Stages 3 to 5 on one recording and skip what is up to date |
| `settings.py`, `mito_env.bash`, `tiff_io.py` | Folders, settings, reading and writing images |
| `quality_report.py`, `check_pictures.py` | Quality numbers of one recording; pictures and form for checking a run |
| `make_training_sample.py`, `check_ilastik_project.py` | Cut out training images; check a classifier before use |
| `readme_graphics.py` | The pictures of the README |

**In `tda/`, the topology method S2 and its tests:**

| Script | What it does |
|---|---|
| `s2.py`, `merge_tree.py` | The method, with its settings at the top |
| `outlines.py`, `s2_recording.py` | Whole outlines, and S2 for a whole recording, as Stage 4 uses it |
| `count_objects.py`, `recording.py`, `matching.py` | Count and locate the mitochondria of a recording; how often they are found again in the next frame |
| `report.py`, `pictures.py` | Tables and figures; S0 and S2 side by side, also blinded |
| `benchmark.py` | Made-up recordings with known mitochondria, and the score of both methods |
| `compare_outlines.py`, `outline_pictures.py`, `outline_charts.py` | How the outline of S2 was chosen |
| `mask_pieces.py` | Pictures for choosing which pieces of a cell mask belong together |

## 13. Working on the code

- **Tests:** `python -m unittest discover -s tests`, on a compute node after `source tda/slurm/activate_tda.sh`.
- **Recordings never go into git,** nor the classifier, tables of results or names of recordings. `.gitignore` stops images and data, except the four pictures of the README.
- **Jobs** go through Slurm, at most 180 cores at once.
- **Two tables are filled in by you:** `config/movie_conditions.csv` (what each recording shows, see [section 8](#8-what-you-get)) and `config/cell_mask_choices.csv` (channels and mask pieces chosen by eye). In the public repository they hold only their header line.
