# Mitochondria topology

Can the mathematics of shape find mitochondria better than a trained classifier? This project tests **topological data analysis (TDA)** on 3D time-lapse recordings of living brain cells in albino *Xenopus laevis* tadpoles, in collaboration with the Bestman Lab at William & Mary.

> **An offshoot of [Mitochondria time-lapse analysis](https://github.com/JosephBusbin/Mitochondria_Timelapse_Analysis).** That project sorted a 3 TB archive of 545 microscope files, built the pipeline and processed 97 recordings. This one starts from its pipeline and recordings, adds a topological method for finding the mitochondria, and compares the two.

## Atlas

| | |
|---|---|
| **On this page** | [Synopsis](#brief-synopsis) · [Background](#background) · [How the pipeline works](#how-the-pipeline-works) · [See it work](#see-it-work) · [What is topology?](#what-is-topology-doing-here) · [What we tried](#what-we-tried) · [S0 or S2?](#s0-or-s2) · [Results in short](#results-in-short) · [Tools](#tools-we-used) · [Use it](#use-it) · [Limits](#what-the-results-do-not-tell) |
| **In this project** | [Results in detail](RESULTS.md) · [Guide: running the pipeline](docs/manuals/using_the_pipeline.md) · [The topology method, and how it was tested](docs/topology_report.md) · [Bibliography](docs/BIBLIOGRAPHY.md) · [Changelog](CHANGELOG.md) |
| **The original project** | [Overview](https://github.com/JosephBusbin/Mitochondria_Timelapse_Analysis) · [Its results](https://github.com/JosephBusbin/Mitochondria_Timelapse_Analysis#results-so-far) · [Its pipeline, step by step](https://github.com/JosephBusbin/Mitochondria_Timelapse_Analysis#pipeline-at-a-glance) · [How it was made](https://github.com/JosephBusbin/Mitochondria_Timelapse_Analysis#how-this-was-made) |

## Brief synopsis
- **The question:** mitochondria power our cells. How many does a developing brain cell hold, where do they sit, and how do they move?
- **The problem:** the answer is hidden in 3D movies that are too many and too crowded to measure by hand.
- **What we built:** a pipeline that turns each movie into tables: every mitochondrion, its size, its place and its path.
- **What we tested:** whether **topology**, the mathematics of shape, finds mitochondria better than a trained classifier.
- **What we found:**
  - **Topology copes better with noise.** In made-up movies, 89% of what it marks is real, against 57% for the classifier. In dim, noisy recordings, 93% of its objects are still there one frame earlier and later, against 50%.
  - **The classifier draws better outlines** in typical recordings, so sizes and volumes are more reliable.
  - **So the classifier is our standard,** and topology is the option for dim, noisy recordings.

---

## Background

**The data.** Radial glia are the neural progenitor cells of the developing brain: long, thin cells with a cell body, a process that spans the tissue, and an endfoot at its far end. In living albino *Xenopus laevis* tadpoles, their mitochondria are labeled with a green fluorescent protein (mls-EGFP) and recorded on a spinning-disk confocal microscope as 4D time-lapses: a 3D stack, typically every 5 to 30 seconds, for a few to tens of minutes.

**Why this is hard.** Imaging deep into tissue adds noise, the cells are alive and moving, the glow fades, mitochondria touch each other, and each session produces a large amount of data.

**The questions.** The pipeline turns each recording into measurements of single mitochondria over time:

- **Amount and shape:** how many mitochondria a cell holds, and how large and elongated they are.
- **Position:** where they sit along the cell, and how far they are from the cell body.
- **Movement:** how far they move, what fraction moves, and whether they move toward or away from the cell body.
- **Method, new in this project:** whether topology finds them more reliably than the classifier of the original pipeline.

## How the pipeline works

```mermaid
flowchart LR
    A["Microscope<br/>files"] --> B["Prepare<br/>undo drift, find the cell,<br/>remove haze"]
    B --> C{"Find<br/>mitochondria"}
    C -->|"default"| D["S0<br/>trained classifier"]
    C -->|"dim recordings"| E["S2<br/>topology"]
    D --> F["Follow<br/>from frame to frame"]
    E --> F
    F --> G["Measure<br/>size, place, movement"]
    G --> H["Tables<br/>and figures"]
```

The same moment of one recording after each step:

![Six pictures of one cell: the original recording, the outline of the cell, the cleaned image, the mitochondria found, their tracks, and their distance from the cell body](docs/images/pipeline_graphic.png)

## See it work

![A short loop. Left: a small part of the recording. Right: the same with every mitochondrion outlined and its path drawn](docs/images/example_tracking.gif)

*Left: the recording. Right: what the pipeline finds. A mitochondrion keeps its color as long as it is followed, and the line behind it shows where it came from. Average of five slices, slightly smoothed for this picture. Small jumps and changes of color are expected: where it is crowded, a mitochondrion can be lost for a moment and gets a new color.*

## What is topology doing here?
**Topological data analysis (TDA)** describes the shape of data. We use one idea from it, called **persistence**:

1. Picture the image as a **landscape**: bright spots are mountains, dark areas are valleys.
2. Flood it, then let the **water sink slowly**. Peaks appear as islands, one after the other, and grow together.
3. A real mitochondrion is an island that **stands alone for a long time**. Noise makes small islands that merge at once.

So we don't ask "is this spot bright?" but "**does it stand out from its surroundings more than noise does?**"

![Left: a landscape with three high peaks and many small ones. Right: a bar for each peak, long for the real ones and short for noise](docs/images/tda_landscape.png)

**Where topology is in the code.** S2 is not topology from start to end. Each step has its own kind of method:

- **Clean the image: morphology.** An *opening* (`grey_opening`) estimates the haze, which is then subtracted.
- **Find the peaks: topology.** `find_peaks` lets the water sink and returns every peak with its persistence. It is our own code, without a TDA library.
- **Keep the real ones: statistics.** `lowest_height` compares each persistence with what noise alone reaches in the same recording.
- **Draw the outlines: morphology.** A `watershed` grows each peak, and four ways of drawing its edge vote.

**The difference to S0:** S0 asks a trained classifier which pixels look like mitochondria, and splits that area by its *shape*. S2 looks for peaks in the *brightness* itself and lets the noise decide what counts.

**[S0 and S2 side by side, call by call](docs/topology_report.md#step-by-step-the-calls-of-s0-and-s2)**

New to this? Read [An Introduction to Topological Data Analysis](https://doi.org/10.3389/frai.2021.667963) (free article) or the short overview of [persistent homology](https://en.wikipedia.org/wiki/Persistent_homology).

## What we tried

| Idea | What happened | Kept? |
|---|---|---|
| **S0:** trained classifier, touching objects split | Best outlines in typical recordings | **Yes, default** |
| **S2:** topology | Finds more of the right objects in test movies, best use: dim recordings | **Yes, as an option** |
| Simple brightness limit | Few false objects, but misses about half | No |
| Counting splits and merges | Found only about a quarter of them, even in test movies | No |
| Removing even more haze, to see splits and merges | No better than S2's own opening | No |
| MitoTNT, an existing tracker | Lost most links in images like ours | No |

## S0 or S2?

![Bars for S0 and S2. Score in test movies: 0.52 and 0.72. In dim test movies: 0.29 and 0.55. Brightness of the area only one method marks: 66% and 30%](docs/images/baseline_and_tda.png)

- **Typical recording: S0.** Its outlines follow the mitochondria, so sizes and volumes make sense.
- **Dim recording: S2.** Here S0 breaks the image into many small pieces that are not mitochondria. Rule of thumb: the brightest spots are less than about 45 times as bright as the typical signal.
- **Don't mix them in one comparison.** The two methods give different counts and sizes. [How to switch](docs/manuals/using_the_pipeline.md#6-s0-or-s2-how-the-mitochondria-are-found)

## Results in short
Typical values from 47 good recordings, measured with S0:

| | Typical value |
|---|---|
| Mitochondria in a whole cell, at one time | about **90** |
| Their total volume | about **180 µm³** |
| Length of one | about **1.7 µm** |
| Movement in one minute | about **0.3 µm**, less than its own length, in no preferred direction |

**Compared with published studies** of other brain cells, the length is within the usual range, and there too most mitochondria stay in place. Our volumes are larger, as expected from the blur of a light microscope.

The full story, with the comparisons and their limits: **[RESULTS.md](RESULTS.md)**.

## Tools we used

| Tool | What it does for us | Learn more |
|---|---|---|
| ilastik | Learns from examples which pixels are mitochondria | [Pixel classification](https://www.ilastik.org/documentation/pixelclassification/pixelclassification) |
| Bio-Formats | Reads the microscope's files | [Documentation](https://bio-formats.readthedocs.io/) |
| scikit-image | Splits touching mitochondria | [Watershed example](https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_watershed.html) |
| OpenCV | Measures the drift, cleans images | [Documentation](https://docs.opencv.org/4.x/) |
| SciPy, NumPy, pandas | Calculations, matching from frame to frame, tables | [SciPy](https://docs.scipy.org/doc/scipy/), [NumPy](https://numpy.org/doc/stable/), [pandas](https://pandas.pydata.org/docs/) |
| scikit-fmm | Distance along the bent cell | [Documentation](https://scikit-fmm.readthedocs.io/) |
| Numba | Makes our topology code fast | [Documentation](https://numba.readthedocs.io/) |
| Slurm | Runs hundreds of jobs on the cluster | [Documentation](https://slurm.schedmd.com/documentation.html) |

**Ideas we built on:** [MitoLandscape](https://doi.org/10.3389/fcell.2025.1668779) for places along the cell, [TrackMate](https://imagej.net/plugins/trackmate/) for following objects. **Tested, not used:** [MitoTNT](https://github.com/pylattice/mitoTNT). All sources: [bibliography](docs/BIBLIOGRAPHY.md).

## Use it
You need a cluster with Slurm and a trained classifier. This is a whole run. Each line only prints its plan until you add `--execute`:

```bash
source scripts/mito_env.bash
bash scripts/submit_run.bash scan      --run-id my_run --source-dir FOLDER --plasmid-csv LIST.csv   # find recordings
bash scripts/submit_run.bash extract   --run-id my_run                                              # save them as images
bash scripts/submit_run.bash canary    --run-id my_run                                              # try about ten
bash scripts/submit_run.bash stage3    --run-id my_run                                              # prepare all
bash scripts/submit_run.bash stage45   --run-id my_run                                              # find, follow, measure
bash scripts/submit_run.bash aggregate --run-id my_run                                              # make the tables
```

**[The full guide](docs/manuals/using_the_pipeline.md)** covers installing, a first try, choosing the method, changing settings, reading the tables and common problems.

## What the results do not tell
- **Movement is uncertain in both directions.** The image trembles a little, which adds movement. Fast mitochondria get lost when pictures are far apart, which hides it.
- **Sizes are visible sizes.** The microscope blurs small things, so they look larger.
- **Splits and merges are not measured.** In these movies not even a person can tell them apart reliably.
- **These recordings describe themselves.** Several may come from the same animal, so they don't support tests between groups.

## Where to find more

| | |
|---|---|
| [RESULTS.md](RESULTS.md) | What we found, and how the methods compare |
| [docs/manuals/](docs/manuals/) | Guides: running the pipeline, training the classifier, preparing files |
| [docs/topology_report.md](docs/topology_report.md) | The topology method call by call, and how it was tested |
| [CHANGELOG.md](CHANGELOG.md) | What changed, and why |

The recordings and the trained classifier are unpublished lab data and are not in this repository.

## Acknowledgments
Special thanks go to:

- Professor Bestman, for sourcing the data, patient explanation, and phenomenal support throughout the project.
- William & Mary High Performance Computing support, for their help with the cluster.

The authors acknowledge William & Mary Research Computing for providing computational resources and/or technical support that have contributed to the results reported within this paper. URL: https://www.wm.edu/it/rc

## License
The code and documentation are [MIT licensed](LICENSE). The microscope images and the results come from the Bestman Lab at William & Mary. They are shown with permission and are not covered by this license.
