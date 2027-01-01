# Results
*2027-01-01. For what the project is about, start with the [README](README.md).*

**S0** is the baseline: a trained classifier (ilastik) marks the mitochondria, and touching ones are split. **S2** is our topology method. All numbers are medians over recordings or cells, not values of single ones.

## Main claims
- **The baseline makes the final results.** In typical recordings its outlines follow the mitochondria better than those of topology.
- **Topology finds more of the right objects** when the answer is known: score 0.72 against 0.52 in made-up recordings.
- **Topology copes better with noise,** so it is the better choice in dim recordings: 0.55 against 0.29 in dim made-up ones. In dim real ones, 93% of its objects are still there one frame earlier and later, against 50%.
- **A whole cell shows about 90 mitochondria** at a time, with a total volume of about 180 µm³.
- **They hardly move:** about 0.3 µm in a minute, with no preferred direction.
- **Splits and merges can't be measured** in recordings like these.

## The final result
Measured with S0 in the **47 recordings** that were rated good by eye. A cell that was recorded several times counts once in the rows on whole cells.

| | Median | Middle half | Based on |
|---|---|---|---|
| Mitochondria per frame | 87 | 61 to 113 | 14 whole cells |
| Total volume, µm³ | 181 | 120 to 213 | 14 whole cells |
| Volume of one, µm³ | 0.84 | 0.68 to 1.21 | 47 recordings |
| Length of one, µm | 1.7 | 1.3 to 2.2 | 47 recordings |
| Moved in one minute, µm | 0.32 | 0.20 to 0.53 | 21 with steady alignment |
| Moving more than 1.2 µm in a minute | 10% | 6 to 18% | 21 with steady alignment |
| Distance from the cell body, µm | 6 | 0 to 33 | 13 whole cells |
| Inside the cell body | 33% | 20 to 43% | 13 whole cells |
| Moving steps that lead away from the cell body | 49% | 46 to 52% | 8 whole cells |

**What this means**
- **Number and total volume go together with the cell.** They differ about twofold between typical cells, so a single cell says little about all cells.
- **Most mitochondria stay where they are.** In a minute the typical one moves less than its own length. Part of even this small movement is jitter of the image.
- **The share that moves depends on the time between pictures.** With at most 16 s between them it is 18% (11 recordings), with longer gaps 7% (10 recordings): a fast mitochondrion is lost when it gets too far between two pictures. When we kept only about every 30th second of the fast recordings, their share fell from 18% to 9%. So the 10% above is a mix, and not a fixed property of the cells.
- **Movement has no direction.** Steps away from the cell body and toward it are equally frequent.
- **Every cell has its own pattern.** In some, more than half of the mitochondria sit in or right at the cell body. In others, half of them lie more than 30 µm away, along the long process.

**How stable are these numbers?** Seven of the 47 recordings are dim, and there S0 is weak. Without them the typical volume rises to 0.97 µm³, the length to 1.9 µm, and movement falls to 0.22 µm per minute. The numbers for whole cells stay the same, because none of the dim recordings is among them. So trust the counts per cell more than the exact size and speed.

- **Few cells:** with only 14 whole cells, the typical count could lie anywhere between about 60 and 110 (95% range).
- **Slice distance matters:** with 2 µm between slices, mitochondria measure shorter (1.2 µm) than with 1 µm (1.6 µm).
- **Four of the 47 cells partly leave the image** in some frames, so their counts are too low there. Without them movement falls to 0.23 µm per minute, and the other values hardly change.

## Compared with the baseline
We built S2 to replace S0. It won the test that has a known answer, but it did not win on real outlines.

![Bars for S0 and S2: score in made-up recordings, in dim ones, and brightness of the area that only one method marks](docs/images/baseline_and_tda.png)

**Where topology (S2) is better**
- **Made-up recordings:** score (F1) 0.72 against 0.52. It finds more of the mitochondria (63% against 55%), and more of what it finds is real (89% against 57%). These scores are for S2's first, tight outlines; with the whole outlines used now they change by less than 0.01.
- **Repeatability:** 77% of its objects are found again in the next frame, 71% of S0's. This shows that they are stable, not that they are mitochondria.
- **Dim recordings:** S0 breaks the darkest ones into hundreds of small pieces, S2 does not. Only half of S0's objects there are still in place one frame earlier and later, against 93% of S2's.

**Where the baseline (S0) is better**
- **Outlines:** the area that only S0 marks is about 2.5 times as bright as the area that only S2 marks, in all 47 recordings. S0 therefore follows the glow, while S2 cuts off the edges of bright mitochondria and lets dim ones spread.
- **Reason:** S2 ends each mitochondrion at a fixed share of its own peak. A better rule for the edge is the most promising next step for topology.

**The same recordings, measured with both**

| | Recordings | S0 | S2 | Same order? |
|---|---|---|---|---|
| Mitochondria per frame, whole cells | 16 | 92 | 136 | yes (0.86) |
| Total volume, µm³, whole cells | 16 | 183 | 240 | yes (0.87) |
| Distance from the cell body, µm | 13 | 6 | 12 | yes (0.96) |
| Moved in one minute, µm | 21 | 0.32 | 0.30 | yes (0.81) |
| Volume of one, µm³ | 47 | 0.84 | 1.69 | **no** (-0.24) |
| Length of one, µm | 47 | 1.7 | 2.2 | **no** (-0.15) |

*Same order: rank correlation. 1 = both methods sort the recordings alike, 0 = no relation. Cells recorded several times count several times here, so some medians differ from the first table.*

- **Safe with either method:** which cell has more mitochondria, more total volume, more movement, or mitochondria farther out.
- **Not safe:** which recording has the *larger* mitochondria. The two methods disagree, because S0 also reports many small pieces.

**Our choice:** S0 for the final results, S2 for dim recordings (brightness ratio below about 45: the brightest spots divided by the typical brightness, after haze is removed). [How to switch](docs/manuals/using_the_pipeline.md#6-s0-or-s2-how-the-mitochondria-are-found).

**How sure is this?** The choice rests on brightness and on looking at the outlines by eye, not on a blinded test. Brightness also favors S0 a little, because its classifier was trained on images like these. The limit of 45 was read off the same recordings and has not been tested on others.

## Compared with published values
**For orientation only.** We found no published numbers for these measures in radial glia of living tadpoles, so the studies below looked at other cells, animals and microscopes. A match does not prove our pipeline right, and a difference does not prove it wrong.

| | Our recordings | Published | Closeness |
|---|---|---|---|
| Length of one | 1.7 µm | 1.1 µm in ferret neurons [1]; 2.4 to 3.3 µm in rat neurons [2]; 3.6 µm in living mouse neurons, but 1.1 µm in the same type of branch after fixation [3] | within the range |
| Volume of one | 0.84 µm³ | 0.25 µm³ in ferret neurons [1]; 0.11 to 0.33 µm³ in rat neurons [2] | ours about 3 times larger or more |
| Share that moves | 10% move more than 1.2 µm in 1 minute | 13% move more than 2 µm in 15 minutes, astrocytes in rat brain slices [4]; about 10% move within 10 to 20 minutes, nerve fibers in living mice [5] | also a small minority |
| Direction | 49% of moving steps lead away from the cell body | 56% move away, astrocytes [4] | both near half |

- **Most mitochondria stay in place** in all of these studies. The shares can't be compared directly: ours covers a much shorter time, includes jitter of the image and depends on the time between pictures.
- **Our larger volume is expected.** Studies 1 and 2 used electron microscopes, which show the true edge. Our light microscope blurs it, and touching mitochondria can count as one.
- **The method matters as much as the cell.** In study 3 the same type of branch gave 3.6 or 1.1 µm, depending on how it was prepared and imaged.
- **Not found:** the number and total volume of mitochondria in a whole radial glia cell. The closest study, [MitoLandscape](https://doi.org/10.3389/fcell.2025.1668779), measures radial glia but shows these values only in its figures.

*Medians: ours and [1]. Means: [2], [3], [4].* Sources: [1] [Thomas 2023](https://doi.org/10.7554/eLife.89682), [2] [Wang 2026](https://doi.org/10.3389/fphys.2026.1735677), [3] [Virga 2024](https://doi.org/10.1038/s41467-024-46463-w), [4] [Jackson 2014](https://doi.org/10.1523/JNEUROSCI.3510-13.2014), [5] [Lewis 2016](https://doi.org/10.1016/j.cub.2016.07.064).

## Tests we ran

| Question | Result | Answer |
|---|---|---|
| Does topology find more in made-up recordings? | 0.72 against 0.52; a simple brightness limit reaches 0.60 | Yes |
| Also in real ones, judged blind? | No worse in 12 of 19; we had asked for 13 | Not shown |
| Whose outlines look best, judged blind? | S0 9, tight S2 5, whole S2 6, undecided 3 | No clear winner |
| Whose outlines follow the brightness? | S0 in 47 of 47 | S0 |
| Are the objects more than flicker of the camera? (still there one frame earlier and later) | 7 dim recordings: S0 50%, S2 93%. The other 40: S0 96%, S2 89% | S0 mostly, but not in dim recordings |
| Can we count splits and merges? | About a quarter found; 43% in perfectly clean images; we had asked for 60% | No |
| Does removing even more haze help S2 find splits and merges? | None of four ways was better than S2's own haze removal | No |
| Does the tracker MitoTNT work here? | 27% of the links found, half of them right | No |
| Does the default setting repeat the stored results? | 3 recordings run again: the same tracks, and all but 4 of about 12,000 objects | Yes |

Details, also of what failed: [topology report](docs/topology_report.md).

## Limits
- **Nobody knows the true number** in a real recording. Only made-up ones have a known answer.
- **Some objects are not mitochondria.** In made-up recordings 43% of S0's objects were false. An object that stays in place can still be haze.
- **Counts are too low** where it is crowded, because touching mitochondria can count as one.
- **Volume is visible volume,** with the blur of the microscope. Use it to compare, not as a true size.
- **Movement is uncertain in both directions.** The image trembles, which adds movement, and fast mitochondria get lost when pictures are far apart, which hides it.
- **Smaller weaknesses:** some mitochondria may still be split in two, repeated runs of the classifier differ in a few objects (4 of about 12,000), and the names apical, basal and endfoot in the tables are only rough guesses.
- **Left out:** five hazy recordings, one cell too dim for S0, and all recordings that were not rated good.
- **Recordings are not independent.** Several may come from one animal, so these numbers don't support tests between groups.
