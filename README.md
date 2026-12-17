# SEM-VOI · Is a second microscope image worth its cost?

[Open the notebook in Colab](https://colab.research.google.com/github/Lham13/sem-voi/blob/main/SEM_VOI.ipynb) · [Download the interactive report](https://raw.githubusercontent.com/Lham13/sem-voi/main/results/index.html) · [Decision traces](results/roi_results.csv) · [راهنمای فارسی](START_FA.md)

A [Microscopy Hackathon 3](https://github.com/DL4EM/michack3-reliable-sem) experiment in measuring eutectic carbide area fraction. Each region starts with a low-dwell BSE image. Before requesting another view we ask how many percentage points of error it is likely to save, and what that improvement would cost.

**Main finding.** On 12 regions from three specimens, the initial policy requested six additional views. Three reduced error and three increased it. A simpler fixed strategy, always acquiring low-dwell SE after BSE, had the lowest full-coverage mean error among the evaluated policies at default settings.

## Try it in a minute

- **Browser** · Save [results/index.html](results/index.html) and open it locally. It includes all the thumbnails and data. Switch models, change the price, and select a bar to inspect the measurement and its reference.
- **Colab** · Open [SEM_VOI.ipynb](https://colab.research.google.com/github/Lham13/sem-voi/blob/main/SEM_VOI.ipynb) and choose **Runtime → Run all**. Change `PRICE` and rerun. The compact snapshot is embedded.
- **VS Code** · Open the project folder and press **Cmd+Shift+B** on macOS or **Ctrl+Shift+B** on Windows/Linux. The default task runs the replay. No GPU, API key or extra packages are needed for the replay.

```bash
python3 run.py
python3 -m unittest
python3 run.py --price 5 --gate 5 --out results/alternative
```

Use Python 3.10 or later. The first command generates an interactive report, CSVs and a JSON summary. The optional static chart is rebuilt with `python3 plot.py` after installing the packages from `requirements.txt`.

## What happened?

Default price is 1 percentage point (pp) per million dwell proxy units. Full coverage means reporting all 12 estimates. Smaller mean absolute error (MAE) is better.

| Full-coverage policy | Extra views | Mean cost (M) | MAE (pp) | Within 5 pp |
|---|---:|---:|---:|---:|
| Training mean | 0 | 0.419 | 14.26 | 0/12 |
| Initial BSE only | 0 | 0.419 | 17.63 | 1/12 |
| Always add low SE | 12 | 0.839 | 8.85 | 4/12 |
| Always add high BSE | 12 | 10.905 | 13.39 | 3/12 |
| Always add high SE | 12 | 10.905 | 9.38 | 2/12 |
| Primary VOI | 6 | 0.629 | 16.96 | 1/12 |
| Exploratory training-prior VOI | 8 | 0.699 | 12.71 | 3/12 |

- **Matched comparison** · Primary VOI underperformed the random mean of 16.13 pp across four feasible plans. The exploratory variant improved on the random mean of 13.54 pp across 16 plans. It cost 16.7% less than always adding low SE, with 3.86 pp more error. The matched risk ranking tied both corresponding VOI results at this price.
- **Reliability** · With an optional gate that withholds estimates above 5 pp predicted error, both policies withheld all results at price 1. Their accepted MAE is undefined. The risk model is too conservative for useful reporting at this setting.
- **One success and one failure** · On Q980 9h AC Detail Nital the primary policy reduced error by 15.77 pp. On the same specimen's Detail Vilella it predicted an 18.03 pp gain, yet increased error by 13.05 pp. Comparing these two rows in the dashboard shows why uncertainty about the first image alone cannot establish the benefit of another one.

![Error versus cost and accepted coverage](results/tradeoff.png)

[Per-specimen scores](results/specimens.csv) · [Price sweep](results/sweep.csv) · [Summary and exact random ranges](results/summary.json)

### Independent check against the starter

We rebuilt the experiment from the Zenodo subset using the official data preparation script. All 48 central image crops and all 12 binary masks matched the preliminary inputs pixel for pixel. The replay produced the same acquisition decisions. Six unit tests cover the price rule, withheld test information, group splits, costs and comparator bounds.

We also ran the [official baseline script](https://github.com/DL4EM/michack3-reliable-sem/blob/main/scripts/run_baseline.py) with its default seed 17, 50% upgrade fraction and both threshold methods. The [starter controls](results/starter_controls.csv) give 15.67 pp MAE for Otsu on low BSE alone and 15.09 pp for its quality gate. These contextual checks use a different measurement model and budget. Our matched random comparisons above isolate the acquisition choice with the same measurement model.

## Method

1. **Measure.** For each view, encode smoothed intensity, local fine-scale roughness and local contrast in an 8 × 8 × 8 histogram. Learn the fraction of carbide pixels in each bin using only training specimens, with smoothing and shrinkage. Average the estimated pixel probabilities to predict area fraction. These soft estimates are trained separately for each detector and dwell.
2. **Estimate risk.** Hold out one specimen, including all its views. Cross-fit the measurement model between the other two specimens to get eight out-of-sample training examples. The primary policy weights these examples using a Gaussian kernel on standardized BSE fraction, average pixel ambiguity, contrast and residual variation. For each possible view it estimates expected absolute error on those same neighbors.
3. **Decide.** For each available second view compute `predicted BSE error − predicted new error − price × additional cost`. Buy the highest positive value or retain BSE. Only features of the initial view and acquisition costs enter this decision. A second measurement replaces the first. Its features can inform the final optional gate.
4. **Score.** Use test references after the decisions. The random benchmark averages every distinct permutation preserving the number of each view and total cost within each specimen. The risk control assigns the same purchases to the highest-risk regions where feasible. Conditional errors and wrong-stop rates average nonempty specimen folds. The output includes wrong stops per all regions, per accepted region and pooled counts. Paid abstentions retain their costs.

**Exploratory change.** After inspecting primary errors, we tried replacing only the initial risk estimate with the mean absolute distance between the BSE estimate and the eight training reference fractions. This penalizes unusual measurements and can also penalize genuinely unusual samples. Its apparent advantage needs fresh specimens for validation. The price sweep uses 0, 0.5, 1, 2, 5 and 10.

## Data and reproducibility

The [official starter](https://github.com/DL4EM/michack3-reliable-sem) defines the 48 acquisitions, 12 registered regions and three specimen folds. This repository includes derived image features, reference percentages, predictions and JPEG thumbnails. The replay uses the same 1024 × 1024 central crop per region. Cost in M equals the sum of dwell in seconds times crop pixels. Low dwell is 0.3 or 0.5 µs/pixel and high dwell is 10 µs/pixel. This is an offline cost proxy. The data do not establish physical scan time, dose or live control performance.

To rebuild from the official starter's processed data, follow its [data guide](https://github.com/DL4EM/michack3-reliable-sem/blob/main/data/README.md), then run from this repository:

```bash
python3 -m pip install -r requirements.txt
python3 prepare.py /path/to/michack3-reliable-sem/data/processed
python3 run.py
python3 plot.py
python3 -m unittest
```

HCCI dataset v1 by Björn-Ivo Bachmann, Marie Stiefel, Martin Müller and Frank Thomas Mücklich, [Zenodo 21931379](https://doi.org/10.5281/zenodo.21931379) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include subset selection, center crops, binary eutectic-carbide labels, downsampled previews and estimated fractions. The annotations are approximate. Only three specimens are available. The [SEM-STOP replay](https://aslan-ng.github.io/sem-when-to-stop/) inspired this experiment and provided low-dwell crops and reference overlays for preliminary checks. The measurements, acquisition policies and dashboard here were built for this project.
