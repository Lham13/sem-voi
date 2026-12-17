# SEM-VOI
**When is a second microscope image worth its cost?**

A Microscopy Hackathon 3 experiment in cost-aware measurement of eutectic carbide area fraction. We start each region with low-dwell BSE. We estimate the reduction in absolute error from a second observation before buying it. Each additional view incurs its own dwell cost.

[Challenge and protocol](https://github.com/DL4EM/michack3-reliable-sem) · [Source dataset](https://doi.org/10.5281/zenodo.21931379)

## Experiment plan

- Hold out an entire specimen for evaluation. Cross-fit between the two other specimens to estimate errors and expected improvements.
- Compare taking no second view, always buying each available alternative, the training mean and random purchases with identical cost. Include a risk-based comparison.
- Primary rule: buy at most one extra view if predicted gain exceeds its price. Price is 1 percentage point per million dwell-microseconds × pixels. Explore 0, 0.5, 1, 2, 5 and 10 as sensitivities.
- Show full-coverage performance and optional abstention above 5 percentage points of predicted error. Count a wrong stop when an accepted absolute error exceeds 5 percentage points.
- Report coverage, error, both wrong-stop denominators and the cumulative proxy cost. No live microscope control or physical time claims.
