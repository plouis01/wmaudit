# Benchmark audit

Share of tasks solved by policies that learn nothing:

| Benchmark | Do nothing | Random actions | Straight to the goal | Lookup (state) | Lookup (state, own episode and copies hidden) | Lookup with moved pieces (state) | Lookup with moved pieces (state, own episode and copies hidden) | Best possible | Solution in training data | Solution if pieces may be moved | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| pusht | 0.3% | 3.1% | 37.5% | 99.7% | 63.1% | 99.7% | 99.4% | 99.8% | 100.0% | 100.0% | solved at the start, lookup, recorded solutions, tasks cut from training, number of tasks |
| pusht-50-100 | 0.1% | 1.0% | 7.5% | 98.7% | 40.5% | 99.5% | 95.3% | 98.8% | 100.0% | 100.0% | solved at the start, lookup, recorded solutions, tasks cut from training, number of tasks |
| pusht-75-150 | 0.0% | 0.3% | 4.3% | 96.1% | 29.5% | 90.8% | 89.2% | 96.8% | 100.0% | 100.0% | lookup, recorded solutions, tasks cut from training, ceiling, number of tasks |

How the 7 published model scores compare with them. Better and worse mean p < 0.05 in an exact test, after Holm's correction for 7 comparisons:

|  | Model better | Unclear | Model worse |
| --- | ---: | ---: | ---: |
| Against random actions | 7 | 0 | 0 |
| Against straight to the goal | 5 | 1 | 1 |
| Against lookup (state) | 0 | 0 | 7 |
| Against lookup with moved pieces (state) | 0 | 0 | 7 |

## pusht

20 runs of 50 tasks, budget of 50 steps, 18,685 training episodes (2,336,736 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.3% | 0.1 to 0.9 |
| Random actions | 3.1% | 2.2 to 4.4 |
| Straight to the goal | 37.5% | 34.6 to 40.5 |
| Lookup (state) | 99.7% | 99.1 to 99.9 |
| Lookup (state, own episode and copies hidden) | 63.1% | 60.1 to 66.0 |
| Lookup with moved pieces (state) | 99.7% | 99.1 to 99.9 |
| Lookup with moved pieces (state, own episode and copies hidden) | 99.4% | 98.7 to 99.7 |
| Best possible | 99.8% | 99.3 to 99.9 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | **flag** | 0.3% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 3.1%. Read scores from there, not 0. |
| Straight line | ok | Heading straight for the goal solves 37.5%. At most the other 62.5% take planning. |
| Lookup | **flag** | Copying recorded actions solves 99.7% (state). Moving recorded pieces to where they are needed solves 99.7% (state). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks, and to at least 100.0% if a piece of it may be moved. |
| Symmetry (state) | ok | Of 998 recorded pieces that were moved to a start and tried, 99.1% went where they should. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode and its copies, 14.0% still have a recorded solution, and at least 96.9% if a piece may be moved. |
| Ceiling | ok | The best known policy solves 99.8%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) | Lookup with moved pieces (state) |
| ---: | ---: | ---: |
| 101 | 7.3% | 34.5% |
| 303 | 12.0% | 64.5% |
| 1,010 | 31.8% | 91.4% |
| 3,030 | 52.2% | 97.2% |
| 10,100 | 79.3% | 99.0% |
| 18,685 | 99.7% | 99.7% |

Published model scores, on 50 tasks each:

| Model | Solved | Against random actions, 3.1% | Against straight to the goal, 37.5% | Against lookup (state), 99.7% | Against lookup with moved pieces (state), 99.7% |
| --- | ---: | --- | --- | --- | --- |
| LeWM | 96% | +93 points, better (p < 0.001) | +58 points, better (p < 0.001) | -4 points, worse (p = 0.02) | -4 points, worse (p = 0.02) |
| DINO-WM + proprioception | 92% | +89 points, better (p < 0.001) | +55 points, better (p < 0.001) | -8 points, worse (p < 0.001) | -8 points, worse (p < 0.001) |
| PLDM | 78% | +75 points, better (p < 0.001) | +40 points, better (p < 0.001) | -22 points, worse (p < 0.001) | -22 points, worse (p < 0.001) |
| GCBC | 76% | +73 points, better (p < 0.001) | +38 points, better (p < 0.001) | -24 points, worse (p < 0.001) | -24 points, worse (p < 0.001) |
| DINO-WM | 74% | +71 points, better (p < 0.001) | +36 points, better (p < 0.001) | -26 points, worse (p < 0.001) | -26 points, worse (p < 0.001) |
| GCIVL | 34% | +31 points, better (p < 0.001) | -3 points, unclear (p = 0.66) | -66 points, worse (p < 0.001) | -66 points, worse (p < 0.001) |
| GCIQL | 20% | +17 points, better (p < 0.001) | -18 points, worse (p = 0.031) | -80 points, worse (p < 0.001) | -80 points, worse (p < 0.001) |

## pusht-50-100

20 runs of 50 tasks, budget of 100 steps, 18,685 training episodes (2,336,736 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.1% | 0.0 to 0.6 |
| Random actions | 1.0% | 0.5 to 1.8 |
| Straight to the goal | 7.5% | 6.0 to 9.3 |
| Lookup (state) | 98.7% | 97.8 to 99.2 |
| Lookup (state, own episode and copies hidden) | 40.5% | 37.5 to 43.6 |
| Lookup with moved pieces (state) | 99.5% | 98.8 to 99.8 |
| Lookup with moved pieces (state, own episode and copies hidden) | 95.3% | 93.8 to 96.4 |
| Best possible | 98.8% | 97.9 to 99.3 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | **flag** | 0.2% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 1.0%. Read scores from there, not 0. |
| Straight line | ok | Heading straight for the goal solves 7.5%. At most the other 92.5% take planning. |
| Lookup | **flag** | Copying recorded actions solves 98.7% (state). Moving recorded pieces to where they are needed solves 99.5% (state). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks, and to at least 100.0% if a piece of it may be moved. |
| Symmetry (state) | ok | Of 999 recorded pieces that were moved to a start and tried, 99.4% went where they should. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode and its copies, 5.0% still have a recorded solution, and at least 71.5% if a piece may be moved. |
| Ceiling | ok | The best known policy solves 98.8%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) | Lookup with moved pieces (state) |
| ---: | ---: | ---: |
| 101 | 3.9% | 15.9% |
| 303 | 6.3% | 33.1% |
| 1,010 | 17.8% | 70.6% |
| 3,030 | 33.4% | 85.5% |
| 10,100 | 69.4% | 95.9% |
| 18,685 | 98.7% | 99.5% |

## pusht-75-150

20 runs of 50 tasks, budget of 150 steps, 18,685 training episodes (2,336,736 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 0.3% | 0.1 to 0.9 |
| Straight to the goal | 4.3% | 3.2 to 5.7 |
| Lookup (state) | 96.1% | 94.7 to 97.1 |
| Lookup (state, own episode and copies hidden) | 29.5% | 26.8 to 32.4 |
| Lookup with moved pieces (state) | 90.8% | 88.8 to 92.4 |
| Lookup with moved pieces (state, own episode and copies hidden) | 89.2% | 87.1 to 91.0 |
| Best possible | 96.8% | 95.5 to 97.7 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 0.3%. Read scores from there, not 0. |
| Straight line | ok | Heading straight for the goal solves 4.3%. At most the other 95.7% take planning. |
| Lookup | **flag** | Copying recorded actions solves 96.1% (state). Moving recorded pieces to where they are needed solves 90.8% (state). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks, and to at least 100.0% if a piece of it may be moved. |
| Symmetry (state) | ok | Of 1,000 recorded pieces that were moved to a start and tried, 99.4% went where they should. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode and its copies, 1.5% still have a recorded solution, and at least 46.3% if a piece may be moved. |
| Ceiling | **flag** | The best known policy solves 96.8%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) | Lookup with moved pieces (state) |
| ---: | ---: | ---: |
| 101 | 2.4% | 9.9% |
| 303 | 3.6% | 20.8% |
| 1,010 | 11.0% | 54.1% |
| 3,030 | 25.8% | 70.6% |
| 10,100 | 59.2% | 86.7% |
| 18,685 | 96.1% | 90.8% |
