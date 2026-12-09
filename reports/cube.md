# Benchmark audit

Share of tasks solved by policies that learn nothing:

| Benchmark | Do nothing | Random actions | Straight to the goal | Lookup (state) | Lookup (state, own episode hidden) | Best possible | Solution in training data | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| cube | 44.5% | 48.2% | 84.6% | 100.0% | 100.0% | 100.0% | 100.0% | solved at the start, floor, straight line, lookup, recorded solutions, tasks cut from training, number of tasks |
| cube-from-10 | 0.1% | 0.2% | 0.1% | 100.0% | 99.1% | 100.0% | 100.0% | solved at the start, lookup, recorded solutions, tasks cut from training, number of tasks |
| cube-50-100 | 28.1% | 31.7% | 69.4% | 100.0% | 94.6% | 100.0% | 100.0% | solved at the start, floor, straight line, lookup, recorded solutions, tasks cut from training, number of tasks |
| cube-75-150 | 39.7% | 40.7% | 80.7% | 100.0% | 97.1% | 100.0% | 100.0% | solved at the start, floor, straight line, lookup, recorded solutions, tasks cut from training, number of tasks |

How the 6 published model scores compare with them. Better and worse mean p < 0.05 in an exact test, after Holm's correction for 6 comparisons:

|  | Model better | Unclear | Model worse |
| --- | ---: | ---: | ---: |
| Against random actions | 3 | 3 | 0 |
| Against straight to the goal | 0 | 3 | 3 |
| Against lookup (state) | 0 | 0 | 6 |

## cube

20 runs of 50 tasks, budget of 50 steps, 10,000 training episodes (2,010,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 44.5% | 41.4 to 47.6 |
| Random actions | 48.2% | 45.1 to 51.3 |
| Straight to the goal | 84.6% | 82.2 to 86.7 |
| Lookup (state) | 100.0% | 99.6 to 100.0 |
| Lookup (state, own episode hidden) | 100.0% | 99.6 to 100.0 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | **flag** | 37.3% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 48.2%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 84.6%. At most the other 15.4% take planning. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode, 93.6% still have a recorded solution. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) |
| ---: | ---: |
| 10 | 64.5% |
| 30 | 74.8% |
| 100 | 90.9% |
| 300 | 98.1% |
| 1,000 | 99.4% |
| 10,000 | 100.0% |

Published model scores, on 50 tasks each:

| Model | Solved | Against random actions, 48.2% | Against straight to the goal, 84.6% | Against lookup (state), 100.0% |
| --- | ---: | --- | --- | --- |
| DINO-WM | 86% | +38 points, better (p < 0.001) | +1 points, unclear (p = 1) | -14 points, worse (p < 0.001) |
| GCBC | 84% | +36 points, better (p < 0.001) | -1 points, unclear (p = 1) | -16 points, worse (p < 0.001) |
| LeWM | 74% | +26 points, better (p = 0.0016) | -11 points, unclear (p = 0.21) | -26 points, worse (p < 0.001) |
| PLDM | 66% | +18 points, unclear (p = 0.059) | -19 points, worse (p = 0.0056) | -34 points, worse (p < 0.001) |
| GCIQL | 64% | +16 points, unclear (p = 0.061) | -21 points, worse (p = 0.0027) | -36 points, worse (p < 0.001) |
| GCIVL | 56% | +8 points, unclear (p = 0.31) | -29 points, worse (p < 0.001) | -44 points, worse (p < 0.001) |

## cube-from-10

20 runs of 50 tasks, budget of 50 steps, 10,000 training episodes (2,010,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.1% | 0.0 to 0.6 |
| Random actions | 0.2% | 0.1 to 0.7 |
| Straight to the goal | 0.1% | 0.0 to 0.6 |
| Lookup (state) | 100.0% | 99.6 to 100.0 |
| Lookup (state, own episode hidden) | 99.1% | 98.3 to 99.5 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | **flag** | 0.1% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 0.2%. Read scores from there, not 0. |
| Straight line | ok | Heading straight for the goal solves 0.1%. At most the other 99.9% take planning. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode, 100.0% still have a recorded solution. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) |
| ---: | ---: |
| 10 | 41.9% |
| 30 | 63.3% |
| 100 | 79.4% |
| 300 | 90.5% |
| 1,000 | 95.7% |
| 10,000 | 100.0% |

## cube-50-100

20 runs of 50 tasks, budget of 100 steps, 10,000 training episodes (2,010,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 28.1% | 25.4 to 31.0 |
| Random actions | 31.7% | 28.9 to 34.6 |
| Straight to the goal | 69.4% | 66.5 to 72.2 |
| Lookup (state) | 100.0% | 99.6 to 100.0 |
| Lookup (state, own episode hidden) | 94.6% | 93.0 to 95.8 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | **flag** | 18.2% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 31.7%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 69.4%. At most the other 30.6% take planning. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode, 85.5% still have a recorded solution. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) |
| ---: | ---: |
| 10 | 51.1% |
| 30 | 61.8% |
| 100 | 77.7% |
| 300 | 86.6% |
| 1,000 | 91.7% |
| 10,000 | 100.0% |

## cube-75-150

20 runs of 50 tasks, budget of 150 steps, 10,000 training episodes (2,010,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 39.7% | 36.7 to 42.8 |
| Random actions | 40.7% | 37.7 to 43.8 |
| Straight to the goal | 80.7% | 78.1 to 83.0 |
| Lookup (state) | 100.0% | 99.6 to 100.0 |
| Lookup (state, own episode hidden) | 97.1% | 95.9 to 98.0 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | **flag** | 35.9% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 40.7%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 80.7%. At most the other 19.3% take planning. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode, 88.4% still have a recorded solution. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) |
| ---: | ---: |
| 10 | 56.7% |
| 30 | 67.2% |
| 100 | 82.9% |
| 300 | 90.3% |
| 1,000 | 94.0% |
| 10,000 | 100.0% |
