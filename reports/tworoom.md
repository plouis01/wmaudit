# Benchmark audit

Share of tasks solved by policies that learn nothing:

| Benchmark | Do nothing | Random actions | Straight to the goal | Lookup (state) | Lookup (state, own episode hidden) | Lookup (pixels) | Lookup (pixels, own episode hidden) | Best possible | Solution in training data | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| tworoom | 10.1% | 24.6% | 92.2% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | solved at the start, floor, straight line, lookup, recorded solutions, tasks cut from training, number of tasks |
| tworoom-50-100 | 1.8% | 8.3% | 77.6% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | solved at the start, floor, straight line, lookup, recorded solutions, tasks cut from training, number of tasks |
| tworoom-75-150 | 0.7% | 4.1% | 63.7% | 99.9% | 99.9% | 100.0% | 100.0% | 100.0% | 100.0% | solved at the start, straight line, lookup, recorded solutions, tasks cut from training, number of tasks |

How the 7 published model scores compare with them. Better and worse mean p < 0.05 in an exact test, after Holm's correction for 7 comparisons:

|  | Model better | Unclear | Model worse |
| --- | ---: | ---: | ---: |
| Against random actions | 7 | 0 | 0 |
| Against straight to the goal | 0 | 7 | 0 |
| Against lookup (state) | 0 | 6 | 1 |
| Against lookup (pixels) | 0 | 6 | 1 |

## tworoom

20 runs of 50 tasks, budget of 50 steps, 10,000 training episodes (920,809 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 10.1% | 8.4 to 12.1 |
| Random actions | 24.6% | 22.0 to 27.4 |
| Straight to the goal | 92.2% | 90.4 to 93.7 |
| Lookup (state) | 100.0% | 99.6 to 100.0 |
| Lookup (state, own episode hidden) | 100.0% | 99.6 to 100.0 |
| Lookup (pixels) | 100.0% | 99.6 to 100.0 |
| Lookup (pixels, own episode hidden) | 100.0% | 99.6 to 100.0 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | **flag** | 10.1% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 24.6%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 92.2%. At most the other 7.8% take planning. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state), 100.0% (pixels). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode, 100.0% still have a recorded solution. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) | Lookup (pixels) |
| ---: | ---: | ---: |
| 10 | 93.9% | 76.6% |
| 30 | 99.7% | 93.5% |
| 100 | 99.9% | 98.8% |
| 300 | 100.0% | 99.9% |
| 1,000 | 100.0% | 100.0% |
| 10,000 | 100.0% | 100.0% |

Published model scores, on 50 tasks each:

| Model | Solved | Against random actions, 24.6% | Against straight to the goal, 92.2% | Against lookup (state), 100.0% | Against lookup (pixels), 100.0% |
| --- | ---: | --- | --- | --- | --- |
| DINO-WM | 100% | +75 points, better (p < 0.001) | +8 points, unclear (p = 0.32) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) |
| DINO-WM + proprioception | 100% | +75 points, better (p < 0.001) | +8 points, unclear (p = 0.32) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) |
| GCBC | 100% | +75 points, better (p < 0.001) | +8 points, unclear (p = 0.32) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) |
| GCIQL | 100% | +75 points, better (p < 0.001) | +8 points, unclear (p = 0.32) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) |
| GCIVL | 100% | +75 points, better (p < 0.001) | +8 points, unclear (p = 0.32) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) |
| PLDM | 98% | +73 points, better (p < 0.001) | +6 points, unclear (p = 0.34) | -2 points, unclear (p = 0.29) | -2 points, unclear (p = 0.29) |
| LeWM | 88% | +63 points, better (p < 0.001) | -4 points, unclear (p = 0.34) | -12 points, worse (p < 0.001) | -12 points, worse (p < 0.001) |

## tworoom-50-100

20 runs of 50 tasks, budget of 100 steps, 10,000 training episodes (920,809 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 1.8% | 1.1 to 2.8 |
| Random actions | 8.3% | 6.7 to 10.2 |
| Straight to the goal | 77.6% | 74.9 to 80.1 |
| Lookup (state) | 100.0% | 99.6 to 100.0 |
| Lookup (state, own episode hidden) | 100.0% | 99.6 to 100.0 |
| Lookup (pixels) | 100.0% | 99.6 to 100.0 |
| Lookup (pixels, own episode hidden) | 100.0% | 99.6 to 100.0 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | **flag** | 1.8% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 8.3%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 77.6%. At most the other 22.4% take planning. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state), 100.0% (pixels). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode, 100.0% still have a recorded solution. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) | Lookup (pixels) |
| ---: | ---: | ---: |
| 10 | 90.6% | 61.5% |
| 30 | 98.6% | 80.6% |
| 100 | 99.8% | 94.6% |
| 300 | 100.0% | 98.5% |
| 1,000 | 99.9% | 99.7% |
| 10,000 | 100.0% | 100.0% |

## tworoom-75-150

20 runs of 50 tasks, budget of 150 steps, 10,000 training episodes (920,809 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.7% | 0.3 to 1.4 |
| Random actions | 4.1% | 3.0 to 5.5 |
| Straight to the goal | 63.7% | 60.7 to 66.6 |
| Lookup (state) | 99.9% | 99.4 to 100.0 |
| Lookup (state, own episode hidden) | 99.9% | 99.4 to 100.0 |
| Lookup (pixels) | 100.0% | 99.6 to 100.0 |
| Lookup (pixels, own episode hidden) | 100.0% | 99.6 to 100.0 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | **flag** | 0.7% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 4.1%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 63.7%. At most the other 36.3% take planning. |
| Lookup | **flag** | Copying recorded actions solves 99.9% (state), 100.0% (pixels). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode, 100.0% still have a recorded solution. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) | Lookup (pixels) |
| ---: | ---: | ---: |
| 10 | 86.9% | 51.0% |
| 30 | 97.7% | 67.6% |
| 100 | 99.0% | 85.3% |
| 300 | 99.7% | 93.6% |
| 1,000 | 99.8% | 98.4% |
| 10,000 | 99.9% | 100.0% |
