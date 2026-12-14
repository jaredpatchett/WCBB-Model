# WCBB model vs closing lines

Graded 2,387 D1 games with a closing spread (of 12,451).

| Season | Games | Model MAE | Market MAE | Blend weight | ATS edge>=3 | ROI | O/U edge>=3 | ROI |
|---|---|---|---|---|---|---|---|---|
| 2024-25 | 835 | 9.834 | 9.719 | 0.531 ± 0.138 | 106-84 | 0.0651 | 128-89 | 0.1261 |
| 2025-26 | 1187 | 9.978 | 9.847 | 0.147 ± 0.124 | 147-126 | 0.028 | 162-156 | -0.0274 |
| 2026-27 (out of sample) | 365 | 10.672 | 10.275 | 0.161 ± 0.159 | 86-66 | 0.0801 | 76-79 | -0.0639 |
| All | 2387 | 10.034 | 9.868 | 0.273 ± 0.079 | 339-276 | 0.0523 | 366-324 | 0.0126 |

## ATS by edge (all seasons)

| Min edge | Record | Win % | ROI |
|---|---|---|---|
| 0 | 1245-1130 | 52.4% | +0.1% |
| 1 | 848-741 | 53.4% | +1.9% |
| 2 | 551-463 | 54.3% | +3.7% |
| 3 | 339-276 | 55.1% | +5.2% |
| 4 | 201-167 | 54.6% | +4.3% |
| 5 | 128-102 | 55.6% | +6.2% |
| 7 | 44-46 | 48.9% | -6.7% |

## Totals by edge (all seasons)

| Min edge | Record | Win % | ROI |
|---|---|---|---|
| 0 | 1223-1149 | 51.6% | -1.6% |
| 1 | 879-796 | 52.5% | +0.2% |
| 2 | 599-531 | 53.0% | +1.2% |
| 3 | 366-324 | 53.0% | +1.3% |
| 4 | 225-194 | 53.7% | +2.5% |
| 5 | 136-115 | 54.2% | +3.4% |
| 7 | 52-42 | 55.3% | +5.6% |

Blend weight: share of the model's disagreement with the line that shows up in the final score. 0 = model adds nothing beyond the line; significantly > 0 = real edge.
Break-even at -110 is 52.4%.