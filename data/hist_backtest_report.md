# WCBB model vs closing lines

Graded 2,387 D1 games with a closing spread (of 12,451).

| Season | Games | Model MAE | Market MAE | Blend weight | ATS edge>=3 | ROI | O/U edge>=3 | ROI |
|---|---|---|---|---|---|---|---|---|
| 2024-25 | 835 | 9.808 | 9.719 | 0.518 ± 0.146 | 77-70 | 0.0 | 132-95 | 0.1101 |
| 2025-26 | 1187 | 10.08 | 9.847 | 0.065 ± 0.111 | 143-143 | -0.0455 | 171-156 | -0.0017 |
| 2026-27 (out of sample) | 365 | 10.849 | 10.275 | 0.036 ± 0.15 | 77-77 | -0.0455 | 72-72 | -0.0455 |
| All | 2387 | 10.102 | 9.868 | 0.174 ± 0.076 | 297-290 | -0.0341 | 375-323 | 0.0257 |

## ATS by edge (all seasons)

| Min edge | Record | Win % | ROI |
|---|---|---|---|
| 0 | 1250-1125 | 52.6% | +0.5% |
| 1 | 831-744 | 52.8% | +0.7% |
| 2 | 506-481 | 51.3% | -2.1% |
| 3 | 297-290 | 50.6% | -3.4% |
| 4 | 197-185 | 51.6% | -1.6% |
| 5 | 146-123 | 54.3% | +3.6% |
| 7 | 64-57 | 52.9% | +1.0% |

## Totals by edge (all seasons)

| Min edge | Record | Win % | ROI |
|---|---|---|---|
| 0 | 1233-1139 | 52.0% | -0.8% |
| 1 | 888-813 | 52.2% | -0.3% |
| 2 | 597-529 | 53.0% | +1.2% |
| 3 | 375-323 | 53.7% | +2.6% |
| 4 | 222-196 | 53.1% | +1.4% |
| 5 | 129-122 | 51.4% | -1.9% |
| 7 | 53-46 | 53.5% | +2.2% |

Blend weight: share of the model's disagreement with the line that shows up in the final score. 0 = model adds nothing beyond the line; significantly > 0 = real edge.
Break-even at -110 is 52.4%.