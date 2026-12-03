# Frozen Ouro TRACE reference

Ouro-1.4B BF16 at four fixed recurrence depths. Depths 4 and 8 use the complete 7,794-example official test suite. The same 1,817-example panel is available at all four depths.

| Depth | Full macro score | Panel macro score | Scored examples | Evaluation time (min) |
| --- | ---: | ---: | ---: | ---: |
| 2 | — | 9.3247 | 1,817 | 5.6 |
| 4 | 9.8873 | 9.8382 | 7,794 | 39.0 |
| 6 | — | 9.8556 | 1,817 | 34.9 |
| 8 | 9.8679 | 9.8412 | 7,794 | 146.6 |

| Task | Full test rows | Depth 4 | Depth 8 |
| --- | ---: | ---: | ---: |
| C-STANCE | 2,000 | 0.00 | 0.00 |
| FOMC | 496 | 0.00 | 0.00 |
| MeetingBank | 692 | 19.21 | 19.92 |
| Py150 | 2,000 | 21.93 | 21.14 |
| ScienceQA | 2,000 | 0.00 | 0.00 |
| NumGLUE-cm | 81 | 0.00 | 0.00 |
| NumGLUE-ds | 325 | 0.00 | 0.00 |
| 20Minuten | 200 | 37.96 | 37.88 |

All task scores are on a 0–100 scale. Each task uses its own TRACE metric. The macro score gives equal weight to the eight tasks. The four source shards and ordered record hashes were checked against the seed 11 manifest. Both ongoing task orders use these same frozen scores.
