# Multi-Source ARC Evaluation Summary



## ARC evaluation (N = 400)

| Source | Answered | Right @1 | Precision | Unique @1 |
| --- | ---: | ---: | ---: | ---: |
| `modules` | 47 | **44** | 93.6% | 25 |
| `program` | 30 | **29** | 96.7% | 15 |
| `rules` | 61 | **37** | 60.7% | 17 |
| `llm` | 336 | **39** | 11.6% | 29 |
| **Oracle union** | 367 | **112** | 30.5% | — |

**Pairwise overlaps (right @1):** `modules` ∩ `program` = 10, `modules` ∩ `rules` = 13, `modules` ∩ `llm` = 6, `program` ∩ `rules` = 11, `program` ∩ `llm` = 3, `rules` ∩ `llm` = 6

| Rule cost cap | Strategy | Right @1 | Answered | Breakdown (`[right, answered]`) |
| --- | --- | ---: | ---: | --- |
| ≤ 2 | `cascade` | **98** | 365 | `modules`: 44/47, `program`: 18/19, `llm`: 30/291, `rules`: 6/8 |
| ≤ 2 | `agree` | **98** | 365 | `agree:modules`: 19/19, `modules`: 25/28, `agree:program`: 4/4, `program`: 14/15, `llm`: 28/289, `rules`: 5/7, `agree:rules`: 3/3 |
| ≤ 3 | `cascade` | **105** | 366 | `modules`: 44/47, `program`: 18/19, `llm`: 29/281, `rules`: 14/19 |
| ≤ 3 | `agree` | **105** | 366 | `agree:modules`: 19/19, `modules`: 25/28, `agree:program`: 4/4, `program`: 14/15, `llm`: 27/279, `rules`: 13/18, `agree:rules`: 3/3 |
| ≤ 4 | `cascade` | **105** | 366 | `modules`: 44/47, `program`: 18/19, `llm`: 27/276, `rules`: 16/24 |
| ≤ 4 | `agree` | **105** | 366 | `agree:modules`: 19/19, `modules`: 25/28, `agree:program`: 4/4, `program`: 14/15, `llm`: 25/274, `rules`: 15/23, `agree:rules`: 3/3 |
| ≤ 5 | `cascade` | **106** | 366 | `modules`: 44/47, `program`: 18/19, `rules`: 17/27, `llm`: 27/273 |
| ≤ 5 | `agree` | **106** | 366 | `agree:modules`: 19/19, `modules`: 25/28, `agree:program`: 4/4, `program`: 14/15, `rules`: 16/26, `llm`: 25/271, `agree:rules`: 3/3 |
| ∞ | `cascade` | **106** | 367 | `modules`: 44/47, `program`: 18/19, `rules`: 20/40, `llm`: 24/261 |
| ∞ | `agree` | **106** | 367 | `agree:modules`: 19/19, `modules`: 25/28, `agree:program`: 4/4, `program`: 14/15, `rules`: 17/37, `agree:rules`: 3/3, `llm`: 24/261 |

## ARC2 evaluation (N = 120)

| Source | Answered | Right @1 | Precision | Unique @1 |
| --- | ---: | ---: | ---: | ---: |
| `modules` | 2 | **2** | 100.0% | 2 |
| `program` | 0 | **0** | — | 0 |
| `rules` | 2 | **0** | 0.0% | 0 |
| `llm` | 0 | **0** | — | 0 |
| **Oracle union** | 4 | **2** | 50.0% | — |

| Rule cost cap | Strategy | Right @1 | Answered | Breakdown (`[right, answered]`) |
| --- | --- | ---: | ---: | --- |
| ≤ 2 | `cascade` | **2** | 2 | `modules`: 2/2 |
| ≤ 2 | `agree` | **2** | 2 | `modules`: 2/2 |
| ≤ 3 | `cascade` | **2** | 2 | `modules`: 2/2 |
| ≤ 3 | `agree` | **2** | 2 | `modules`: 2/2 |
| ≤ 4 | `cascade` | **2** | 2 | `modules`: 2/2 |
| ≤ 4 | `agree` | **2** | 2 | `modules`: 2/2 |
| ≤ 5 | `cascade` | **2** | 2 | `modules`: 2/2 |
| ≤ 5 | `agree` | **2** | 2 | `modules`: 2/2 |
| ∞ | `cascade` | **2** | 4 | `modules`: 2/2, `rules`: 0/2 |
| ∞ | `agree` | **2** | 4 | `modules`: 2/2, `rules`: 0/2 |
