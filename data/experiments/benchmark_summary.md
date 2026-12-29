# Multi-Source ARC Evaluation Summary



## ARC evaluation (N = 400)

| Source | Answered | Right @1 | Precision | Unique @1 |
| --- | ---: | ---: | ---: | ---: |
| `modules` | 47 | **44** | 93.6% | 26 |
| `program` | 30 | **28** | 93.3% | 16 |
| `rules` | 61 | **37** | 60.7% | 17 |
| `llm` | 336 | **39** | 11.6% | 29 |
| **Oracle union** | 367 | **113** | 30.8% | — |

**Pairwise overlaps (right @1):** `modules` ∩ `program` = 8, `modules` ∩ `rules` = 13, `modules` ∩ `llm` = 6, `program` ∩ `rules` = 11, `program` ∩ `llm` = 2, `rules` ∩ `llm` = 6

| Rule cost cap | Strategy | Right @1 | Answered | Breakdown (`[right, answered]`) |
| --- | --- | ---: | ---: | --- |
| ≤ 2 | `cascade` | **99** | 365 | `modules`: 44/47, `program`: 19/21, `llm`: 30/289, `rules`: 6/8 |
| ≤ 2 | `agree` | **99** | 365 | `agree:modules`: 18/18, `modules`: 26/29, `agree:program`: 4/4, `program`: 15/17, `llm`: 28/287, `rules`: 5/7, `agree:rules`: 3/3 |
| ≤ 3 | `cascade` | **106** | 366 | `modules`: 44/47, `program`: 19/21, `llm`: 29/279, `rules`: 14/19 |
| ≤ 3 | `agree` | **106** | 366 | `agree:modules`: 18/18, `modules`: 26/29, `agree:program`: 4/4, `program`: 15/17, `llm`: 27/277, `rules`: 13/18, `agree:rules`: 3/3 |
| ≤ 4 | `cascade` | **106** | 366 | `modules`: 44/47, `program`: 19/21, `llm`: 27/274, `rules`: 16/24 |
| ≤ 4 | `agree` | **106** | 366 | `agree:modules`: 18/18, `modules`: 26/29, `agree:program`: 4/4, `program`: 15/17, `llm`: 25/272, `rules`: 15/23, `agree:rules`: 3/3 |
| ≤ 5 | `cascade` | **107** | 366 | `modules`: 44/47, `program`: 19/21, `rules`: 17/27, `llm`: 27/271 |
| ≤ 5 | `agree` | **107** | 366 | `agree:modules`: 18/18, `modules`: 26/29, `agree:program`: 4/4, `program`: 15/17, `rules`: 16/26, `llm`: 25/269, `agree:rules`: 3/3 |
| ∞ | `cascade` | **107** | 367 | `modules`: 44/47, `program`: 19/21, `rules`: 20/40, `llm`: 24/259 |
| ∞ | `agree` | **107** | 367 | `agree:modules`: 18/18, `modules`: 26/29, `agree:program`: 4/4, `program`: 15/17, `rules`: 17/37, `agree:rules`: 3/3, `llm`: 24/259 |

## ARC2 evaluation (N = 120)

| Source | Answered | Right @1 | Precision | Unique @1 |
| --- | ---: | ---: | ---: | ---: |
| `modules` | 2 | **2** | 100.0% | 2 |
| `program` | 1 | **0** | 0.0% | 0 |
| `rules` | 1 | **0** | 0.0% | 0 |
| `llm` | 0 | **0** | — | 0 |
| **Oracle union** | 3 | **2** | 66.7% | — |

| Rule cost cap | Strategy | Right @1 | Answered | Breakdown (`[right, answered]`) |
| --- | --- | ---: | ---: | --- |
| ≤ 2 | `cascade` | **2** | 3 | `modules`: 2/2, `program`: 0/1 |
| ≤ 2 | `agree` | **2** | 3 | `modules`: 2/2, `program`: 0/1 |
| ≤ 3 | `cascade` | **2** | 3 | `modules`: 2/2, `program`: 0/1 |
| ≤ 3 | `agree` | **2** | 3 | `modules`: 2/2, `program`: 0/1 |
| ≤ 4 | `cascade` | **2** | 3 | `modules`: 2/2, `program`: 0/1 |
| ≤ 4 | `agree` | **2** | 3 | `modules`: 2/2, `program`: 0/1 |
| ≤ 5 | `cascade` | **2** | 3 | `modules`: 2/2, `program`: 0/1 |
| ≤ 5 | `agree` | **2** | 3 | `modules`: 2/2, `program`: 0/1 |
| ∞ | `cascade` | **2** | 3 | `modules`: 2/2, `program`: 0/1 |
| ∞ | `agree` | **2** | 3 | `modules`: 2/2, `program`: 0/1 |
