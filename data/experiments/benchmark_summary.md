# Multi-Source ARC Evaluation Summary



## ARC evaluation (N = 400)

| Source | Answered | Right @1 | Precision | Unique @1 |
| --- | ---: | ---: | ---: | ---: |
| `modules` | 47 | **44** | 93.6% | 26 |
| `program` | 55 | **48** | 87.3% | 23 |
| `rules` | 32 | **30** | 93.8% | 6 |
| `llm` | 336 | **39** | 11.6% | 29 |
| **Oracle union** | 367 | **117** | 31.9% | — |

**Pairwise overlaps (right @1):** `modules` ∩ `program` = 12, `modules` ∩ `rules` = 10, `modules` ∩ `llm` = 6, `program` ∩ `rules` = 20, `program` ∩ `llm` = 4, `rules` ∩ `llm` = 4

| Rule cost cap | Strategy | Right @1 | Answered | Breakdown (`[right, answered]`) |
| --- | --- | ---: | ---: | --- |
| ≤ 2 | `cascade` | **110** | 366 | `modules`: 44/47, `program`: 35/40, `llm`: 29/276, `rules`: 2/3 |
| ≤ 2 | `agree` | **111** | 366 | `agree:modules`: 18/18, `modules`: 26/28, `agree:program`: 13/13, `program`: 23/28, `agree:rules`: 2/2, `llm`: 27/274, `rules`: 2/3 |
| ≤ 3 | `cascade` | **111** | 367 | `modules`: 44/47, `program`: 35/40, `llm`: 28/274, `rules`: 4/6 |
| ≤ 3 | `agree` | **112** | 367 | `agree:modules`: 18/18, `modules`: 26/28, `agree:program`: 13/13, `program`: 23/28, `agree:rules`: 2/2, `llm`: 27/273, `rules`: 3/5 |
| ≤ 4 | `cascade` | **113** | 367 | `modules`: 44/47, `program`: 35/40, `llm`: 28/272, `rules`: 6/8 |
| ≤ 4 | `agree` | **114** | 367 | `agree:modules`: 18/18, `modules`: 26/28, `agree:program`: 13/13, `program`: 23/28, `agree:rules`: 2/2, `rules`: 5/7, `llm`: 27/271 |
| ≤ 5 | `cascade` | **113** | 367 | `modules`: 44/47, `program`: 35/40, `llm`: 28/272, `rules`: 6/8 |
| ≤ 5 | `agree` | **114** | 367 | `agree:modules`: 18/18, `modules`: 26/28, `agree:program`: 13/13, `program`: 23/28, `agree:rules`: 2/2, `rules`: 5/7, `llm`: 27/271 |
| ∞ | `cascade` | **114** | 367 | `modules`: 44/47, `program`: 35/40, `rules`: 8/10, `llm`: 27/270 |
| ∞ | `agree` | **115** | 367 | `agree:modules`: 18/18, `modules`: 26/28, `agree:program`: 13/13, `program`: 23/28, `agree:rules`: 2/2, `rules`: 6/8, `llm`: 27/270 |

## ARC2 evaluation (N = 120)

| Source | Answered | Right @1 | Precision | Unique @1 |
| --- | ---: | ---: | ---: | ---: |
| `modules` | 2 | **2** | 100.0% | 2 |
| `program` | 2 | **2** | 100.0% | 2 |
| `rules` | 0 | **0** | — | 0 |
| `llm` | 1 | **0** | 0.0% | 0 |
| **Oracle union** | 5 | **4** | 80.0% | — |

| Rule cost cap | Strategy | Right @1 | Answered | Breakdown (`[right, answered]`) |
| --- | --- | ---: | ---: | --- |
| ≤ 2 | `cascade` | **4** | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ≤ 2 | `agree` | **4** | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ≤ 3 | `cascade` | **4** | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ≤ 3 | `agree` | **4** | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ≤ 4 | `cascade` | **4** | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ≤ 4 | `agree` | **4** | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ≤ 5 | `cascade` | **4** | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ≤ 5 | `agree` | **4** | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ∞ | `cascade` | **4** | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ∞ | `agree` | **4** | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
