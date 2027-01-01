# Multi-Source ARC Evaluation Summary



## ARC evaluation (N = 400)

| Source | Answered | Right @1 | Precision | Unique @1 |
| --- | ---: | ---: | ---: | ---: |
| `modules` | 47 | **44** | 93.6% | 26 |
| `program` | 54 | **47** | 87.0% | 22 |
| `rules` | 32 | **30** | 93.8% | 6 |
| `llm` | 336 | **39** | 11.6% | 29 |
| **Oracle union** | 367 | **116** | 31.6% | — |

**Pairwise overlaps (right @1):** `modules` ∩ `program` = 12, `modules` ∩ `rules` = 10, `modules` ∩ `llm` = 6, `program` ∩ `rules` = 20, `program` ∩ `llm` = 4, `rules` ∩ `llm` = 4

| Rule cost cap | Strategy | Right @1 | Answered | Breakdown (`[right, answered]`) |
| --- | --- | ---: | ---: | --- |
| ≤ 2 | `cascade` | **109** | 366 | `modules`: 44/47, `program`: 34/39, `llm`: 29/277, `rules`: 2/3 |
| ≤ 2 | `agree` | **110** | 366 | `agree:modules`: 18/18, `modules`: 26/28, `agree:program`: 13/13, `program`: 22/27, `agree:rules`: 2/2, `llm`: 27/275, `rules`: 2/3 |
| ≤ 3 | `cascade` | **110** | 367 | `modules`: 44/47, `program`: 34/39, `llm`: 28/275, `rules`: 4/6 |
| ≤ 3 | `agree` | **111** | 367 | `agree:modules`: 18/18, `modules`: 26/28, `agree:program`: 13/13, `program`: 22/27, `agree:rules`: 2/2, `llm`: 27/274, `rules`: 3/5 |
| ≤ 4 | `cascade` | **112** | 367 | `modules`: 44/47, `program`: 34/39, `llm`: 28/273, `rules`: 6/8 |
| ≤ 4 | `agree` | **113** | 367 | `agree:modules`: 18/18, `modules`: 26/28, `agree:program`: 13/13, `program`: 22/27, `agree:rules`: 2/2, `rules`: 5/7, `llm`: 27/272 |
| ≤ 5 | `cascade` | **112** | 367 | `modules`: 44/47, `program`: 34/39, `llm`: 28/273, `rules`: 6/8 |
| ≤ 5 | `agree` | **113** | 367 | `agree:modules`: 18/18, `modules`: 26/28, `agree:program`: 13/13, `program`: 22/27, `agree:rules`: 2/2, `rules`: 5/7, `llm`: 27/272 |
| ∞ | `cascade` | **113** | 367 | `modules`: 44/47, `program`: 34/39, `rules`: 8/10, `llm`: 27/271 |
| ∞ | `agree` | **114** | 367 | `agree:modules`: 18/18, `modules`: 26/28, `agree:program`: 13/13, `program`: 22/27, `agree:rules`: 2/2, `rules`: 6/8, `llm`: 27/271 |

## ARC2 evaluation (N = 120)

| Source | Answered | Right @1 | Precision | Unique @1 |
| --- | ---: | ---: | ---: | ---: |
| `modules` | 2 | **2** | 100.0% | 2 |
| `program` | 1 | **1** | 100.0% | 1 |
| `rules` | 0 | **0** | — | 0 |
| `llm` | 0 | **0** | — | 0 |
| **Oracle union** | 3 | **3** | 100.0% | — |

| Rule cost cap | Strategy | Right @1 | Answered | Breakdown (`[right, answered]`) |
| --- | --- | ---: | ---: | --- |
| ≤ 2 | `cascade` | **3** | 3 | `modules`: 2/2, `program`: 1/1 |
| ≤ 2 | `agree` | **3** | 3 | `modules`: 2/2, `program`: 1/1 |
| ≤ 3 | `cascade` | **3** | 3 | `modules`: 2/2, `program`: 1/1 |
| ≤ 3 | `agree` | **3** | 3 | `modules`: 2/2, `program`: 1/1 |
| ≤ 4 | `cascade` | **3** | 3 | `modules`: 2/2, `program`: 1/1 |
| ≤ 4 | `agree` | **3** | 3 | `modules`: 2/2, `program`: 1/1 |
| ≤ 5 | `cascade` | **3** | 3 | `modules`: 2/2, `program`: 1/1 |
| ≤ 5 | `agree` | **3** | 3 | `modules`: 2/2, `program`: 1/1 |
| ∞ | `cascade` | **3** | 3 | `modules`: 2/2, `program`: 1/1 |
| ∞ | `agree` | **3** | 3 | `modules`: 2/2, `program`: 1/1 |
