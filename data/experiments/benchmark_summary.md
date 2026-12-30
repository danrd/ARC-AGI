# Multi-Source ARC Evaluation Summary



## ARC evaluation (N = 400)

| Source | Answered | Right @1 | Precision | Unique @1 |
| --- | ---: | ---: | ---: | ---: |
| `modules` | 47 | **44** | 93.6% | 27 |
| `program` | 37 | **33** | 89.2% | 16 |
| `rules` | 32 | **30** | 93.8% | 13 |
| `llm` | 336 | **39** | 11.6% | 29 |
| **Oracle union** | 366 | **110** | 30.1% | — |

**Pairwise overlaps (right @1):** `modules` ∩ `program` = 11, `modules` ∩ `rules` = 10, `modules` ∩ `llm` = 6, `program` ∩ `rules` = 13, `program` ∩ `llm` = 4, `rules` ∩ `llm` = 4

| Rule cost cap | Strategy | Right @1 | Answered | Breakdown (`[right, answered]`) |
| --- | --- | ---: | ---: | --- |
| ≤ 2 | `cascade` | **97** | 365 | `modules`: 44/47, `program`: 21/24, `llm`: 29/290, `rules`: 3/4 |
| ≤ 2 | `agree` | **98** | 365 | `agree:modules`: 17/17, `modules`: 27/29, `agree:program`: 6/6, `program`: 16/19, `agree:rules`: 2/2, `llm`: 27/288, `rules`: 3/4 |
| ≤ 3 | `cascade` | **104** | 366 | `modules`: 44/47, `program`: 21/24, `llm`: 28/282, `rules`: 11/13 |
| ≤ 3 | `agree` | **105** | 366 | `agree:modules`: 17/17, `modules`: 27/29, `agree:program`: 6/6, `program`: 16/19, `agree:rules`: 2/2, `llm`: 27/281, `rules`: 10/12 |
| ≤ 4 | `cascade` | **106** | 366 | `modules`: 44/47, `program`: 21/24, `llm`: 28/280, `rules`: 13/15 |
| ≤ 4 | `agree` | **107** | 366 | `agree:modules`: 17/17, `modules`: 27/29, `agree:program`: 6/6, `program`: 16/19, `agree:rules`: 2/2, `rules`: 12/14, `llm`: 27/279 |
| ≤ 5 | `cascade` | **106** | 366 | `modules`: 44/47, `program`: 21/24, `llm`: 28/280, `rules`: 13/15 |
| ≤ 5 | `agree` | **107** | 366 | `agree:modules`: 17/17, `modules`: 27/29, `agree:program`: 6/6, `program`: 16/19, `agree:rules`: 2/2, `rules`: 12/14, `llm`: 27/279 |
| ∞ | `cascade` | **107** | 366 | `modules`: 44/47, `program`: 21/24, `rules`: 15/17, `llm`: 27/278 |
| ∞ | `agree` | **108** | 366 | `agree:modules`: 17/17, `modules`: 27/29, `agree:program`: 6/6, `program`: 16/19, `agree:rules`: 2/2, `rules`: 13/15, `llm`: 27/278 |

## ARC2 evaluation (N = 120)

| Source | Answered | Right @1 | Precision | Unique @1 |
| --- | ---: | ---: | ---: | ---: |
| `modules` | 2 | **2** | 100.0% | 2 |
| `program` | 0 | **0** | — | 0 |
| `rules` | 0 | **0** | — | 0 |
| `llm` | 0 | **0** | — | 0 |
| **Oracle union** | 2 | **2** | 100.0% | — |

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
| ∞ | `cascade` | **2** | 2 | `modules`: 2/2 |
| ∞ | `agree` | **2** | 2 | `modules`: 2/2 |
