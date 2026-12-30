# Multi-Source ARC Evaluation Summary



## ARC evaluation (N = 400)

| Source | Answered | Right @1 | Precision | Unique @1 |
| --- | ---: | ---: | ---: | ---: |
| `modules` | 47 | **44** | 93.6% | 28 |
| `program` | 36 | **32** | 88.9% | 17 |
| `rules` | 32 | **30** | 93.8% | 14 |
| `llm` | 336 | **39** | 11.6% | 29 |
| **Oracle union** | 366 | **111** | 30.3% | — |

**Pairwise overlaps (right @1):** `modules` ∩ `program` = 10, `modules` ∩ `rules` = 10, `modules` ∩ `llm` = 6, `program` ∩ `rules` = 12, `program` ∩ `llm` = 4, `rules` ∩ `llm` = 4

| Rule cost cap | Strategy | Right @1 | Answered | Breakdown (`[right, answered]`) |
| --- | --- | ---: | ---: | --- |
| ≤ 2 | `cascade` | **98** | 365 | `modules`: 44/47, `program`: 21/24, `llm`: 30/290, `rules`: 3/4 |
| ≤ 2 | `agree` | **99** | 365 | `agree:modules`: 16/16, `modules`: 28/30, `agree:program`: 5/5, `program`: 17/20, `agree:rules`: 2/2, `llm`: 28/288, `rules`: 3/4 |
| ≤ 3 | `cascade` | **105** | 366 | `modules`: 44/47, `program`: 21/24, `llm`: 29/282, `rules`: 11/13 |
| ≤ 3 | `agree` | **106** | 366 | `agree:modules`: 16/16, `modules`: 28/30, `agree:program`: 5/5, `program`: 17/20, `agree:rules`: 2/2, `llm`: 28/281, `rules`: 10/12 |
| ≤ 4 | `cascade` | **107** | 366 | `modules`: 44/47, `program`: 21/24, `llm`: 29/280, `rules`: 13/15 |
| ≤ 4 | `agree` | **108** | 366 | `agree:modules`: 16/16, `modules`: 28/30, `agree:program`: 5/5, `program`: 17/20, `agree:rules`: 2/2, `rules`: 12/14, `llm`: 28/279 |
| ≤ 5 | `cascade` | **107** | 366 | `modules`: 44/47, `program`: 21/24, `llm`: 29/280, `rules`: 13/15 |
| ≤ 5 | `agree` | **108** | 366 | `agree:modules`: 16/16, `modules`: 28/30, `agree:program`: 5/5, `program`: 17/20, `agree:rules`: 2/2, `rules`: 12/14, `llm`: 28/279 |
| ∞ | `cascade` | **108** | 366 | `modules`: 44/47, `program`: 21/24, `rules`: 15/17, `llm`: 28/278 |
| ∞ | `agree` | **109** | 366 | `agree:modules`: 16/16, `modules`: 28/30, `agree:program`: 5/5, `program`: 17/20, `agree:rules`: 2/2, `rules`: 13/15, `llm`: 28/278 |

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
