# Multi-Source ARC Evaluation Summary



## ARC evaluation (N = 400)

| Source | Answered | Right @1 | Precision | Unique @1 |
| --- | ---: | ---: | ---: | ---: |
| `modules` | 47 | **44** | 93.6% | 18 |
| `program` | 58 | **51** | 87.9% | 20 |
| `rules` | 32 | **30** | 93.8% | 5 |
| `llm` | 112 | **105** | 93.8% | 67 |
| **Oracle union** | 171 | **158** | 92.4% | — |

**Pairwise overlaps (right @1):** `modules` ∩ `program` = 12, `modules` ∩ `rules` = 10, `modules` ∩ `llm` = 23, `program` ∩ `rules` = 20, `program` ∩ `llm` = 21, `rules` ∩ `llm` = 17

| Rule cost cap | Strategy | Right @1 | Right @2 | Answered | Breakdown (`[right, answered]`) |
| --- | --- | ---: | ---: | ---: | --- |
| ≤ 2 | `cascade` | **152** | — | 166 | `modules`: 44/47, `program`: 38/43, `llm`: 68/73, `rules`: 2/3 |
| ≤ 2 | `agree` | **153** | **154** | 166 | `agree:modules`: 26/26, `modules`: 18/20, `agree:program`: 19/19, `program`: 20/25, `agree:rules`: 3/3, `rules`: 1/2, `llm`: 66/71 |
| ≤ 3 | `cascade` | **153** | — | 168 | `modules`: 44/47, `program`: 38/43, `llm`: 67/72, `rules`: 4/6 |
| ≤ 3 | `agree` | **154** | **155** | 168 | `agree:modules`: 26/26, `modules`: 18/20, `agree:program`: 19/19, `program`: 20/25, `agree:rules`: 3/3, `rules`: 2/4, `llm`: 66/71 |
| ≤ 4 | `cascade` | **155** | — | 170 | `modules`: 44/47, `program`: 38/43, `llm`: 67/72, `rules`: 6/8 |
| ≤ 4 | `agree` | **156** | **157** | 170 | `agree:modules`: 26/26, `modules`: 18/20, `agree:program`: 19/19, `program`: 20/25, `agree:rules`: 3/3, `rules`: 4/6, `llm`: 66/71 |
| ≤ 5 | `cascade` | **155** | — | 170 | `modules`: 44/47, `program`: 38/43, `llm`: 67/72, `rules`: 6/8 |
| ≤ 5 | `agree` | **156** | **157** | 170 | `agree:modules`: 26/26, `modules`: 18/20, `agree:program`: 19/19, `program`: 20/25, `agree:rules`: 3/3, `rules`: 4/6, `llm`: 66/71 |
| ∞ | `cascade` | **156** | — | 171 | `modules`: 44/47, `program`: 38/43, `rules`: 8/10, `llm`: 66/71 |
| ∞ | `agree` | **157** | **158** | 171 | `agree:modules`: 26/26, `modules`: 18/20, `agree:program`: 19/19, `program`: 20/25, `agree:rules`: 3/3, `rules`: 5/7, `llm`: 66/71 |

## ARC2 evaluation (N = 120)

| Source | Answered | Right @1 | Precision | Unique @1 |
| --- | ---: | ---: | ---: | ---: |
| `modules` | 2 | **2** | 100.0% | 2 |
| `program` | 2 | **2** | 100.0% | 2 |
| `rules` | 0 | **0** | — | 0 |
| `llm` | 2 | **1** | 50.0% | 1 |
| **Oracle union** | 6 | **5** | 83.3% | — |

| Rule cost cap | Strategy | Right @1 | Right @2 | Answered | Breakdown (`[right, answered]`) |
| --- | --- | ---: | ---: | ---: | --- |
| ≤ 2 | `cascade` | **5** | — | 6 | `modules`: 2/2, `program`: 2/2, `llm`: 1/2 |
| ≤ 2 | `agree` | **5** | **5** | 6 | `modules`: 2/2, `program`: 2/2, `llm`: 1/2 |
| ≤ 3 | `cascade` | **5** | — | 6 | `modules`: 2/2, `program`: 2/2, `llm`: 1/2 |
| ≤ 3 | `agree` | **5** | **5** | 6 | `modules`: 2/2, `program`: 2/2, `llm`: 1/2 |
| ≤ 4 | `cascade` | **5** | — | 6 | `modules`: 2/2, `program`: 2/2, `llm`: 1/2 |
| ≤ 4 | `agree` | **5** | **5** | 6 | `modules`: 2/2, `program`: 2/2, `llm`: 1/2 |
| ≤ 5 | `cascade` | **5** | — | 6 | `modules`: 2/2, `program`: 2/2, `llm`: 1/2 |
| ≤ 5 | `agree` | **5** | **5** | 6 | `modules`: 2/2, `program`: 2/2, `llm`: 1/2 |
| ∞ | `cascade` | **5** | — | 6 | `modules`: 2/2, `program`: 2/2, `llm`: 1/2 |
| ∞ | `agree` | **5** | **5** | 6 | `modules`: 2/2, `program`: 2/2, `llm`: 1/2 |
