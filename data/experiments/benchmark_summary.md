# Multi-Source ARC Evaluation Summary



## ARC evaluation (N = 400)

| Source | Answered | Right @1 | Precision | Unique @1 |
| --- | ---: | ---: | ---: | ---: |
| `modules` | 47 | **44** | 93.6% | 18 |
| `program` | 58 | **51** | 87.9% | 20 |
| `rules` | 32 | **30** | 93.8% | 5 |
| `llm` | 114 | **107** | 93.9% | 69 |
| **Oracle union** | 173 | **160** | 92.5% | — |

**Pairwise overlaps (right @1):** `modules` ∩ `program` = 12, `modules` ∩ `rules` = 10, `modules` ∩ `llm` = 23, `program` ∩ `rules` = 20, `program` ∩ `llm` = 21, `rules` ∩ `llm` = 17

| Rule cost cap | Strategy | Right @1 | Right @2 | Answered | Breakdown (`[right, answered]`) |
| --- | --- | ---: | ---: | ---: | --- |
| ≤ 2 | `cascade` | **154** | — | 168 | `modules`: 44/47, `program`: 38/43, `llm`: 70/75, `rules`: 2/3 |
| ≤ 2 | `agree` | **155** | **156** | 168 | `agree:modules`: 26/26, `modules`: 18/20, `agree:program`: 19/19, `program`: 20/25, `agree:rules`: 3/3, `rules`: 1/2, `llm`: 68/73 |
| ≤ 3 | `cascade` | **155** | — | 170 | `modules`: 44/47, `program`: 38/43, `llm`: 69/74, `rules`: 4/6 |
| ≤ 3 | `agree` | **156** | **157** | 170 | `agree:modules`: 26/26, `modules`: 18/20, `agree:program`: 19/19, `program`: 20/25, `agree:rules`: 3/3, `rules`: 2/4, `llm`: 68/73 |
| ≤ 4 | `cascade` | **157** | — | 172 | `modules`: 44/47, `program`: 38/43, `llm`: 69/74, `rules`: 6/8 |
| ≤ 4 | `agree` | **158** | **159** | 172 | `agree:modules`: 26/26, `modules`: 18/20, `agree:program`: 19/19, `program`: 20/25, `agree:rules`: 3/3, `rules`: 4/6, `llm`: 68/73 |
| ≤ 5 | `cascade` | **157** | — | 172 | `modules`: 44/47, `program`: 38/43, `llm`: 69/74, `rules`: 6/8 |
| ≤ 5 | `agree` | **158** | **159** | 172 | `agree:modules`: 26/26, `modules`: 18/20, `agree:program`: 19/19, `program`: 20/25, `agree:rules`: 3/3, `rules`: 4/6, `llm`: 68/73 |
| ∞ | `cascade` | **158** | — | 173 | `modules`: 44/47, `program`: 38/43, `rules`: 8/10, `llm`: 68/73 |
| ∞ | `agree` | **159** | **160** | 173 | `agree:modules`: 26/26, `modules`: 18/20, `agree:program`: 19/19, `program`: 20/25, `agree:rules`: 3/3, `rules`: 5/7, `llm`: 68/73 |

## ARC2 evaluation (N = 120)

| Source | Answered | Right @1 | Precision | Unique @1 |
| --- | ---: | ---: | ---: | ---: |
| `modules` | 2 | **2** | 100.0% | 2 |
| `program` | 3 | **3** | 100.0% | 1 |
| `rules` | 0 | **0** | — | 0 |
| `llm` | 4 | **3** | 75.0% | 1 |
| **Oracle union** | 7 | **6** | 85.7% | — |

**Pairwise overlaps (right @1):** `program` ∩ `llm` = 2

| Rule cost cap | Strategy | Right @1 | Right @2 | Answered | Breakdown (`[right, answered]`) |
| --- | --- | ---: | ---: | ---: | --- |
| ≤ 2 | `cascade` | **6** | — | 7 | `modules`: 2/2, `program`: 3/3, `llm`: 1/2 |
| ≤ 2 | `agree` | **6** | **6** | 7 | `modules`: 2/2, `agree:program`: 2/2, `program`: 1/1, `llm`: 1/2 |
| ≤ 3 | `cascade` | **6** | — | 7 | `modules`: 2/2, `program`: 3/3, `llm`: 1/2 |
| ≤ 3 | `agree` | **6** | **6** | 7 | `modules`: 2/2, `agree:program`: 2/2, `program`: 1/1, `llm`: 1/2 |
| ≤ 4 | `cascade` | **6** | — | 7 | `modules`: 2/2, `program`: 3/3, `llm`: 1/2 |
| ≤ 4 | `agree` | **6** | **6** | 7 | `modules`: 2/2, `agree:program`: 2/2, `program`: 1/1, `llm`: 1/2 |
| ≤ 5 | `cascade` | **6** | — | 7 | `modules`: 2/2, `program`: 3/3, `llm`: 1/2 |
| ≤ 5 | `agree` | **6** | **6** | 7 | `modules`: 2/2, `agree:program`: 2/2, `program`: 1/1, `llm`: 1/2 |
| ∞ | `cascade` | **6** | — | 7 | `modules`: 2/2, `program`: 3/3, `llm`: 1/2 |
| ∞ | `agree` | **6** | **6** | 7 | `modules`: 2/2, `agree:program`: 2/2, `program`: 1/1, `llm`: 1/2 |
