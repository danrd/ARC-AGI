# Multi-Source ARC Evaluation Summary



## ARC evaluation (N = 400)

| Source | Answered | Right @1 | Precision | Unique @1 |
| --- | ---: | ---: | ---: | ---: |
| `modules` | 47 | **44** | 93.6% | 22 |
| `program` | 56 | **49** | 87.5% | 23 |
| `rules` | 32 | **30** | 93.8% | 5 |
| `llm` | 82 | **76** | 92.7% | 51 |
| **Oracle union** | 152 | **140** | 92.1% | — |

**Pairwise overlaps (right @1):** `modules` ∩ `program` = 12, `modules` ∩ `rules` = 10, `modules` ∩ `llm` = 17, `program` ∩ `rules` = 20, `program` ∩ `llm` = 12, `rules` ∩ `llm` = 13

| Rule cost cap | Strategy | Right @1 | Right @2 | Answered | Breakdown (`[right, answered]`) |
| --- | --- | ---: | ---: | ---: | --- |
| ≤ 2 | `cascade` | **134** | — | 147 | `modules`: 44/47, `program`: 36/41, `llm`: 52/56, `rules`: 2/3 |
| ≤ 2 | `agree` | **135** | **136** | 147 | `agree:modules`: 22/22, `modules`: 22/24, `agree:program`: 14/14, `program`: 23/28, `agree:rules`: 3/3, `rules`: 1/2, `llm`: 50/54 |
| ≤ 3 | `cascade` | **135** | — | 149 | `modules`: 44/47, `program`: 36/41, `llm`: 51/55, `rules`: 4/6 |
| ≤ 3 | `agree` | **136** | **137** | 149 | `agree:modules`: 22/22, `modules`: 22/24, `agree:program`: 14/14, `program`: 23/28, `agree:rules`: 3/3, `rules`: 2/4, `llm`: 50/54 |
| ≤ 4 | `cascade` | **137** | — | 151 | `modules`: 44/47, `program`: 36/41, `llm`: 51/55, `rules`: 6/8 |
| ≤ 4 | `agree` | **138** | **139** | 151 | `agree:modules`: 22/22, `modules`: 22/24, `agree:program`: 14/14, `program`: 23/28, `agree:rules`: 3/3, `rules`: 4/6, `llm`: 50/54 |
| ≤ 5 | `cascade` | **137** | — | 151 | `modules`: 44/47, `program`: 36/41, `llm`: 51/55, `rules`: 6/8 |
| ≤ 5 | `agree` | **138** | **139** | 151 | `agree:modules`: 22/22, `modules`: 22/24, `agree:program`: 14/14, `program`: 23/28, `agree:rules`: 3/3, `rules`: 4/6, `llm`: 50/54 |
| ∞ | `cascade` | **138** | — | 152 | `modules`: 44/47, `program`: 36/41, `rules`: 8/10, `llm`: 50/54 |
| ∞ | `agree` | **139** | **140** | 152 | `agree:modules`: 22/22, `modules`: 22/24, `agree:program`: 14/14, `program`: 23/28, `agree:rules`: 3/3, `rules`: 5/7, `llm`: 50/54 |

## ARC2 evaluation (N = 120)

| Source | Answered | Right @1 | Precision | Unique @1 |
| --- | ---: | ---: | ---: | ---: |
| `modules` | 2 | **2** | 100.0% | 2 |
| `program` | 2 | **2** | 100.0% | 2 |
| `rules` | 0 | **0** | — | 0 |
| `llm` | 1 | **0** | 0.0% | 0 |
| **Oracle union** | 5 | **4** | 80.0% | — |

| Rule cost cap | Strategy | Right @1 | Right @2 | Answered | Breakdown (`[right, answered]`) |
| --- | --- | ---: | ---: | ---: | --- |
| ≤ 2 | `cascade` | **4** | — | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ≤ 2 | `agree` | **4** | **4** | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ≤ 3 | `cascade` | **4** | — | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ≤ 3 | `agree` | **4** | **4** | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ≤ 4 | `cascade` | **4** | — | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ≤ 4 | `agree` | **4** | **4** | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ≤ 5 | `cascade` | **4** | — | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ≤ 5 | `agree` | **4** | **4** | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ∞ | `cascade` | **4** | — | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
| ∞ | `agree` | **4** | **4** | 5 | `modules`: 2/2, `program`: 2/2, `llm`: 0/1 |
