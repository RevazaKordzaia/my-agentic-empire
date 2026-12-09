# ragka evaluation (embedder: hashed n-gram (offline), extractive generator)

Corpus: 6 documents (one HR-only), 11 chunks. Abstention threshold: 0.25. Evaluated as an anonymous user, so the HR-only document must never be retrieved.

| retrieval | set | n | hit@1 | hit@3 | MRR | answer has key fact |
|---|---|---|---|---|---|---|
| vector only | same-language | 14 | 1.00 | 1.00 | 1.00 | 1.00 |
| vector only | cross-lingual | 2 | 0.00 | 0.50 | 0.17 | 0.00 |
| hybrid (vector + BM25 + rerank) | same-language | 14 | 1.00 | 1.00 | 1.00 | 1.00 |
| hybrid (vector + BM25 + rerank) | cross-lingual | 2 | 0.00 | 0.50 | 0.17 | 0.00 |

| retrieval | out-of-scope correctly refused |
|---|---|
| vector only | 0.83 (5/6) |
| hybrid (vector + BM25 + rerank) | 1.00 (6/6) |

Access control: 4/4 checks passed

Hybrid misses in cross-lingual set:
- How many days of paid leave do employees get per year? (expected leave_policy_ka, rank 3, wrong/missing fact)
- მჭირდება თუ არა მრავალფაქტორიანი ავთენტიფიკაცია? (expected data_security_en, rank None, abstained)

Threshold sweep, hybrid (in-scope answered vs out-of-scope refused):

| threshold | same-language answered ok | out-of-scope refused |
|---|---|---|
| 0.15 | 1.00 | 1.00 |
| 0.20 | 1.00 | 1.00 |
| 0.25 | 1.00 | 1.00 |
| 0.30 | 1.00 | 1.00 |
| 0.35 | 1.00 | 1.00 |
| 0.40 | 1.00 | 1.00 |
