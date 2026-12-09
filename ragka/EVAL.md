# ragka evaluation (offline hashed n-gram embedder, extractive generator)

Corpus: 5 documents, 10 chunks. Abstention threshold: 0.25.

| set | n | hit@1 | hit@3 | MRR | answer contains key fact |
|---|---|---|---|---|---|
| same-language | 14 | 1.00 | 1.00 | 1.00 | 1.00 |
| cross-lingual | 2 | 0.00 | 0.50 | 0.17 | 0.00 |

Out-of-scope abstention: 0.83 (5/6 correctly refused)

Questions that should have been refused but were answered:
- What is the office wifi password?

Misses in cross-lingual set:
- How many days of paid leave do employees get per year? (expected leave_policy_ka, rank 3, wrong/missing fact)
- მჭირდება თუ არა მრავალფაქტორიანი ავთენტიფიკაცია? (expected data_security_en, rank None, wrong/missing fact)

Threshold sweep (in-scope answered vs out-of-scope refused):

| threshold | same-language answered ok | out-of-scope refused |
|---|---|---|
| 0.15 | 1.00 | 0.00 |
| 0.20 | 1.00 | 0.33 |
| 0.25 | 1.00 | 0.83 |
| 0.30 | 1.00 | 0.83 |
| 0.35 | 1.00 | 1.00 |
| 0.40 | 1.00 | 1.00 |
