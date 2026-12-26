| Model | Width | Seeds | Epochs | Train params | Deployed params | Test acc % (trained net) | Test acc % (merged) | Max logit diff | ms per batch of 64 (trained net) | ms per batch of 64 (merged) |
|---|---|---|---|---|---|---|---|---|---|---|
| Plain 5x5 | half | 1 | 10 | 10522 | 10522 | 92.01 | - | - | 202 | - |
| Fixed-mix | half | 1 | 10 | 13258 | 10522 | 91.82 | 91.82 | 5.2e-06 | 331 | 193 |
| RSF | half | 1 | 10 | 13714 | 10522 | 91.99 | 91.99 | 5.7e-06 | 335 | 193 |
