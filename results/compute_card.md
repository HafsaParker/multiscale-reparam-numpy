# Compute card (single machine)

Host
----
CPU: Intel(R) Xeon(R) CPU @ 2.20GHz (4 logical cores)
OS: Linux-6.18.67+-x86_64-with-glibc2.39
Python: 3.13.18  NumPy: 2.1.3

| Model | Train params | Deployed params | Size (KB, fp32) | Train s/epoch | Inference ms (b=1) | Inference ms (b=64) |
|---|---|---|---|---|---|---|
| Plain 5x5 | 10,522 | 10,522 | 47.8 | 592.8 | 3.3 | 207.0 |
| RSF (branched, training form) | 13,714 | 10,522 | 64.5 | 936.6 | 6.9 | 348.3 |
| RSF (merged, deployed form) | 13,714 | 10,522 | 47.8 | - | 5.3 | 213.3 |
