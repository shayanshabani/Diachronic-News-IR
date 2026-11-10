|                                                                         |              A |              B |   metric |   A mean |   B mean |     A − B |   p (randomisation) |   queries |
|------------------------------------------------------------------------:|---------------:|---------------:|---------:|---------:|---------:|----------:|--------------------:|----------:|
|  ('M2 vs M1 (does continued training lose on P1 / gain on P2?)', 'KI1') |       dense-M2 |       dense-M1 |   MRR@10 |   0.6131 |   0.6024 |   0.01066 |              0.1331 |     1,000 |
|                        ('M2 vs M2s (continued vs from scratch)', 'KI1') |       dense-M2 |      dense-M2s |   MRR@10 |   0.6131 |   0.5732 |    0.0399 |                   0 |     1,000 |
|                                                     ('M1 vs GN', 'KI1') |       dense-M1 |       dense-GN |   MRR@10 |   0.6024 |   0.5934 |  0.009016 |               0.385 |     1,000 |
|                                                     ('M2 vs GN', 'KI1') |       dense-M2 |       dense-GN |   MRR@10 |   0.6131 |   0.5934 |   0.01968 |              0.0537 |     1,000 |
|                                               ('QE M2 vs QE M1', 'KI1') |  qe-M2-m5-l0.5 |  qe-M1-m5-l0.5 |   MRR@10 |   0.8297 |   0.8261 |  0.003542 |              0.0396 |     1,000 |
|  ('M2 vs M1 (does continued training lose on P1 / gain on P2?)', 'KI2') |       dense-M2 |       dense-M1 |   MRR@10 |   0.4626 |   0.4251 |   0.03747 |                   0 |     1,000 |
|                        ('M2 vs M2s (continued vs from scratch)', 'KI2') |       dense-M2 |      dense-M2s |   MRR@10 |   0.4626 |   0.4558 |  0.006835 |              0.2415 |     1,000 |
|                                                     ('M1 vs GN', 'KI2') |       dense-M1 |       dense-GN |   MRR@10 |   0.4251 |   0.4218 |  0.003306 |              0.7424 |     1,000 |
|                                                     ('M2 vs GN', 'KI2') |       dense-M2 |       dense-GN |   MRR@10 |   0.4626 |   0.4218 |   0.04077 |                   0 |     1,000 |
|                                               ('QE M2 vs QE M1', 'KI2') |  qe-M2-m5-l0.5 |  qe-M1-m5-l0.5 |   MRR@10 |   0.6674 |    0.672 | -0.004669 |              0.1835 |     1,000 |
| ('M2 vs M1 (does continued training lose on P1 / gain on P2?)', 'T-C1') |       dense-M2 |       dense-M1 |  MAP@100 |   0.5482 |   0.5451 |   0.00306 |              0.8871 |        32 |
|                       ('M2 vs M2s (continued vs from scratch)', 'T-C1') |       dense-M2 |      dense-M2s |  MAP@100 |   0.5482 |   0.5363 |   0.01194 |              0.0698 |        32 |
|                                                    ('M1 vs GN', 'T-C1') |       dense-M1 |       dense-GN |  MAP@100 |   0.5451 |   0.4612 |   0.08395 |              0.0082 |        32 |
|                                                    ('M2 vs GN', 'T-C1') |       dense-M2 |       dense-GN |  MAP@100 |   0.5482 |   0.4612 |   0.08701 |              0.0081 |        32 |
|                                              ('QE M2 vs QE M1', 'T-C1') | qe-M2-m20-l1.0 | qe-M1-m20-l1.0 |  MAP@100 |   0.5229 |   0.5353 |  -0.01241 |              0.7231 |        32 |
| ('M2 vs M1 (does continued training lose on P1 / gain on P2?)', 'T-C2') |       dense-M2 |       dense-M1 |  MAP@100 |   0.6261 |   0.6292 | -0.003059 |              0.9099 |        32 |
|                       ('M2 vs M2s (continued vs from scratch)', 'T-C2') |       dense-M2 |      dense-M2s |  MAP@100 |   0.6261 |   0.6193 |  0.006825 |               0.277 |        32 |
|                                                    ('M1 vs GN', 'T-C2') |       dense-M1 |       dense-GN |  MAP@100 |   0.6292 |   0.4956 |    0.1336 |                   0 |        32 |
|                                                    ('M2 vs GN', 'T-C2') |       dense-M2 |       dense-GN |  MAP@100 |   0.6261 |   0.4956 |    0.1305 |              0.0015 |        32 |
|                                              ('QE M2 vs QE M1', 'T-C2') | qe-M2-m20-l1.0 | qe-M1-m20-l1.0 |  MAP@100 |   0.6362 |    0.606 |   0.03018 |              0.4032 |        32 |
