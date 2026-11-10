|                          system |          group |                run |   P@10 |   p P@10 |   P@100 |   p P@100 |   MAP@100 |   p MAP@100 |   Holm MAP@100 |
|--------------------------------:|---------------:|-------------------:|-------:|---------:|--------:|----------:|----------:|------------:|---------------:|
|                          TF-IDF |        Lexical |              tfidf | 0.7094 |   0.0473 |  0.6697 |    0.4728 |    0.5171 |      0.5995 |          False |
|                            BM25 |        Lexical |               bm25 | 0.7594 |          |  0.6778 |           |    0.5244 |             |          False |
|                        Dense M1 | Dense (tf-idf) |           dense-M1 | 0.7688 |   0.8845 |  0.7484 |     0.022 |    0.6292 |      0.0076 |          False |
|                        Dense M2 | Dense (tf-idf) |           dense-M2 | 0.7844 |   0.5926 |  0.7462 |    0.0433 |    0.6261 |      0.0191 |          False |
|                       Dense M2s | Dense (tf-idf) |          dense-M2s |   0.75 |    0.888 |  0.7453 |    0.0377 |    0.6193 |      0.0227 |          False |
|                        Dense GN | Dense (tf-idf) |           dense-GN | 0.6719 |   0.0305 |  0.6569 |    0.5588 |    0.4956 |      0.4432 |          False |
|                  Dense-SIF M1 ★ |  Dense (SIF) ★ |       dense-sif-M1 | 0.7562 |        1 |  0.7481 |    0.0159 |    0.6225 |      0.0052 |          False |
|                  Dense-SIF M2 ★ |  Dense (SIF) ★ |       dense-sif-M2 | 0.7781 |   0.6897 |  0.7472 |    0.0264 |    0.6238 |      0.0127 |          False |
|                 Dense-SIF M2s ★ |  Dense (SIF) ★ |      dense-sif-M2s | 0.7656 |   0.9357 |  0.7469 |    0.0202 |    0.6185 |      0.0134 |          False |
|                  Dense-SIF GN ★ |  Dense (SIF) ★ |       dense-sif-GN |    0.7 |   0.0943 |  0.6653 |    0.7244 |    0.5162 |       0.816 |          False |
|             QE M1 (m=20, λ=1.0) |             QE |     qe-M1-m20-l1.0 |   0.75 |   0.8885 |  0.7359 |    0.0525 |     0.606 |      0.0485 |          False |
|             QE M2 (m=20, λ=1.0) |             QE |     qe-M2-m20-l1.0 | 0.7844 |   0.6224 |  0.7519 |    0.0218 |    0.6362 |      0.0051 |          False |
|             QE GN (m=20, λ=0.5) |             QE |     qe-GN-m20-l0.5 | 0.6406 |   0.0112 |  0.6741 |    0.8867 |    0.4989 |       0.488 |          False |
|          QE M2s (m=20, λ=1.0) ★ |             QE |    qe-M2s-m20-l1.0 |    0.8 |   0.3745 |  0.7472 |    0.0236 |    0.6366 |      0.0048 |          False |
|               Hybrid M1 (α=0.0) |  Linear hybrid |        hyb-M1-a0.0 | 0.7688 |   0.8845 |  0.7484 |     0.022 |    0.6292 |      0.0076 |          False |
|               Hybrid M2 (α=0.0) |  Linear hybrid |        hyb-M2-a0.0 | 0.7844 |   0.5926 |  0.7462 |    0.0433 |    0.6261 |      0.0191 |          False |
|               Hybrid GN (α=0.4) |  Linear hybrid |        hyb-GN-a0.4 | 0.7594 |        1 |     0.7 |    0.2789 |    0.5419 |      0.4877 |          False |
|            Hybrid M2s (α=0.0) ★ |  Linear hybrid |       hyb-M2s-a0.0 |   0.75 |    0.888 |  0.7453 |    0.0377 |    0.6193 |      0.0227 |          False |
|                          RRF M1 |            RRF |             rrf-M1 | 0.8125 |   0.0524 |  0.7241 |    0.0054 |    0.5856 |      0.0029 |          False |
|                          RRF M2 |            RRF |             rrf-M2 | 0.7781 |   0.7091 |  0.7197 |     0.013 |    0.5804 |      0.0139 |          False |
|                          RRF GN |            RRF |             rrf-GN | 0.7594 |        1 |  0.6687 |    0.6234 |    0.5157 |        0.66 |          False |
|                       RRF M2s ★ |            RRF |            rrf-M2s |  0.775 |    0.773 |  0.7163 |     0.015 |    0.5752 |        0.02 |          False |
|          BM25 (phrase tokens) ★ |      Phrases ★ |            bm25-ph | 0.7437 |   0.6462 |  0.6681 |    0.5189 |    0.5111 |      0.4156 |          False |
|           Dense M1p (phrases) ★ |      Phrases ★ |       dense-ph-M1p | 0.8125 |   0.1402 |  0.7969 |         0 |    0.6799 |           0 |           True |
|           Dense M2p (phrases) ★ |      Phrases ★ |       dense-ph-M2p | 0.8375 |   0.1224 |   0.805 |    0.0005 |    0.7056 |           0 |           True |
|            Dense GN (phrases) ★ |      Phrases ★ |        dense-ph-GN | 0.7188 |   0.3385 |  0.7203 |    0.1834 |    0.5556 |      0.4012 |          False |
| QE M1p (phrases, m=20, λ=0.5) ★ |      Phrases ★ | qe-ph-M1p-m20-l0.5 | 0.7531 |   0.9207 |  0.7325 |    0.0091 |    0.5895 |      0.0292 |          False |
| QE M2p (phrases, m=20, λ=1.0) ★ |      Phrases ★ | qe-ph-M2p-m20-l1.0 | 0.7625 |        1 |  0.7206 |    0.2286 |       0.6 |      0.0398 |          False |
|  QE GN (phrases, m=20, λ=0.5) ★ |      Phrases ★ |  qe-ph-GN-m20-l0.5 | 0.6938 |   0.1775 |   0.705 |    0.2969 |    0.5271 |      0.9365 |          False |
