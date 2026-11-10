|                          system |          group |                run |   P@10 |   p P@10 |   P@100 |   p P@100 |   MAP@100 |   p MAP@100 |   Holm MAP@100 |
|--------------------------------:|---------------:|-------------------:|-------:|---------:|--------:|----------:|----------:|------------:|---------------:|
|                          TF-IDF |        Lexical |              tfidf |    0.6 |   0.6334 |  0.6028 |    0.9335 |    0.4226 |      0.7156 |          False |
|                            BM25 |        Lexical |               bm25 | 0.5813 |          |  0.6019 |           |    0.4192 |             |          False |
|                        Dense M1 | Dense (tf-idf) |           dense-M1 | 0.6844 |   0.0206 |  0.6922 |    0.0034 |    0.5451 |      0.0003 |           True |
|                        Dense M2 | Dense (tf-idf) |           dense-M2 | 0.6812 |    0.034 |  0.7025 |    0.0018 |    0.5482 |      0.0012 |           True |
|                       Dense M2s | Dense (tf-idf) |          dense-M2s | 0.6656 |   0.0862 |  0.6928 |    0.0033 |    0.5363 |      0.0017 |           True |
|                        Dense GN | Dense (tf-idf) |           dense-GN | 0.6406 |   0.2105 |   0.625 |     0.569 |    0.4612 |      0.2806 |          False |
|                  Dense-SIF M1 ★ |  Dense (SIF) ★ |       dense-sif-M1 |    0.7 |    0.009 |  0.6944 |    0.0021 |    0.5469 |      0.0003 |           True |
|                  Dense-SIF M2 ★ |  Dense (SIF) ★ |       dense-sif-M2 | 0.6813 |   0.0249 |  0.7031 |    0.0009 |    0.5451 |      0.0005 |           True |
|                 Dense-SIF M2s ★ |  Dense (SIF) ★ |      dense-sif-M2s |  0.675 |    0.039 |  0.7009 |    0.0007 |    0.5403 |      0.0006 |           True |
|                  Dense-SIF GN ★ |  Dense (SIF) ★ |       dense-sif-GN | 0.6719 |    0.043 |  0.6275 |    0.5174 |    0.4668 |      0.2135 |          False |
|             QE M1 (m=20, λ=1.0) |             QE |     qe-M1-m20-l1.0 | 0.7188 |   0.0014 |  0.6647 |    0.0167 |    0.5353 |      0.0016 |           True |
|             QE M2 (m=20, λ=1.0) |             QE |     qe-M2-m20-l1.0 | 0.7063 |   0.0158 |  0.6669 |    0.0382 |    0.5229 |      0.0133 |          False |
|             QE GN (m=20, λ=0.5) |             QE |     qe-GN-m20-l0.5 | 0.5844 |        1 |  0.6119 |    0.7171 |    0.4212 |      0.9515 |          False |
|          QE M2s (m=20, λ=1.0) ★ |             QE |    qe-M2s-m20-l1.0 | 0.7281 |    0.008 |  0.6703 |     0.033 |    0.5261 |      0.0099 |          False |
|               Hybrid M1 (α=0.0) |  Linear hybrid |        hyb-M1-a0.0 | 0.6844 |   0.0206 |  0.6922 |    0.0034 |    0.5451 |      0.0003 |           True |
|               Hybrid M2 (α=0.0) |  Linear hybrid |        hyb-M2-a0.0 | 0.6812 |    0.034 |  0.7025 |    0.0018 |    0.5482 |      0.0012 |           True |
|               Hybrid GN (α=0.4) |  Linear hybrid |        hyb-GN-a0.4 | 0.6687 |   0.0278 |  0.6409 |    0.0666 |    0.4713 |      0.0208 |          False |
|            Hybrid M2s (α=0.0) ★ |  Linear hybrid |       hyb-M2s-a0.0 | 0.6656 |   0.0862 |  0.6928 |    0.0033 |    0.5363 |      0.0017 |           True |
|                          RRF M1 |            RRF |             rrf-M1 | 0.6656 |   0.0086 |  0.6453 |    0.0062 |    0.4779 |      0.0006 |           True |
|                          RRF M2 |            RRF |             rrf-M2 | 0.6781 |   0.0075 |  0.6538 |    0.0011 |    0.4814 |      0.0002 |           True |
|                          RRF GN |            RRF |             rrf-GN |   0.65 |    0.042 |  0.6147 |    0.5619 |    0.4396 |      0.2704 |          False |
|                       RRF M2s ★ |            RRF |            rrf-M2s | 0.6438 |   0.1282 |  0.6466 |    0.0061 |    0.4758 |      0.0016 |           True |
|          BM25 (phrase tokens) ★ |      Phrases ★ |            bm25-ph | 0.6312 |   0.0602 |  0.6044 |    0.8573 |    0.4253 |      0.7261 |          False |
|           Dense M1p (phrases) ★ |      Phrases ★ |       dense-ph-M1p | 0.7375 |   0.0006 |  0.7453 |         0 |    0.6085 |           0 |           True |
|           Dense M2p (phrases) ★ |      Phrases ★ |       dense-ph-M2p | 0.7594 |   0.0006 |   0.765 |         0 |    0.6265 |           0 |           True |
|            Dense GN (phrases) ★ |      Phrases ★ |        dense-ph-GN | 0.6937 |   0.0162 |  0.6853 |    0.0125 |    0.5196 |      0.0117 |          False |
| QE M1p (phrases, m=20, λ=0.5) ★ |      Phrases ★ | qe-ph-M1p-m20-l0.5 | 0.6656 |   0.0479 |    0.66 |    0.0016 |     0.507 |      0.0009 |           True |
| QE M2p (phrases, m=20, λ=1.0) ★ |      Phrases ★ | qe-ph-M2p-m20-l1.0 | 0.6875 |    0.033 |  0.6491 |    0.0623 |    0.4914 |      0.0286 |          False |
|  QE GN (phrases, m=20, λ=0.5) ★ |      Phrases ★ |  qe-ph-GN-m20-l0.5 | 0.6188 |   0.4901 |  0.6262 |    0.3231 |    0.4356 |      0.5883 |          False |
