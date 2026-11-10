> Earlier working notes from the first experiment run. The final methods, measurements, and interpretation are in [the report](../IRS_HW1_22601496.pdf).

# CS533 Assignment 1: Word Embeddings, Semantic Drift, and Retrieval Across Two Decades of News

**Part 4: Evaluation and analysis**, followed by the **bonus items**

Mohammadshayan Shabani (22601496) · CS533 · m.shabani@bilkent.edu.tr · Assignment No. 1

---

`python src/main.py part4` evaluates every run of Part 3 and of the phrase bonus (`python src/main.py phrases`, run before it). It produces every number below in about **1.5 minutes** on the Apple M1 Pro of Parts 2–3. Outputs:
* the tables and figures of this report, in `results/part4/`;
* per-query metrics of every run, in `data/eval/`;
* a TREC run file (`qid Q0 docno rank score tag`, top 100) **for every run of the 4.2 tables**, in `runs/<test set>/`.

Tables and figures continue the numbering of the earlier reports. Systems marked **★** are bonus items, which are explained in the Bonus section at the end.

**Test sets and query counts.** Every test uses all queries of its set: **KI1: 1,000 queries on C1**, **KI2: 1,000 on C2**, **T-C1: 32 on C1**, **T-C2: 32 on C2**. Every query is averaged in, and a query for which a run retrieves nothing scores 0. With only 32 topic queries the tests on T-C1/T-C2 have **low statistical power**. A difference of several MAP points can be non-significant, and we say so wherever it matters.

---

## 4.1 Metrics and their check

Our metrics follow the definitions of Appendix B (`src/part4/metrics.py`):
* **Known-item:** MRR@10 (RR = 1/r if the target is at rank r ≤ 10, else 0), Success@1, Success@10, and Recall@100 = Success@100.
* **Topic:** P@10, P@100, and MAP@100, where **AP@100 = (1 / min(R, 100)) Σ_{i≤100} P@i · rel_i**. The denominator is min(R, 100), not the number of relevant documents retrieved.

We checked them on the BM25 run of every test set against **`pytrec_eval`** (the Python binding of `trec_eval`; `src/part4/refcheck.py`). Two known differences between the tools are handled explicitly:
* `trec_eval` re-sorts each run by score and breaks ties by docno, ignoring our rank column. We pass score = 1000 − rank, so it evaluates exactly our ranking. Without this, exactly tied BM25 scores would be re-ordered.
* `trec_eval` has no "RR@10", so we compare MRR@10 with `recip_rank` computed on the run cut to its top 10.

**Table 34. Largest per-query absolute difference between our metrics and `pytrec_eval` on the BM25 runs** (`metric_check.md`)

| Test set (queries) | MRR@10 | Success@1 | Success@10 | Recall@100 | P@10 | P@100 | MAP@100 vs `map_cut.100` | MAP@100 vs `map_cut.100` × R / min(R,100) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KI1 (1,000) | **0** | **0** | **0** | **0** | | | | |
| KI2 (1,000) | **0** | **0** | **0** | **0** | | | | |
| T-C1 (32) | | | | | **0** | **0** | 0.761 | **3.3 × 10⁻¹⁶** |
| T-C2 (32) | | | | | **0** | **0** | 0.931 | **4.4 × 10⁻¹⁶** |

All metrics agree exactly, with one expected exception. `trec_eval`'s `map_cut.100` divides by **R**, the number of all relevant documents, which runs into the thousands for a topic. Appendix B divides by **min(R, 100)**. For a topic with R = 5,000, `trec_eval`'s value is 50 × smaller, hence the raw difference of up to 0.93. After rescaling `trec_eval`'s value by R / min(R, 100), the largest difference is **4.4 × 10⁻¹⁶**, i.e. floating-point rounding. The **largest per-query absolute difference is therefore 0** for every metric except MAP@100, where it is 4 × 10⁻¹⁶ once the two definitions are aligned. Without the min, MAP@100 would be close to 0 for every topic and would mean nothing.

---

## 4.2 Main results

Each table lists all required systems: TF-IDF, BM25, Dense (M1, M2, M2s, GN), QE (M1, M2, GN) and the linear hybrid and RRF (M1, M2, GN). It also lists the bonus systems: SIF, M2s in QE/hybrid/RRF, the query-dependent hybrid, and the phrase runs. **QE and the linear hybrid use the settings selected on P1 in 4.3**, separately for known-item and topic queries (shown in brackets).

**Significance.** Each cell is compared with BM25 on the same queries using the paired randomisation test of Appendix B: 10,000 random sign flips of the per-query differences, two-sided, p = fraction of flips with |mean| ≥ the observed |mean|. A random seed is fixed, and the test is implemented in `src/part4/significance.py`. **▲ / ▼ = significantly better / worse than BM25 (p < 0.05)** on that metric. The tests use **1,000 queries (KI1, KI2) or 32 queries (T-C1, T-C2)**. A table runs many tests, so for the primary metric (MRR@10 / MAP@100) we also give the exact p-value and the result after a **Holm–Bonferroni correction** over the rows of the table. A difference marked ▲/▼ but "n.s." after Holm should be read with care.

**Table 35. KI1 on C1** (1,000 queries; `main_KI1.md`)

|                         system |                    group |   MRR@10 |   Success@1 |   Success@10 |   Recall@100 |   p (MRR@10) |   Holm (MRR@10) |
|-------------------------------:|-------------------------:|---------:|------------:|-------------:|-------------:|-------------:|----------------:|
|                         TF-IDF |                  Lexical |  0.7559▼ |     0.6670▼ |      0.8990▼ |       0.9650 |      <0.0001 |            sig. |
|                           BM25 |                  Lexical |   0.8301 |      0.7550 |       0.9340 |       0.9690 |            – |               – |
|                       Dense M1 |           Dense (tf-idf) |  0.6024▼ |     0.5120▼ |      0.7760▼ |      0.8910▼ |      <0.0001 |            sig. |
|                       Dense M2 |           Dense (tf-idf) |  0.6131▼ |     0.5330▼ |      0.7810▼ |      0.8870▼ |      <0.0001 |            sig. |
|                      Dense M2s |           Dense (tf-idf) |  0.5732▼ |     0.4870▼ |      0.7450▼ |      0.8650▼ |      <0.0001 |            sig. |
|                       Dense GN |           Dense (tf-idf) |  0.5934▼ |     0.5110▼ |      0.7520▼ |      0.8850▼ |      <0.0001 |            sig. |
|                 Dense-SIF M1 ★ |            Dense (SIF) ★ |  0.6048▼ |     0.5190▼ |      0.7690▼ |      0.8850▼ |      <0.0001 |            sig. |
|                 Dense-SIF M2 ★ |            Dense (SIF) ★ |  0.6071▼ |     0.5260▼ |      0.7670▼ |      0.8880▼ |      <0.0001 |            sig. |
|                Dense-SIF M2s ★ |            Dense (SIF) ★ |  0.5696▼ |     0.4850▼ |      0.7320▼ |      0.8650▼ |      <0.0001 |            sig. |
|                 Dense-SIF GN ★ |            Dense (SIF) ★ |  0.5917▼ |     0.5120▼ |      0.7550▼ |      0.8720▼ |      <0.0001 |            sig. |
|             QE M1 (m=5, λ=0.5) |                       QE |  0.8261▼ |      0.7500 |       0.9300 |       0.9700 |       0.0125 |            n.s. |
|             QE M2 (m=5, λ=0.5) |                       QE |   0.8297 |      0.7540 |       0.9330 |       0.9700 |       0.7953 |            n.s. |
|            QE GN (m=10, λ=0.5) |                       QE |   0.8291 |      0.7560 |       0.9300 |       0.9680 |       0.6730 |            n.s. |
|          QE M2s (m=5, λ=0.5) ★ |                       QE |   0.8292 |      0.7550 |       0.9330 |       0.9680 |       0.4533 |            n.s. |
|              Hybrid M1 (α=0.8) |            Linear hybrid |   0.8305 |      0.7560 |       0.9380 |       0.9730 |       0.8687 |            n.s. |
|              Hybrid M2 (α=0.8) |            Linear hybrid |   0.8308 |      0.7570 |       0.9360 |       0.9730 |       0.8057 |            n.s. |
|              Hybrid GN (α=0.9) |            Linear hybrid |   0.8328 |      0.7580 |       0.9360 |       0.9730 |       0.0539 |            n.s. |
|           Hybrid M2s (α=0.9) ★ |            Linear hybrid |   0.8307 |      0.7560 |       0.9340 |       0.9710 |       0.7121 |            n.s. |
|                         RRF M1 |                      RRF |  0.7069▼ |     0.6190▼ |      0.8620▼ |       0.9750 |      <0.0001 |            sig. |
|                         RRF M2 |                      RRF |  0.7115▼ |     0.6220▼ |      0.8710▼ |       0.9730 |      <0.0001 |            sig. |
|                         RRF GN |                      RRF |  0.7173▼ |     0.6250▼ |      0.8940▼ |       0.9740 |      <0.0001 |            sig. |
|                      RRF M2s ★ |                      RRF |  0.6928▼ |     0.6060▼ |      0.8570▼ |       0.9720 |      <0.0001 |            sig. |
|              Hybrid M1, α(q) ★ | Query-dependent hybrid ★ |  0.8252▼ |      0.7480 |       0.9330 |       0.9680 |       0.0313 |            n.s. |
|              Hybrid M2, α(q) ★ | Query-dependent hybrid ★ |   0.8277 |      0.7530 |       0.9340 |       0.9700 |       0.4019 |            n.s. |
|              Hybrid GN, α(q) ★ | Query-dependent hybrid ★ |   0.8282 |      0.7500 |       0.9350 |       0.9740 |       0.4960 |            n.s. |
|             Hybrid M2s, α(q) ★ | Query-dependent hybrid ★ |  0.8234▼ |      0.7470 |       0.9290 |       0.9700 |       0.0239 |            n.s. |
|         BM25 (phrase tokens) ★ |                Phrases ★ |   0.8227 |      0.7520 |      0.9160▼ |      0.9470▼ |       0.1377 |            n.s. |
|          Dense M1p (phrases) ★ |                Phrases ★ |  0.5895▼ |     0.5070▼ |      0.7460▼ |      0.8640▼ |      <0.0001 |            sig. |
|          Dense M2p (phrases) ★ |                Phrases ★ |  0.6007▼ |     0.5220▼ |      0.7410▼ |      0.8670▼ |      <0.0001 |            sig. |
|           Dense GN (phrases) ★ |                Phrases ★ |  0.5351▼ |     0.4580▼ |      0.6960▼ |      0.8370▼ |      <0.0001 |            sig. |
| QE M1p (phrases, m=5, λ=0.5) ★ |                Phrases ★ |   0.8220 |      0.7520 |      0.9180▼ |      0.9490▼ |       0.1012 |            n.s. |
| QE M2p (phrases, m=5, λ=0.5) ★ |                Phrases ★ |   0.8222 |      0.7520 |      0.9150▼ |      0.9530▼ |       0.1094 |            n.s. |
| QE GN (phrases, m=20, λ=0.5) ★ |                Phrases ★ |   0.8273 |      0.7610 |      0.9200▼ |      0.9490▼ |       0.5833 |            n.s. |

**Table 36. KI2 on C2** (1,000 queries; `main_KI2.md`)

|                         system |                    group |   MRR@10 |   Success@1 |   Success@10 |   Recall@100 |   p (MRR@10) |   Holm (MRR@10) |
|-------------------------------:|-------------------------:|---------:|------------:|-------------:|-------------:|-------------:|----------------:|
|                         TF-IDF |                  Lexical |  0.6080▼ |     0.5200▼ |      0.7950▼ |      0.9170▼ |      <0.0001 |            sig. |
|                           BM25 |                  Lexical |   0.6767 |      0.6010 |       0.8270 |       0.9330 |            – |               – |
|                       Dense M1 |           Dense (tf-idf) |  0.4251▼ |     0.3380▼ |      0.6080▼ |      0.8280▼ |      <0.0001 |            sig. |
|                       Dense M2 |           Dense (tf-idf) |  0.4626▼ |     0.3730▼ |      0.6500▼ |      0.8520▼ |      <0.0001 |            sig. |
|                      Dense M2s |           Dense (tf-idf) |  0.4558▼ |     0.3740▼ |      0.6330▼ |      0.8360▼ |      <0.0001 |            sig. |
|                       Dense GN |           Dense (tf-idf) |  0.4218▼ |     0.3440▼ |      0.5890▼ |      0.7770▼ |      <0.0001 |            sig. |
|                 Dense-SIF M1 ★ |            Dense (SIF) ★ |  0.4338▼ |     0.3550▼ |      0.6030▼ |      0.8150▼ |      <0.0001 |            sig. |
|                 Dense-SIF M2 ★ |            Dense (SIF) ★ |  0.4869▼ |     0.4100▼ |      0.6460▼ |      0.8460▼ |      <0.0001 |            sig. |
|                Dense-SIF M2s ★ |            Dense (SIF) ★ |  0.4608▼ |     0.3810▼ |      0.6330▼ |      0.8310▼ |      <0.0001 |            sig. |
|                 Dense-SIF GN ★ |            Dense (SIF) ★ |  0.4304▼ |     0.3630▼ |      0.5890▼ |      0.7760▼ |      <0.0001 |            sig. |
|             QE M1 (m=5, λ=0.5) |                       QE |   0.6720 |      0.5990 |       0.8200 |       0.9360 |       0.1578 |            n.s. |
|             QE M2 (m=5, λ=0.5) |                       QE |  0.6674▼ |      0.5950 |      0.8130▼ |       0.9360 |       0.0263 |            n.s. |
|            QE GN (m=10, λ=0.5) |                       QE |   0.6770 |      0.6020 |       0.8300 |       0.9360 |       0.9336 |            n.s. |
|          QE M2s (m=5, λ=0.5) ★ |                       QE |  0.6631▼ |      0.5880 |      0.8090▼ |       0.9310 |       0.0013 |            sig. |
|              Hybrid M1 (α=0.8) |            Linear hybrid |   0.6732 |      0.5940 |       0.8300 |       0.9400 |       0.2834 |            n.s. |
|              Hybrid M2 (α=0.8) |            Linear hybrid |   0.6742 |      0.5980 |       0.8270 |      0.9420▲ |       0.4432 |            n.s. |
|              Hybrid GN (α=0.9) |            Linear hybrid |   0.6769 |      0.5980 |       0.8260 |      0.9390▲ |       0.9222 |            n.s. |
|           Hybrid M2s (α=0.9) ★ |            Linear hybrid |   0.6784 |      0.6030 |       0.8270 |       0.9380 |       0.3807 |            n.s. |
|                         RRF M1 |                      RRF |  0.5507▼ |     0.4650▼ |      0.7520▼ |       0.9390 |      <0.0001 |            sig. |
|                         RRF M2 |                      RRF |  0.5595▼ |     0.4770▼ |      0.7470▼ |       0.9410 |      <0.0001 |            sig. |
|                         RRF GN |                      RRF |  0.5700▼ |     0.4880▼ |      0.7560▼ |       0.9350 |      <0.0001 |            sig. |
|                      RRF M2s ★ |                      RRF |  0.5584▼ |     0.4760▼ |      0.7410▼ |      0.9440▲ |      <0.0001 |            sig. |
|              Hybrid M1, α(q) ★ | Query-dependent hybrid ★ |   0.6752 |      0.5960 |       0.8330 |       0.9350 |       0.5890 |            n.s. |
|              Hybrid M2, α(q) ★ | Query-dependent hybrid ★ |   0.6730 |      0.5950 |       0.8260 |       0.9320 |       0.2369 |            n.s. |
|              Hybrid GN, α(q) ★ | Query-dependent hybrid ★ |  0.6684▼ |      0.5900 |       0.8200 |       0.9360 |       0.0278 |            n.s. |
|             Hybrid M2s, α(q) ★ | Query-dependent hybrid ★ |   0.6721 |      0.5930 |       0.8270 |       0.9320 |       0.2133 |            n.s. |
|         BM25 (phrase tokens) ★ |                Phrases ★ |  0.6197▼ |     0.5450▼ |      0.7720▼ |      0.8690▼ |      <0.0001 |            sig. |
|          Dense M1p (phrases) ★ |                Phrases ★ |  0.3465▼ |     0.2830▼ |      0.4900▼ |      0.7100▼ |      <0.0001 |            sig. |
|          Dense M2p (phrases) ★ |                Phrases ★ |  0.4256▼ |     0.3460▼ |      0.5970▼ |      0.7930▼ |      <0.0001 |            sig. |
|           Dense GN (phrases) ★ |                Phrases ★ |  0.3597▼ |     0.2980▼ |      0.5030▼ |      0.6840▼ |      <0.0001 |            sig. |
| QE M1p (phrases, m=5, λ=0.5) ★ |                Phrases ★ |  0.6138▼ |     0.5400▼ |      0.7680▼ |      0.8720▼ |      <0.0001 |            sig. |
| QE M2p (phrases, m=5, λ=0.5) ★ |                Phrases ★ |  0.6158▼ |     0.5420▼ |      0.7690▼ |      0.8760▼ |      <0.0001 |            sig. |
| QE GN (phrases, m=20, λ=0.5) ★ |                Phrases ★ |  0.6263▼ |     0.5580▼ |      0.7700▼ |      0.8830▼ |      <0.0001 |            sig. |

**Table 37. T on C1** (32 queries; `main_T-C1.md`)

|                          system |          group |    P@10 |   P@100 |   MAP@100 |   p (MAP@100) |   Holm (MAP@100) |
|--------------------------------:|---------------:|--------:|--------:|----------:|--------------:|-----------------:|
|                          TF-IDF |        Lexical |  0.6000 |  0.6028 |    0.4226 |        0.7075 |             n.s. |
|                            BM25 |        Lexical |  0.5813 |  0.6019 |    0.4191 |             – |                – |
|                        Dense M1 | Dense (tf-idf) | 0.6844▲ | 0.6922▲ |   0.5451▲ |        0.0003 |             sig. |
|                        Dense M2 | Dense (tf-idf) | 0.6812▲ | 0.7025▲ |   0.5482▲ |        0.0013 |             sig. |
|                       Dense M2s | Dense (tf-idf) |  0.6656 | 0.6928▲ |   0.5363▲ |        0.0017 |             sig. |
|                        Dense GN | Dense (tf-idf) |  0.6406 |  0.6250 |    0.4612 |        0.2790 |             n.s. |
|                  Dense-SIF M1 ★ |  Dense (SIF) ★ | 0.7000▲ | 0.6944▲ |   0.5469▲ |        0.0002 |             sig. |
|                  Dense-SIF M2 ★ |  Dense (SIF) ★ | 0.6813▲ | 0.7031▲ |   0.5451▲ |        0.0005 |             sig. |
|                 Dense-SIF M2s ★ |  Dense (SIF) ★ | 0.6750▲ | 0.7009▲ |   0.5403▲ |        0.0006 |             sig. |
|                  Dense-SIF GN ★ |  Dense (SIF) ★ | 0.6719▲ |  0.6275 |    0.4668 |        0.2128 |             n.s. |
|             QE M1 (m=20, λ=1.0) |             QE | 0.7188▲ | 0.6647▲ |   0.5353▲ |        0.0015 |             sig. |
|             QE M2 (m=20, λ=1.0) |             QE | 0.7063▲ | 0.6669▲ |   0.5229▲ |        0.0129 |             n.s. |
|             QE GN (m=20, λ=0.5) |             QE |  0.5844 |  0.6116 |    0.4211 |        0.9506 |             n.s. |
|          QE M2s (m=20, λ=1.0) ★ |             QE | 0.7281▲ | 0.6706▲ |   0.5263▲ |        0.0093 |             n.s. |
|               Hybrid M1 (α=0.0) |  Linear hybrid | 0.6844▲ | 0.6922▲ |   0.5451▲ |        0.0003 |             sig. |
|               Hybrid M2 (α=0.0) |  Linear hybrid | 0.6812▲ | 0.7025▲ |   0.5482▲ |        0.0013 |             sig. |
|               Hybrid GN (α=0.4) |  Linear hybrid | 0.6687▲ |  0.6412 |   0.4714▲ |        0.0200 |             n.s. |
|            Hybrid M2s (α=0.0) ★ |  Linear hybrid |  0.6656 | 0.6928▲ |   0.5363▲ |        0.0017 |             sig. |
|                          RRF M1 |            RRF | 0.6656▲ | 0.6450▲ |   0.4773▲ |        0.0005 |             sig. |
|                          RRF M2 |            RRF | 0.6781▲ | 0.6541▲ |   0.4814▲ |        0.0002 |             sig. |
|                          RRF GN |            RRF | 0.6500▲ |  0.6144 |    0.4391 |        0.2776 |             n.s. |
|                       RRF M2s ★ |            RRF |  0.6438 | 0.6466▲ |   0.4758▲ |        0.0016 |             sig. |
|          BM25 (phrase tokens) ★ |      Phrases ★ |  0.6031 |  0.6081 |    0.4332 |        0.3139 |             n.s. |
|           Dense M1p (phrases) ★ |      Phrases ★ | 0.7562▲ | 0.7512▲ |   0.6147▲ |       <0.0001 |             sig. |
|           Dense M2p (phrases) ★ |      Phrases ★ | 0.7531▲ | 0.7781▲ |   0.6412▲ |       <0.0001 |             sig. |
|            Dense GN (phrases) ★ |      Phrases ★ | 0.6812▲ | 0.6869▲ |   0.5226▲ |        0.0087 |             n.s. |
| QE M1p (phrases, m=10, λ=1.0) ★ |      Phrases ★ | 0.7063▲ | 0.6797▲ |   0.5382▲ |       <0.0001 |             sig. |
| QE M2p (phrases, m=20, λ=1.0) ★ |      Phrases ★ | 0.7281▲ | 0.6688▲ |   0.5204▲ |       <0.0001 |             sig. |
|  QE GN (phrases, m=20, λ=0.5) ★ |      Phrases ★ |  0.6188 |  0.6312 |    0.4415 |        0.4447 |             n.s. |

**Table 38. T on C2** (32 queries; `main_T-C2.md`)

|                          system |          group |    P@10 |   P@100 |   MAP@100 |   p (MAP@100) |   Holm (MAP@100) |
|--------------------------------:|---------------:|--------:|--------:|----------:|--------------:|-----------------:|
|                          TF-IDF |        Lexical | 0.7094▼ |  0.6697 |    0.5171 |        0.6175 |             n.s. |
|                            BM25 |        Lexical |  0.7594 |  0.6772 |    0.5240 |             – |                – |
|                        Dense M1 | Dense (tf-idf) |  0.7688 | 0.7484▲ |   0.6292▲ |        0.0061 |             n.s. |
|                        Dense M2 | Dense (tf-idf) |  0.7844 | 0.7462▲ |   0.6261▲ |        0.0175 |             n.s. |
|                       Dense M2s | Dense (tf-idf) |  0.7500 | 0.7453▲ |   0.6193▲ |        0.0213 |             n.s. |
|                        Dense GN | Dense (tf-idf) | 0.6719▼ |  0.6569 |    0.4956 |        0.4481 |             n.s. |
|                  Dense-SIF M1 ★ |  Dense (SIF) ★ |  0.7562 | 0.7481▲ |   0.6225▲ |        0.0049 |             n.s. |
|                  Dense-SIF M2 ★ |  Dense (SIF) ★ |  0.7781 | 0.7472▲ |   0.6238▲ |        0.0114 |             n.s. |
|                 Dense-SIF M2s ★ |  Dense (SIF) ★ |  0.7656 | 0.7469▲ |   0.6185▲ |        0.0130 |             n.s. |
|                  Dense-SIF GN ★ |  Dense (SIF) ★ |  0.7000 |  0.6653 |    0.5162 |        0.8229 |             n.s. |
|             QE M1 (m=20, λ=1.0) |             QE |  0.7500 | 0.7362▲ |   0.6062▲ |        0.0477 |             n.s. |
|             QE M2 (m=20, λ=1.0) |             QE |  0.7844 | 0.7519▲ |   0.6362▲ |        0.0046 |             n.s. |
|             QE GN (m=20, λ=0.5) |             QE | 0.6406▼ |  0.6741 |    0.4989 |        0.4961 |             n.s. |
|          QE M2s (m=20, λ=1.0) ★ |             QE |  0.8000 | 0.7475▲ |   0.6367▲ |        0.0047 |             n.s. |
|               Hybrid M1 (α=0.0) |  Linear hybrid |  0.7688 | 0.7484▲ |   0.6292▲ |        0.0061 |             n.s. |
|               Hybrid M2 (α=0.0) |  Linear hybrid |  0.7844 | 0.7462▲ |   0.6261▲ |        0.0175 |             n.s. |
|               Hybrid GN (α=0.4) |  Linear hybrid |  0.7594 |  0.6997 |    0.5418 |        0.4745 |             n.s. |
|            Hybrid M2s (α=0.0) ★ |  Linear hybrid |  0.7500 | 0.7453▲ |   0.6193▲ |        0.0213 |             n.s. |
|                          RRF M1 |            RRF |  0.8125 | 0.7238▲ |   0.5854▲ |        0.0025 |             n.s. |
|                          RRF M2 |            RRF |  0.7781 | 0.7194▲ |   0.5801▲ |        0.0132 |             n.s. |
|                          RRF GN |            RRF |  0.7594 |  0.6687 |    0.5156 |        0.6714 |             n.s. |
|                       RRF M2s ★ |            RRF |  0.7750 | 0.7153▲ |   0.5744▲ |        0.0196 |             n.s. |
|          BM25 (phrase tokens) ★ |      Phrases ★ |  0.7281 |  0.6669 |    0.5041 |        0.4736 |             n.s. |
|           Dense M1p (phrases) ★ |      Phrases ★ |  0.7937 | 0.7788▲ |   0.6495▲ |        0.0001 |             sig. |
|           Dense M2p (phrases) ★ |      Phrases ★ | 0.8562▲ | 0.8103▲ |   0.7061▲ |       <0.0001 |             sig. |
|            Dense GN (phrases) ★ |      Phrases ★ |  0.7031 |  0.7053 |    0.5484 |        0.5005 |             n.s. |
| QE M1p (phrases, m=10, λ=1.0) ★ |      Phrases ★ |  0.7750 | 0.7628▲ |   0.6364▲ |        0.0001 |             sig. |
| QE M2p (phrases, m=20, λ=1.0) ★ |      Phrases ★ |  0.8250 | 0.7688▲ |   0.6517▲ |       <0.0001 |             sig. |
|  QE GN (phrases, m=20, λ=0.5) ★ |      Phrases ★ |  0.6906 |  0.6872 |    0.5088 |        0.6913 |             n.s. |

**What the tables say.**

* **Known-item search is a lexical task, and nothing beats BM25 significantly.** BM25 reaches MRR@10 = 0.830 on KI1 and 0.677 on KI2. TF-IDF is significantly worse: without length normalisation and saturation it over-rewards long documents. **Dense retrieval alone is far worse** on both sets (KI1: 0.57–0.61; KI2: 0.42–0.49). The query is an editor's keyword string chosen to identify one article, so exact matches of rare names (*strzok, gabbard, scherzer*) are exactly what is needed. An averaged embedding smooths those names into a topical centroid, and every other article on the same topic becomes a competitor. **The tuned hybrids (α = 0.8–0.9) and QE (m = 5, λ = 0.5) are statistically indistinguishable from BM25** (best: Hybrid M2s on KI2, 0.678 vs 0.677, p = 0.38). They add a little recall: Recall@100 rises from 0.933 to 0.942 with Hybrid M2, significant before correction. RRF is the clearest case: it **raises Recall@100** (up to 0.944 on KI2), but its **MRR@10 collapses** (0.55–0.57 on KI2). RRF gives the dense ranker's top documents the same weight as BM25's top documents. That is harmless for recall but costly at the top, because the dense top-1 is usually wrong for known-item queries.
* **Topic search is a semantic task, and dense retrieval wins clearly.** On T-C1, dense M1/M2/M2s raise **MAP@100 from 0.419 (BM25) to 0.536–0.548** (p ≤ 0.002, significant even after Holm). On T-C2 they raise it from 0.524 to 0.619–0.629 (p = 0.006–0.02, not significant after Holm with only 32 queries). A one-word topic query ("africa", "economy") matches only articles that *contain* the word. Section-defined relevance, however, covers many articles that never use it (a story about Lagos is in world/africa). The centroid of a topic's vocabulary captures this, and BM25 cannot. Tuning therefore picks **α = 0** (dense only) for the NYT models: in this setting the hybrid *is* the dense retriever. **QE with M1, M2 or M2s also helps a lot** (T-C2 MAP 0.606–0.637) because it adds the topic's vocabulary to the BM25 query. **GN does not help on topics** (dense GN: 0.461 / 0.496; QE GN: no gain). Its general-web neighbours (Part 3.3: *heath, wellness, nutrition*) do not describe NYT sections, while the NYT models learned the vocabulary of the sections themselves.
* **SIF ★ vs tf-idf weighting:** very close. The largest differences are +0.024 MRR@10 for M2 on KI2 (0.487 vs 0.463) and +0.021 MAP@100 for GN on T-C2. For the NYT models on topics they are within ±0.007 MAP.
* **Which model?** On P2 test sets, the models trained on P2 text (M2, M2s) are the best dense models for known-item search. Section 4.4 tests this properly.

---

## 4.3 Tune on the past, test on the future

For each model and query type, the **QE setting (m, λ)** and the **hybrid weight α** were selected on the **P1 test set** (KI1 for known-item, T-C1 for topics) by the primary metric. They were then applied **unchanged** to P2 (KI2, T-C2) and compared with the best setting chosen on P2 itself (the "oracle"). Ties in the selection are broken by grid order. All grid values are in `tuning_grid_qe.md` and `tuning_grid_alpha.md`.

**Table 39. Selected settings and gap to the oracle on P2** (`tuning.md`)

| Query type | Method | Model | Selected on P1 | P2 score (selected) | Oracle on P2 | P2 score (oracle) | Gap |
|---|---|---|---|---:|---|---:|---:|
| known-item (MRR@10) | QE | M1 | m=5, λ=0.5 | 0.6720 | m=5, λ=0.5 | 0.6720 | 0 |
| | QE | M2 | m=5, λ=0.5 | 0.6674 | m=5, λ=0.5 | 0.6674 | 0 |
| | QE | GN | m=10, λ=0.5 | 0.6770 | m=5, λ=0.5 | 0.6801 | 0.0031 |
| | QE ★ | M2s | m=5, λ=0.5 | 0.6631 | m=5, λ=0.5 | 0.6631 | 0 |
| | Linear hybrid | M1 | α=0.8 | 0.6732 | α=0.9 | 0.6773 | 0.0041 |
| | Linear hybrid | M2 | α=0.8 | 0.6742 | α=0.9 | 0.6805 | 0.0064 |
| | Linear hybrid | GN | α=0.9 | 0.6769 | α=0.9 | 0.6769 | 0 |
| | Linear hybrid ★ | M2s | α=0.9 | 0.6784 | α=0.9 | 0.6784 | 0 |
| topic (MAP@100) | QE | M1 | m=20, λ=1.0 | 0.6062 | m=20, λ=0.5 | 0.6115 | 0.0053 |
| | QE | M2 | m=20, λ=1.0 | 0.6362 | m=20, λ=1.0 | 0.6362 | 0 |
| | QE | GN | m=20, λ=0.5 | 0.4989 | m=5, λ=0.5 | 0.5110 | 0.0121 |
| | QE ★ | M2s | m=20, λ=1.0 | 0.6367 | m=20, λ=0.5 | 0.6388 | 0.0021 |
| | Linear hybrid | M1 | α=0.0 | 0.6292 | α=0.0 | 0.6292 | 0 |
| | Linear hybrid | M2 | α=0.0 | 0.6261 | α=0.0 | 0.6261 | 0 |
| | Linear hybrid | GN | α=0.4 | 0.5418 | α=0.6 | 0.5455 | 0.0037 |
| | Linear hybrid ★ | M2s | α=0.0 | 0.6193 | α=0.0 | 0.6193 | 0 |
| | QE (phrases) ★ | M1p / M2p / GN | m=10 λ=1 / m=20 λ=1 / m=20 λ=0.5 | 0.636 / 0.652 / 0.509 | same | same | 0 |

![Figure 4](../results/part4/alpha_curves.png)

**Figure 4.** Linear-hybrid effectiveness against α (0 = dense only, 1 = BM25 only) on P1 (solid) and P2 (dashed). Left: MRR@10 on known-item queries. Right: MAP@100 on topic queries. The thin vertical lines mark the α selected on P1 (`results/part4/alpha_curves.png`).

**Tuning on the past works well here.** Every gap to the oracle is **at most 0.012**, and **9 of the 16 settings (QE and hybrid × 4 models × 2 query types) are exactly the P2 optimum**. Figure 4 shows why. The *shape* of the α curve is the same in both periods. Known-item: MRR rises steeply from α = 0 and plateaus from α ≈ 0.7, with the maximum at 0.8–0.9. Topics: MAP is highest at α = 0 for the NYT models and falls monotonically towards BM25. Only the *level* changes (KI2 is harder than KI1, and T-C2 is easier than T-C1). The optimum is set by the *query type*, which does not change over time, not by the period. The selected α is also robust because the curves are flat near their optimum (KI: 0.674 at α = 0.8 vs 0.681 at 0.9 for M2). The one model whose curve differs is **GN on topics**: it peaks at α = 0.4–0.6 in a shallow hump, because GN's dense run is weak on its own and only useful as a complement to BM25. The largest gap is QE with GN on topics (0.012), where all GN settings are poor and close together, so selection is essentially noise. Similarly, the QE grid prefers **conservative expansion for known-item queries (m = 5, λ = 0.5)** and **aggressive expansion for topics (m = 20, λ = 1.0)**, the same in both periods.

*Caveat.* The P1 rows of Tables 35 and 37 use settings selected on those same queries, so they are optimistic by construction. The P2 rows are a genuine out-of-time test.

---

## 4.4 Temporal generalisation

**Table 40. (Test period × model), primary metric, with the difference to BM25 on the same test set** (`temporal_table.md`; QE with its selected setting)

| | KI1 MRR@10 (Δ BM25) | KI2 MRR@10 (Δ BM25) | T-C1 MAP@100 (Δ BM25) | T-C2 MAP@100 (Δ BM25) |
|---|---:|---:|---:|---:|
| BM25 | 0.8301 | 0.6767 | 0.4191 | 0.5240 |
| Dense M1 | 0.6024 (−0.228) | 0.4251 (−0.252) | 0.5451 (+0.126) | 0.6292 (+0.105) |
| Dense M2 | **0.6131** (−0.217) | **0.4626 (−0.214)** | **0.5482** (+0.129) | 0.6261 (+0.102) |
| Dense M2s | 0.5732 (−0.257) | 0.4558 (−0.221) | 0.5363 (+0.117) | 0.6193 (+0.095) |
| Dense GN | 0.5934 (−0.237) | 0.4218 (−0.255) | 0.4612 (+0.042) | 0.4956 (−0.028) |
| QE M1 | 0.8261 (−0.004) | 0.6720 (−0.005) | **0.5353** (+0.116) | 0.6062 (+0.082) |
| QE M2 | **0.8297** (−0.000) | 0.6674 (−0.009) | 0.5229 (+0.104) | 0.6362 (+0.112) |
| QE GN | 0.8291 (−0.001) | **0.6770** (+0.000) | 0.4211 (+0.002) | 0.4989 (−0.025) |
| QE M2s ★ | 0.8292 (−0.001) | 0.6631 (−0.014) | 0.5263 (+0.107) | **0.6367** (+0.113) |

Raw scores cannot be compared across periods: KI2 is much harder than KI1 for *every* system, including model-free BM25 (0.830 → 0.677). As explained in Part 1, the P2 slugs are shorter and more abstract. We therefore compare models **within a test set** (paired tests on the same queries, Table 41) and use **Δ BM25** to separate the model effect from the difficulty of a period's queries.

**Table 41. Paired comparisons on the same queries** (`temporal_tests.md`; randomisation test, 10,000 flips)

| Question | Test set | A | B | A − B | p | Queries |
|---|---|---|---|---:|---:|---:|
| Does continued training (M2) lose anything on P1? | KI1 | Dense M2 | Dense M1 | **+0.0107** | 0.133 | 1,000 |
| | T-C1 | Dense M2 | Dense M1 | +0.0031 | 0.887 | 32 |
| Does M2 gain on P2? | **KI2** | Dense M2 | Dense M1 | **+0.0375** | **< 0.0001** | 1,000 |
| | T-C2 | Dense M2 | Dense M1 | −0.0031 | 0.910 | 32 |
| Continued (M2) vs from scratch (M2s) | **KI1** | Dense M2 | Dense M2s | **+0.0399** | **< 0.0001** | 1,000 |
| | KI2 | Dense M2 | Dense M2s | +0.0068 | 0.242 | 1,000 |
| | T-C1 / T-C2 | Dense M2 | Dense M2s | +0.012 / +0.007 | 0.070 / 0.277 | 32 |
| NYT model vs GN | KI2 | Dense M2 | Dense GN | **+0.0408** | **< 0.0001** | 1,000 |
| | T-C1 / T-C2 | Dense M1 | Dense GN | **+0.084 / +0.134** | **0.008 / < 0.0001** | 32 |
| QE with M2 vs QE with M1 | KI1 / KI2 | QE M2 | QE M1 | +0.004 / −0.005 | 0.040 / 0.184 | 1,000 |
| | T-C2 | QE M2 | QE M1 | +0.030 | 0.406 | 32 |

![Figure 5](../results/part4/per_year.png)

**Figure 5.** Dense-retrieval MRR@10 per publication year of the target, with BM25 shown to separate model effects from query difficulty. Left: KI2. Right: KI1 (which has queries only for 2005–06 and 2011–14, see Part 1). n = number of queries per year (`per_year_KI2.md`, `per_year_KI1.md`).

**Does each model do better on its own period?** For **known-item search, yes for the P2 models, and the effect is time-dependent.** On KI2, the models that saw P2 text (M2 0.463, M2s 0.456) beat M1 (0.425) and GN (0.422). M2 vs M1 is +0.037 (p < 0.0001), and M2 vs GN is +0.041 (p < 0.0001). Figure 5 shows *when* the gap opens. In **2015–2017, M1 is as good as M2** (per-year M2 − M1: +0.017, +0.014, −0.012). **From 2018 onwards M1 falls behind in every year** (+0.06, +0.08, +0.05, +0.04, +0.06, +0.04, +0.05 for 2018–2024). The early P2 years still use 2005–2014 vocabulary. Later years bring words M1 has never seen (*coronavirus, covid, tiktok*, new names) or whose meaning moved (Part 2): exactly the effect 4.5(a) isolates. On P1 (KI1) the P1 model is *not* better than M2 (M2 − M1 = +0.011, n.s.), because M2 is M1 plus more training (see below). GN, frozen in 2013 and trained on other text, is below M2 in every KI2 year except the partial 2025 (31 queries). **For topic queries there is no period effect.** M1 and M2 are within 0.003 MAP on both T-C1 and T-C2. Section-level vocabulary (*baseball, theater, europe*) is stable over time, which matches the control-word results of Part 2.

**Does continued training (M2) lose anything on P1?** **No.** On KI1, M2 is +0.011 MRR@10 above M1 (n.s.), and on T-C1 +0.003 (n.s.). The KI1 per-year curve (Figure 5, right) shows M2 within 0.004 of M1 in every year, and clearly better in 2005 (+0.048) and 2011 (+0.035). Catastrophic forgetting would show up as M2 < M1 on P1, and it does not happen. Three reasons:
1. M2 keeps all of M1's vocabulary, including the 20,843 P1 words that are rare in P2, whose vectors were barely updated (Part 2.2).
2. The stable core vocabulary, which carries most retrieval signal, hardly moves (median cos_cont = 0.74, Part 2.5).
3. The extra 30M tokens of news text improve the vectors of words that are frequent in both periods.

**How does M2 compare with M2s?** On **P2 they are equivalent** (KI2: +0.007, n.s.; T-C2: +0.007, n.s.). Continued training gives no advantage on the period both were trained on. On **P1, M2 is clearly better** (KI1: +0.040, p < 0.0001). M2s has never seen P1 text: it misses P1 names that became rare after 2014 (Part 3.2: OOV 4.9 % vs 2.9 %; *pettitte, tivo*). Continued training therefore gives **one model that is as good as a fresh P2 model on P2 and as good as (or better than) the P1 model on P1**, which is the best of both.

---

## 4.5 Per-query analysis

### (a) Queries with words that M1 does not know but M2 does

**113 of the 1,000 KI2 queries (11.3 %)** contain at least one retrieval token that is absent from M1's vocabulary but present in M2's. The most frequent are *coronavirus* (21 queries), *covid* (8), *tiktok* (4), *omicron* (3), *chatbot, houthis, zelensky, openai, brexit, gershkovich, macron* (2 each), and many new names (`a_new_words_list.md`).

**Table 42. Dense M1 vs M2 on the two groups of KI2 queries** (`a_new_words.md`; paired randomisation test within each group; unpaired permutation test for the difference between groups)

| Queries | n | BM25 | Dense M1 | Dense M2 | M2 − M1 | p (M2 vs M1) |
|---|---:|---:|---:|---:|---:|---:|
| with a new word | 113 | 0.6224 | **0.2708** | **0.4616** | **+0.1908** | **< 0.0001** |
| without | 887 | 0.6836 | 0.4448 | 0.4627 | +0.0179 | 0.015 |
| all | 1,000 | 0.6767 | 0.4251 | 0.4626 | +0.0375 | < 0.0001 |
| *difference of the gains between the groups* | | | | | *+0.173* | *< 0.0001* |
| Recall@100, with a new word | 113 | 0.929 | 0.681 | 0.841 | +0.159 | 0.0002 |
| Recall@100, without | 887 | 0.934 | 0.847 | 0.853 | +0.007 | 0.513 |

*Interpretation.* The new-word queries are where continued training pays off. **M2 improves MRR@10 by +0.19 on them (0.27 → 0.46), ten times its gain on the other queries (+0.018).** The difference between the two gains is highly significant. On these 113 queries, M1 has to embed the query *without* its most distinctive word. It drops *coronavirus* from "india lockdown coronavirus" and *gershkovich* from "trump evan gershkovich putin", and is left with generic words that match many articles. **More than half (57 %) of M2's total gain on KI2 (+0.037) comes from these 11 % of queries** (113 × 0.191 / 1,000 = 0.022). The remaining small gain (+0.018, p = 0.015) shows that M2 also represents *known* words better in P2 contexts (e.g. drifted words, below). BM25 does not depend on embeddings, and it is nearly as good on the two groups (0.62 vs 0.68). So the subset is not intrinsically "easy"; the gain is a model effect.

*Examples* (`a_new_words_examples.md`; target rank under M1 → M2; 0 = not in the top 100). *strzok* (11 → 1, "read peter strzok opening statement"), *gabbard* (46 → 1), *mnuchin* (20 → 1), *chatbot* (27 → 1, "vacation travel chatbot booking"), *kishida* (not retrieved → 1, "japan kishida ukraine"), *schnapps* (not retrieved → 1). M2 does not always win: 47 of the 113 queries improve, 7 get worse, and the rest are unchanged. For "kyrsten sinema senate seat republican mark lamb" (1 → 7), M1 without the name still found the target from *senate seat republican lamb*. M2's vectors for *kyrsten sinema* pull the query towards every Sinema story, and there are many.

### (b) Link to Part 2: queries with drifted words

We use Part 2's ten most drifted target words (*zoom, pence, ai, distancing, meta, booster, variant, lockdown, podcast, mask*). Because those are few, we also use a vocabulary-wide measure: the **query drift** = 1 − min cos_cont over the query's words known to both M1 and M2 (cos_cont as in Part 2.5).

**Table 43. Dense M1 vs M2 by drift** (KI2; `b_drift_KI2.md`, KI1 in `b_drift_KI1.md`)

| Group of KI2 queries | n | BM25 | Dense M1 | Dense M2 | M2 − M1 | p |
|---|---:|---:|---:|---:|---:|---:|
| contains a top-10 drifted word of Part 2 | 6 | 0.792 | 0.250 | 0.417 | +0.167 | 0.50 |
| all other queries | 994 | 0.676 | 0.426 | 0.463 | +0.037 | < 0.0001 |
| query drift Q1 (least, 0.08–0.29) | 250 | 0.682 | 0.387 | 0.435 | +0.048 | 0.001 |
| Q2 (0.29–0.34) | 250 | 0.675 | 0.436 | 0.471 | +0.035 | 0.025 |
| Q3 (0.34–0.43) | 250 | 0.738 | 0.513 | 0.549 | +0.036 | 0.024 |
| Q4 (most, 0.43–0.91) | 250 | 0.612 | 0.364 | 0.396 | +0.032 | 0.053 |

*Interpretation.* **Only 6 KI2 queries contain one of the ten most drifted words, and none of the KI1 queries do.** For these 6, M2 is clearly better on average (+0.17 MRR@10). All six move in M2's favour or stay equal: *ai* in "anthropic ai claude chatbot" (rank 30 → 2), *pence* in "mike pence afghanistan" (42 → 12), *lockdown* in "india lockdown coronavirus" (72 → 47). With n = 6, though, the difference is far from significant (p = 0.50), and we cannot claim an effect. The vocabulary-wide view gives a clear **negative result**. The M2 − M1 gain is about the same in every drift quartile (+0.03 to +0.05), and query drift does not correlate with the gain (Spearman ρ = −0.02, p = 0.55 on KI2; ρ = −0.01, p = 0.84 on KI1). Two reasons:
1. A query's *most* drifted word is usually a rare name, and Part 2.5 showed that the cosine drift of rare words is dominated by frequency noise rather than meaning change. So the quartiles mostly sort queries by how rare their rarest word is.
2. In a known-item query the drifted word is often not the decisive one. "mike pence afghanistan" is found through *afghanistan* and *mike* as much as through *pence*.

The genuine meaning changes found in Part 2 (zoom, ai, pence…) do matter for the queries that contain them, but they are too rare in our query sets to move averages. The *vocabulary* change of 4.5(a) is the effect that matters for retrieval.

### (c) Per-topic MAP@100 on C2: BM25, QE-M1, QE-M2

QE uses the topic setting selected in 4.3 (m = 20, λ = 1.0 for both models). Mean MAP@100: BM25 0.524, QE-M1 0.606, QE-M2 0.636. QE-M2 beats BM25 on 25 of the 32 topics. The full table, with all 20 expansion terms per model, is `c_topics_C2.md`.

**Table 44. Per-topic MAP@100 on C2** (sorted by QE-M2 − BM25; `c_topics_C2.md`)

| tid   | topic            |   BM25 |   QE M1 |   QE M2 |   QE M2 − BM25 |   QE M2 − QE M1 |
|:------|:-----------------|-------:|--------:|--------:|---------------:|----------------:|
| T09   | europe           |  0.339 |   0.766 |   0.921 |          0.582 |           0.155 |
| T01   | africa           |  0.283 |   0.766 |   0.751 |          0.469 |          -0.014 |
| T13   | golf             |  0.506 |   0.913 |   0.936 |          0.430 |           0.023 |
| T20   | music            |  0.479 |   0.594 |   0.909 |          0.430 |           0.315 |
| T08   | economy          |  0.299 |   0.610 |   0.692 |          0.393 |           0.082 |
| T21   | olympics         |  0.414 |   0.713 |   0.712 |          0.298 |          -0.001 |
| T27   | technology       |  0.547 |   0.619 |   0.843 |          0.295 |           0.224 |
| T04   | baseball         |  0.671 |   0.949 |   0.962 |          0.291 |           0.013 |
| T31   | travel           |  0.735 |   1.000 |   0.975 |          0.240 |          -0.025 |
| T11   | food             |  0.217 |   0.186 |   0.449 |          0.232 |           0.263 |
| T28   | television       |  0.127 |   0.133 |   0.317 |          0.191 |           0.184 |
| T26   | soccer           |  0.506 |   0.754 |   0.632 |          0.125 |          -0.122 |
| T15   | hockey           |  0.627 |   0.803 |   0.730 |          0.103 |          -0.073 |
| T03   | asia             |  0.277 |   0.473 |   0.376 |          0.099 |          -0.097 |
| T07   | dance            |  0.904 |   0.958 |   0.986 |          0.083 |           0.029 |
| T29   | tennis           |  0.870 |   0.943 |   0.918 |          0.048 |          -0.025 |
| T02   | art              |  0.860 |   0.913 |   0.905 |          0.046 |          -0.007 |
| T06   | books            |  0.877 |   0.729 |   0.915 |          0.038 |           0.186 |
| T19   | movies           |  0.386 |   0.755 |   0.422 |          0.036 |          -0.333 |
| T32   | weddings         |  0.718 |   0.584 |   0.754 |          0.036 |           0.170 |
| T14   | health           |  0.190 |   0.092 |   0.219 |          0.029 |           0.127 |
| T23   | politics         |  0.933 |   0.289 |   0.959 |          0.026 |           0.670 |
| T18   | middle east      |  0.268 |   0.159 |   0.277 |          0.009 |           0.118 |
| T12   | football         |  0.742 |   0.856 |   0.750 |          0.008 |          -0.105 |
| T05   | basketball       |  0.373 |   0.428 |   0.375 |          0.002 |          -0.053 |
| T10   | fashion          |  0.884 |   0.800 |   0.875 |         -0.009 |           0.075 |
| T22   | personal finance |  0.140 |   0.147 |   0.095 |         -0.045 |          -0.052 |
| T25   | science          |  0.313 |   0.158 |   0.232 |         -0.082 |           0.074 |
| T30   | theater          |  0.755 |   0.884 |   0.633 |         -0.121 |          -0.250 |
| T24   | real estate      |  0.676 |   0.616 |   0.537 |         -0.139 |          -0.079 |
| T16   | latin america    |  0.426 |   0.433 |   0.287 |         -0.139 |          -0.146 |
| T17   | media            |  0.426 |   0.375 |   0.012 |         -0.414 |          -0.363 |

**Table 45. The three topics where QE-M2 helps most and the three where it hurts most**, with the first 10 of their 20 expansion terms

| Topic | BM25 | QE-M1 | QE-M2 | QE-M1 expansion (first 10) | QE-M2 expansion (first 10) |
|---|---:|---:|---:|---|---|
| **europe** | 0.339 | 0.766 | **0.921** | asia, germany, european, britain, russia, europes, eu, africa, countries, italy | germany, asia, europes, britain, european, continent, **baltics**, eu, **poland**, brussels |
| **africa** | 0.283 | 0.766 | **0.751** | saharan, lesotho, africas, africans, marikana, durban, african, asia, uganda, lilongwe | african, saharan, africas, stellenbosch, **sahel**, lesotho, botswana, asia, **eswatini**, oceania |
| **golf** | 0.506 | 0.913 | **0.937** | baltusrol, troon, birkdale, tennis, pga, mickelson, muirfield, wequassett, kiawah, golfers | pga, hazeltine, golfers, bedminster, mickelson, troon, baltusrol, muirfield, **portrush, liv** |
| **media** | 0.426 | 0.375 | **0.012** | medias, mashable, sina, multichannel, hyperlocal, interactivecorp, chernin, digitas, gigaom, decoder | **social**, medias, weibo, **twitter**, gab, hyperpartisan, outlets, microblogging, microblog, **parler** |
| **latin america** | 0.426 | 0.433 | **0.287** | americas, ferrera, spaceport, bookexpo, europe, libertadores, wgn, jbs, africa, caribbean | centenario, americas, oceania, **gambinos**, africa, asia, ferrera, europe, **romani**, colombia |
| **real estate** | 0.676 | 0.616 | **0.537** | redfin, savills, appraiser, trulia, coldwell, realty, sjp, appraisers, brokers, property | transactions, commercial, savills, property, redfin, trulia, developer, **housewives**, wolffer, kamin |

*Where M2 helps.*
* **Geographic topics (*europe*, *africa*)** gain most, because the relevance is section-defined: articles in world/europe are about Germany, Poland, the Baltics and Brussels, and often never say "Europe". BM25 finds only articles containing *europe* (MAP 0.34). The expansion adds the countries and institutions the articles actually name. M2's list is the more current one: *baltics, poland, hungary, balkans* (the post-2015 EU and Ukraine-war coverage) vs M1's *estonia, latvias, overcapacity*. It wins over QE-M1 by +0.155 on *europe*. For *africa*, both models do equally well (0.77 vs 0.75), because African country names did not change.
* For ***golf***, the expansion adds the vocabulary of the sport: courses and players (*pga, mickelson, troon, baltusrol*). M2 adds the P2-specific *portrush* (2019 Open), *liv* (LIV Golf, 2022) and *dechambeau, koepka, mcilroy*, which are the names in 2015–2025 golf articles.

*Where M2 hurts.*
* ***media*** (business/media) is the clearest case of **semantic drift breaking QE** (0.426 → 0.012). In P2, *media* is dominated by "social media": M2's expansion is *social, twitter, weibo, gab, parler, microblogging*. These are frequent words that occur mostly in **technology** and **politics** articles (*social* occurs in 4,956 C2 documents, of which 966 are technology and 850 politics; *twitter* occurs in 1,902, of which only 104 are media). With λ = 1 and 20 terms they overwhelm the single original term, and the ranking fills with tech and politics stories. M1's expansion reflects the 2005–2014 business-of-media sense (*mashable, gigaom, interactivecorp, chernin*). It is not helpful either, but it is not misleading (0.375). The meaning of the *topic name* changed, while the section it labels did not.
* ***latin america*** suffers from the **multi-word centroid** problem of Part 3.3. The centroid of *latin* + *america* yields *gambinos, romani, reggaeton, chicano*: Latin-music and US-Latino culture, not the world/americas section. (The phrase bonus fixes exactly this; see the Bonus section.)
* ***real estate*** is the same problem plus noise: *real* + *estate* attracts *housewives* (The Real Housewives) and *executors* (an estate in law). The two-word topic is split into two common words with other senses.

*In general*, QE helps when the expansion lists the **sub-topics a section is made of** (countries for a region, players and venues for a sport). It hurts when the topic name is **ambiguous in the period** (*media*), or a **multi-word name** whose words mean something else separately. The most striking difference between the two models is ***politics***: QE-M1 0.289 vs QE-M2 0.959. M2's expansion contains *lerer* and *corasaniti*, names of NYT politics reporters. *lerer* occurs in 249 C2 documents, **all** in us/politics (the "On Politics with Lisa Lerer" newsletter), so these terms are near-perfect section markers. This "help" relies on an editorial artefact, not on semantics, and it would not transfer to another archive.

### (d) Known-item queries where the hybrid beats BM25, and where it loses

Hybrid = the tuned linear hybrid with M2 on KI2 (α = 0.8). Rank of the target under BM25 / hybrid / dense M2 (0 = not in the top 100); "terms" = how many query terms occur in the target (`d_hybrid_examples.md`).

**Table 46. Three wins and three losses of the hybrid vs BM25**

| Case | Query | BM25 | Hybrid | Dense | Terms | Target (headline + start) |
|---|---|---:|---:|---:|---:|---|
| win | new york knicks coach derek fisher | 4 | **1** | 1 | 4/6 | *Derek Fisher Says Knicks Were 'Much Better' Under Him* … |
| win | trump fundraising conviction | 3 | **1** | 2 | 2/3 | *Trump and R.N.C. Announce $141 Million Haul in May* … fueled in part by his criminal conviction … |
| win | swimming lions legged | 3 | **1** | 1 | 2/3 | *Why a 3-Legged Lion and His Brother Swam Across a Crocodile-Filled River* … |
| loss | frieze london fashion | **1** | 4 | 29 | 3/3 | *Has Frieze Become an Unofficial Fashion Week?* … |
| loss | max scherzer trade mets rangers | **1** | 3 | 0 | 5/5 | *The Mets Trade a Star and Embrace the Future* … Scherzer is headed to the Texas Rangers … |
| loss | harry potter tiktok | **1** | 3 | 52 | 3/3 | *'Harry Potter' and the Prisoners of Quarantine* … On TikTok … |

*Why the hybrid wins.* In all three wins the target **does not contain every query term**, so BM25's top places go to articles that match the words better but not the story:
* For "trump fundraising conviction" (target: 2/3 terms; the article says *haul*, not *fundraising*), BM25's first hit is "*Trump Considers Pardoning Muhammad Ali, Whose Conviction Was Already Overturned*". It matches *trump* + *conviction* exactly but is about something else. The dense score knows that *haul*, *R.N.C.* and *$141 million* are about fundraising, and lifts the target from 3 to 1.
* "swimming lions legged" is a vocabulary-mismatch case: the text says *swam* and *3-Legged*, while the slug says *swimming* and *legged*. BM25 prefers "*New Zealand's Sea Lions Are Back*", which contains *lions* and *swimming*-like contexts. The embedding links *swam* to *swimming*, and dense ranks the target first.
* For the Knicks query, BM25's first hit is an older article about the same coach. Both match the names, and the dense score breaks the tie towards the article whose overall content is about Fisher evaluating his tenure.

*Why it loses.* In all three losses BM25 already had the target at rank 1, and the target contains **all** query terms (3/3, 5/5, 3/3), so there is nothing left for semantics to fix. The dense component can only add **topical competitors**:
* "frieze london fashion": the dense run prefers other Frieze art-fair articles (target at dense rank 29), pushing the target to 4.
* "max scherzer trade mets rangers": dense does not find the target at all. Many Mets/Scherzer articles have nearly the same centroid, and the hybrid ranks an article about a Scherzer injury above it.
* "harry potter tiktok": the dense vector of the query is dominated by *Harry Potter*, so the dense list is full of Rowling and Potter stories (target at 52).

This is the general pattern of known-item search: **when all query terms are present, the exact match is the strongest evidence, and any semantic signal is noise.** With α = 0.8, the hybrid wins when the target paraphrases the slug and loses when the target matches it word for word, and the two roughly cancel (Table 36: 0.674 vs 0.677).

---

## 4.6 Takeaways

**When did semantic signals improve over lexical ones, and when not?**
* **They helped when relevance is broader than the query's words.** For **topic queries**, where relevance is a whole newspaper section, dense retrieval and QE with NYT-trained embeddings improved MAP@100 by **+0.10 to +0.13** over BM25 (significant on C1 even after Holm, and with p ≤ 0.02 on C2), and phrase-aware embeddings by up to +0.18 (Bonus). The embeddings supply the section's vocabulary (countries for *europe*, players for *golf*) that a one-word query cannot.
* **They did not help when the query is a precise lexical fingerprint.** For **known-item queries** (editors' slugs), BM25 was never beaten significantly. Dense retrieval alone lost about 0.22 MRR@10. QE, the tuned hybrid and our query-dependent α at best tied BM25, and RRF traded precision for recall. The few genuine wins are paraphrase cases (*swam*/*swimming*), and they are offset by losses where the semantic signal adds topical competitors.
* **The decade of training mattered, but only where the vocabulary changed.** On 2015–2025 known-item queries, models that saw P2 text were significantly better than M1 and GN (+0.04 MRR@10). The gain is concentrated in queries with new words (+0.19 on the 11 % of queries with words M1 never saw) and in the later years (from 2018). On topics, and on P1, the decade did not matter. Generic pretrained embeddings (GN) were the weakest choice for this archive. They do not know its entities or its newer vocabulary, and their lower-case lookup often gives the wrong sense (Part 2.6).
* **Semantic drift can hurt.** QE-M2 destroyed the *media* topic (0.43 → 0.01), because "media" now means social media. Multi-word topic names break averaged embeddings unless phrases are modelled (*latin america*, *real estate*).

**What would I deploy?**
1. **For a keyword search box over a news archive: BM25**, possibly with a light semantic re-ranking (the tuned linear hybrid with a high BM25 weight, α ≈ 0.8–0.9). It ties BM25 at the top, slightly improves recall (Recall@100 +0.01), and protects against vocabulary mismatch. Users of a search box type distinctive words and expect documents that contain them. BM25 is also about 12 × cheaper per query (Part 3.5). I would not use pure dense retrieval or RRF for this, as both clearly hurt precision at the top.
2. **For a "more articles on this topic" feature: dense retrieval with an in-domain embedding** (M2-style, continuously trained, ideally phrase-aware as in the bonus). The feature asks for topical similarity, not word overlap, and that is where averaged embeddings beat BM25 by 10–18 MAP points. An archive-specific model clearly beats a generic one (+0.13 MAP over GN on T-C2). I would add a lexical safeguard (α ≈ 0.2 or QE with few terms) for topics whose names are ambiguous in the current period (*media*).

**How often would I retrain the embeddings, and how would I decide?**
* **Strategy: continued training**, not retraining from scratch. M2 was as good as a fresh P2 model on P2 (n.s. difference), lost nothing on the old period, and was clearly better than the from-scratch model on old articles (+0.04 on KI1). One model can serve the whole archive.
* **Frequency: roughly once a year**, plus an extra run after major events. In our data M1 became measurably worse on new articles about 3–4 years after its training data ended (from 2018). The trigger is the arrival of new vocabulary (*coronavirus*, *covid*, *tiktok*), which happens abruptly with events. Continued training is cheap (about 4 minutes for 30M tokens on a laptop, Part 2).
* **Decision criteria**, monitored on recent queries and documents:
  1. the **OOV rate** of recent queries (M1's rose from 3 % to 6 % on P2 queries, and 11 % of queries contained an unknown word);
  2. the **number of new frequent words** in recent text (5,148 new words with ≥ 10 occurrences in P2);
  3. **NN@10 drift of watched high-traffic terms** between the current and a candidate model (Part 2.5), to catch meaning changes like *media* or *zoom* before they break expansion or topic features;
  4. **effectiveness on a fresh pseudo test set** built from recent articles' slugs and sections, exactly as in Part 1. This is cheap to build, and tuning on the past transferred well (Section 4.3).

  Retrain when the OOV rate or the new-word count rises clearly above its level just after the last training, or when the fresh test set shows a significant drop.

---

## Bonus items

All four bonus items listed in the Grading table are implemented and evaluated.

| Bonus item (Grading table) | Where implemented | Where evaluated |
|---|---|---|
| **SIF weighting** (Arora et al. 2017) | `src/part3/dense.py` (`weighting="sif"`), described in Part 3.2 | runs `dense-sif-<M>`, rows "Dense-SIF ★" of Tables 35–38 |
| **Phrase detection with gensim `Phrases`** | `src/phrases/` (`python src/main.py phrases`) | rows "Phrases ★" of Tables 35–38, Table 39, this section |
| **M2s in the QE and hybrid experiments** | `config.QE_MODELS`, `config.HYBRID_MODELS` (Part 3.3, 3.4) | rows "QE M2s ★", "Hybrid M2s ★", "RRF M2s ★" of Tables 35–39, 40 |
| **A query-dependent fusion weight** | `src/part4/qdep.py` | rows "Hybrid M, α(q) ★" of Tables 35–36, Table 48 |

### SIF weighting

The method is described in Part 3.2: smooth inverse frequency weights a / (a + p(w)) with a = 10⁻³, averaging, removal of the first singular vector (fitted on the documents and applied to queries too), then L2 normalisation. **Result:** SIF and tf·idf weighting give very similar results: all differences are at most 0.024. SIF is slightly better for M2 on KI2 (0.487 vs 0.463 MRR@10) and for GN on T-C2 (0.516 vs 0.496 MAP@100), and slightly worse for M1 on T-C2 (0.623 vs 0.629). With stop words already removed, the main advantage of SIF (down-weighting function words) is gone, and the common-component removal mostly affects all cosines equally.

### M2s in QE and the hybrid

M2s behaves like M2 everywhere on P2 (QE on T-C2: 0.637 vs 0.636; hybrid on KI2: 0.678 vs 0.674; n.s.). On KI1 it is the weakest dense model (Table 41), because its vocabulary lacks P1 names. Inside QE and the hybrid this weakness disappears (KI1 QE 0.829, hybrid 0.831), because BM25 carries the known-item queries. This supports the conclusion of 4.4: on its own period, a from-scratch model is as good as continued training, but it does not generalise backwards.

### Phrase detection with gensim `Phrases`

**Implementation** (`src/phrases/train.py`, `src/phrases/retrieval.py`):
1. One phrase model is learned with gensim `Phrases` (original Mikolov et al. scorer, `min_count = 10`, `threshold = 10`, `connector_words = ENGLISH_CONNECTOR_WORDS`) on both training corpora, which still contain their stop words. The connector words allow phrases like *secretary_of_state*. It found **105,991 phrases in 79 s**.
2. The corpora are rewritten with phrases joined by "_": **5.7 M phrase joins in P1 and 3.7 M in P2**.
3. **M1p** is trained on the phrased P1 corpus, and **M2p** = M1p continued on the phrased P2 corpus, with exactly the Word2Vec settings and recipe of Part 2. M1p has a vocabulary of 134,145 (72,944 phrase entries) and took 301 s. M2p has 150,305 entries (+16,160) and took 218 s.
4. Retrieval uses a phrased token stream for documents **and** queries: tokenise, apply the phraser, then remove stop words. A separate BM25 index is built on it (C2: 220,910 terms, of which 81,095 are phrases). GN is used through its native phrases: *new_york* → `New_York`, *secretary_of_state* → `Secretary_of_State`.
5. The runs are `bm25-ph`, `dense-ph-<M>` and the QE grid `qe-ph-<M>-m-λ` for M1p, M2p and GN. They are tuned exactly as in 4.3.

**What the phraser does to the queries** (`results/phrases/query_phrases.md`): 49 % of KI1 and 59 % of KI2 queries contain a phrase (*new_york, north_korea, supreme_court, kamala_harris, donald_trump, real_estate*), as do four topic queries: ***middle_east, latin_america, real_estate, personal_finance***. These were exactly the topics whose centroids failed in Part 3.3 and 4.5(c). Their M1p neighbours are now meaningful (`results/phrases/phrase_neighbours_M1p.md`):
* ***middle_east*** → *mideast, north_africa, arab_world, israeli_palestinian, peace_initiative*. Part 3.3 gave M1 street names (*upper, west, 149th*).
* ***latin_america*** → *south_america, central_america, latin_american* (Part 4.5c gave *gambinos, reggaeton*).
* ***real_estate*** → *investment_trusts, commercial_property, estate_brokerage* (previously *housewives*).

The phraser also creates frequent function-word bigrams (*more_than, has_been, will_be*; `results/phrases/top_phrases.md`), the price of the default threshold. They are harmless for retrieval because they get a low idf.

**Table 47. Effect of phrases** (from Tables 35–38; primary metric; ▲/▼ vs plain BM25)

| | KI1 | KI2 | T-C1 | T-C2 |
|---|---:|---:|---:|---:|
| BM25 (plain tokens) | 0.830 | 0.677 | 0.419 | 0.524 |
| BM25 on phrase tokens | 0.823 | 0.620 ▼ | 0.433 | 0.504 |
| Dense M1 / M1p (phrases) | 0.602 / 0.590 | 0.425 / 0.347 | 0.545 / **0.615** | 0.629 / **0.650** |
| Dense M2 / M2p (phrases) | 0.613 / 0.601 | 0.463 / 0.426 | 0.548 / **0.641** | 0.626 / **0.706** |
| Dense GN / GN (phrases) | 0.593 / 0.535 | 0.422 / 0.360 | 0.461 / 0.523 | 0.496 / 0.548 |
| QE M2 / M2p (phrases) | 0.830 / 0.822 | 0.667 / 0.616 ▼ | 0.523 / 0.520 | 0.636 / **0.652** |

**Phrases make dense retrieval substantially better for topics**: Dense M2p reaches **MAP@100 = 0.706 on T-C2** (BM25: 0.524, p < 0.0001; plain M2: 0.626) and **0.641 on T-C1** (plain: 0.548). This is the best topic result of the whole assignment, and the gain is not limited to the four multi-word topics. Document embeddings also improve, because a document's *new_york_yankees* or *white_house* now contributes one specific vector instead of two or three generic ones.

**Phrases hurt known-item search**, especially with BM25 (KI2: 0.677 → 0.620, significant). The reason is lexical: a phrase token **replaces** its words. If the phraser merges *york* into *new_york* in the target but the slug only says *york*, or the other way round, they no longer match. An editor's slug and the article text are often phrased differently ("trump administration" vs "donald_trump"). A deployable design would index both the words and the phrases. We kept the pure replacement to make the effect of phrases visible.

*Limitation.* One phraser is learned on P1 + P2, so that every model, document and query uses identical phrase tokens. As a result, M1p's tokenisation (not its vectors) uses some counts from after 2014. Phrases such as *social_distancing* are rare in P1 and simply do not enter M1p's vocabulary.

### A query-dependent fusion weight

**Idea.** The best α differs per query. A paraphrasing target needs more dense weight, while a target that contains every query term needs α = 1 (4.5d). So we predict α(q) from **features available at query time** (`src/part4/qdep.py`):
* **query:** number of terms, mean and max idf, fraction of terms unknown to the model;
* **BM25 list:** top-1 score per term, relative score gap (s₁ − s₁₀)/s₁, fraction of the 100 slots filled;
* **dense list:** top-1 cosine and gap s₁ − s₁₀;
* **agreement:** overlap of the BM25 and dense top-10 and top-100.

It is trained **on KI1 only** ("tune on the past"), applied unchanged to KI2, and **5-fold cross-fitted** on KI1 itself, so a query's α never comes from a model trained on that query. A query's ranking is the stored linear-hybrid ranking at its α, so no new retrieval is needed. It is applied to known-item queries only: 32 topic queries, nearly all of one word, are too few to learn anything. We tried three formulations:
1. **Regress α:** ridge regression on the mean of each query's best α values.
2. **Select α (δ = 0):** one ridge regression per α predicts the query's RR@10, and the α with the highest prediction is used. This is the run `qdep-<M>` in Tables 35–36.
3. **Select α with a margin δ:** a query leaves the fixed α only if another α is predicted to be better by more than δ, with δ chosen by cross-validation on KI1. δ = ∞ is exactly the fixed-α hybrid.

**Table 48. Query-dependent vs fixed α** (MRR@10; `qdep_results.md`, `qdep_margin_cv.md`; p = paired randomisation test vs the fixed-α hybrid)

| Model | Test set | BM25 | Fixed α (from KI1) | 1. Regress α | 2. Select α (δ = 0) | 3. Select α, CV δ | Oracle α per query |
|---|---|---:|---:|---:|---:|---:|---:|
| M1 | KI1 (cross-fitted) | 0.8301 | 0.8305 | 0.8232 (p = 0.013) | 0.8252 (p = 0.031) | 0.8305 (δ = ∞) | 0.857 |
| M1 | **KI2** | 0.6767 | 0.6732 | 0.6631 (**p = 0.002**) | **0.6752** (p = 0.55) | 0.6732 (δ = ∞) | 0.717 |
| M2 | **KI2** | 0.6767 | 0.6742 | 0.6632 (**p = 0.001**) | 0.6730 (p = 0.73) | 0.6742 (δ = ∞) | 0.721 |
| GN | **KI2** | 0.6767 | 0.6769 | 0.6663 (p = 0.008) | 0.6684 (**p = 0.003**) | 0.6769 (δ = ∞) | 0.721 |
| M2s | **KI2** | 0.6767 | 0.6784 | 0.6624 (p = 0.0002) | 0.6721 (p = 0.079) | 0.6779 (δ = 0.2) | 0.722 |

**Result: a well-argued negative result.**
* **There is a lot to gain in principle.** Choosing the best α for each query (the oracle) would give 0.72 MRR@10 on KI2, +0.045 over the fixed α.
* **The features are informative.** On KI1 the confidence of the dense ranker predicts whether dense or BM25 wins: the dense top-1 to top-10 gap has Spearman ρ ≈ −0.40 with "BM25 better than dense", the dense top-1 cosine ρ ≈ −0.30, and query length ρ ≈ −0.21 (`qdep_feature_correlations.md`). Confident, focused dense rankings and short queries favour more dense weight.
* **But the features are not precise enough to pick α per query.** (1) *Regressing α* fails significantly. The RR-vs-α curve is flat at the top and steep below (Figure 4), so the mean of a query's best α values is pulled towards 0.6. Combined with weak features, almost every query gets α = 0.6–0.7, which is worse than the fixed 0.8. (2) *Selecting α by predicted RR* removes that bias and is on par with the fixed α for M1, M2 and M2s (n.s.), but worse for GN. It suffers from a *winner's curse*: the arg max of 11 noisy predictions often jumps to extreme α (e.g. dense-only for 30–70 queries), where the downside is large. (3) Given a margin, **cross-validation on KI1 chooses never to deviate** (δ = ∞) for three of four models, i.e. it learns to abstain.

These per-query features predict the *direction* of the best α only weakly. A useful query-dependent fusion would need stronger signals, for example the score distribution of the target-like top document, or a learned re-ranker over both lists. For known-item search the fixed α ≈ 0.8–0.9 is close to as good as a global weight can be.

---

## Where each required output is produced

| Requirement | Code | Output in `results/part4/` |
|---|---|---|
| 4.1 metrics, check against `pytrec_eval` | `part4/metrics.py`, `part4/refcheck.py` | `metric_check` |
| 4.2 main tables, significance vs BM25 | `part4/tables.py`, `part4/significance.py` | `main_<test set>` (+ `_raw` with all p-values); TREC files in `runs/` |
| 4.3 selection on P1, oracle gap, α plots | `part4/tuning.py` | `tuning`, `tuning_grid_qe`, `tuning_grid_alpha`, `alpha_curves.png` |
| 4.4 temporal table, tests, per-year plot | `part4/temporal.py` | `temporal_table`, `temporal_tests`, `per_year_KI{1,2}`, `per_year.png` |
| 4.5 (a)–(d) | `part4/analysis.py` | `a_new_words*`, `b_drift_*`, `c_topics_C2`, `d_hybrid_examples` |
| Bonus: query-dependent α | `part4/qdep.py` | `qdep_results`, `qdep_margin_cv`, `qdep_feature_correlations`, `qdep_alpha_distribution` |
| Bonus: phrases | `phrases/train.py`, `phrases/retrieval.py`, `phrases/run.py` | `results/phrases/*`, phrase rows of `main_*` |

## Assumptions

* **Primary metrics:** MRR@10 for known-item and MAP@100 for topic queries, used for tuning (4.3), the temporal tables (4.4) and the per-query analyses. All four (or three) metrics are tested in 4.2.
* **Significance:** two-sided paired randomisation test with 10,000 sign flips and a fixed seed, as in Appendix B. Holm–Bonferroni is reported in addition, not instead.
* **Tie-breaking in tuning:** grid order (smaller m, smaller λ, smaller α first).
* **QE and hybrid on P1 test sets** use settings chosen on those same sets (optimistic, noted in 4.3).
* **4.5(a)** "word" = a retrieval token (stop words removed); vocabularies are those of the gensim models.
* **4.5(d)** uses the tuned M2 hybrid on KI2. Wins and losses are the queries with the largest RR@10 differences.

## AI use

I used AI coding assistants in this assignment: Claude (Anthropic, through Claude Code) and Google Antigravity. I used them to implement the code part by part and to help prepare the write-up, under my supervision: I checked the design choices, ran the scripts, verified the outputs against the data and made changes where needed. The final report is `CS533.tex` (compiled to PDF).
