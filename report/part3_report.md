> Earlier working notes from the first experiment run. The final methods, measurements, and interpretation are in [the report](../IRS_HW1_22601496.pdf).

# CS533 Assignment 1: Word Embeddings, Semantic Drift, and Retrieval Across Two Decades of News

**Part 3: Retrieval models**

Mohammadshayan Shabani (22601496) · CS533 · m.shabani@bilkent.edu.tr · Assignment No. 1

---

`python src/main.py part3` produces everything below in about **2 min 20 s** on the Apple M1 Pro (8 cores, 16 GB) of Part 2. It needs the Part 1 data and the Part 2 models. It builds both collections' indexes, runs **82 runs on each of the four test sets** (top 100 per query) and writes:

* `data/runs/<test set>.parquet`: every run (columns `run, qid, doc, rank, score`), the input of Part 4;
* `runs/<test set>/<run>.run`: the untuned runs in TREC format (`qid Q0 docno rank score tag`). The QE and linear-hybrid runs are tuned in Part 4.3, so Part 4 exports the selected settings;
* `results/part3/`: the tables of this report (`.csv` + `.md`).

Tables and figures continue the numbering of the Part 1 and Part 2 reports. Section 3.6 maps each requirement to its code.

---

## Setup shared by all models

**Test sets** (the official files, as required): **KI1 on C1**, **KI2 on C2**, and the 32 topic queries **T on C1** (*T-C1*) and **T on C2** (*T-C2*). Each collection has its own index; nothing is shared between C1 and C2. The official collections contain ids only, so document text is obtained by joining on `web_url` with the cleaned articles of Part 1. All 173,603 + 210,664 documents are found.

**One tokeniser for documents and queries.** Every model uses the Part 1 tokeniser `preprocessing.tokenize(..., remove_stopwords=True)` (the *retrieval token stream*): Unicode folding, lower-casing, dotted acronyms collapsed, apostrophes removed, `[a-z0-9]+` tokens, numbers dropped, and scikit-learn's stop words (minus *us*) and 1-character tokens removed. We use the stop-word-free stream for the **dense models too**, not only for the lexical ones. Stop words carry no topical information, and with tf·idf weighting they would get a tiny weight anyway. Using one token stream also means every model sees exactly the same query and document terms, so differences between models come from the models, not from preprocessing.

**Table 26. The two indexes** (`summary.json`, `indexing.md`)

| | C1 (2005–2014) | C2 (2015–2025) |
|---|---:|---:|
| Documents N | 173,603 | 210,664 |
| Vocabulary \|V\| (retrieval tokens) | 142,499 | 142,627 |
| Average document length (tokens) | 46.9 | 42.8 |
| Documents with no token | 0 | 1 (a Korean-language article, see Part 1) |
| Collection terms known to M1 / M2 / M2s / GN | 63,398 / 66,151 / 48,466 / 107,335 | 59,537 / 64,352 / 50,766 / 103,736 |

**Retrieved list.** Each run returns the top 100 documents per query. Ties are broken by document index (for the fusion runs, see 3.4), so every run is deterministic. Lexical runs return only documents with a positive score: a document that shares no term with the query is not "retrieved". A few KI queries therefore return fewer than 100 documents (5 in KI1 and 10 in KI2 for BM25). Part 4 scores such lists as they are.

---

## 3.1 Lexical baselines

**(a) TF-IDF.** scikit-learn's `TfidfVectorizer(analyzer=identity, sublinear_tf=True)`, fitted on the documents of the collection. Our own tokeniser is applied beforehand, and the identity analyser passes its tokens through unchanged. The defaults are kept: smoothed idf `ln((1+N)/(1+df)) + 1` and L2-normalised rows. So s_tfidf(q, d) = cos(tfidf(q), tfidf(d)) is the dot product of the normalised query vector with the sparse V × N document matrix.

**(b) BM25** with k1 = 1.2 and b = 0.75, exactly as in Appendix B (`src/part3/lexical.py`):

```
BM25(t,d) = idf(t) · tf(t,d)(k1+1) / ( tf(t,d) + k1(1 − b + b·|d|/avgdl) ),   idf(t) = ln(1 + (N − df_t + 0.5)/(df_t + 0.5))
s_bm25(q,d) = Σ_{t∈q} w_t · BM25(t,d)
```

The BM25(t, d) values are computed once, on the non-zeros of the term-frequency matrix only, and stored in a sparse V × N matrix W. A batch of 100 queries is then one sparse product QW, where Q is the sparse matrix of query-term weights. |d| is the length of d in retrieval tokens, and avgdl is its mean over the collection. **Query term weights: w_t = 1 for each *distinct* query term** (assumption). The appendix sums over "t ∈ q" without saying whether a repeated query word counts twice. We read q as a set, consistent with the QE instruction "give each original term weight 1". Slug queries almost never repeat a word, so this rarely matters. We did not use `rank_bm25` (its idf differs and can be negative).

**Correctness check** (`checks.md`). For 30 queries per test set and 220 documents each (their top 20 plus 200 random documents), s_bm25 was recomputed from the raw token lists in a plain Python loop over the formula. The largest difference from the matrix implementation over **26,400 query-document pairs is 3.8 × 10⁻⁶**, which is float32 rounding.

---

## 3.2 Dense retrieval with averaged embeddings

### Implementation (`src/part3/dense.py`)

emb(x) = Σ_{t∈x} w_t v_t / ‖Σ_{t∈x} w_t v_t‖, over the tokens of x that the model knows, and s_emb(q, d) = cos(emb(q), emb(d)), for **M1, M2, M2s and GN**:

* **v_t** is the model's raw word vector, as in the formula. For GN, tokens are looked up with the rule of Part 2.4 (`w`, then `w.capitalize()`, then `w.upper()`).
* **w_t = tf(t, x) · idf(t)**, with idf computed on the collection. We use the **Appendix B (BM25) idf**. It is always positive, and it is also defined for a query term that never occurs in the collection (df = 0): such a term is very specific, so it gets the largest weight, and it can still contribute through its vector even though no document contains it. This is exactly the case where embeddings can help.
* **All document embeddings at once.** With X the sparse N × V′ matrix of weights tf·idf (V′ = collection terms the model knows) and E the V′ × 300 matrix of their vectors, the document matrix is XE, row-normalised and stacked as an **N × 300 float32 matrix** (241 MB for C2, 199 MB for C1). A batch of 100 queries is scored with one 100 × 300 by 300 × N product. Building it takes about 1 s per model and collection (Table 30).
* **Queries without embedding.** If none of a query's tokens is known to the model, the query has no embedding, s_emb = 0 for all documents, and the dense run **retrieves nothing** for it (Part 4 then scores it 0). The hybrid falls back to BM25 (3.4). This happens for **one query** in all our experiments: KI1 with M2s (Table 27). One C2 document has no embedding under any model (the empty Korean article), so its score is always 0.
* **Correctness check.** For 200 random documents per model and collection, the row of the stacked matrix matches the embedding computed token by token (once through the query encoder and once in a plain loop over the formula). The maximum difference is **≤ 1.7 × 10⁻⁷** (`checks.md`).

### Bonus: SIF weighting

We also implement **smooth inverse frequency** (Arora, Liang & Ma, ICLR 2017) as a second weighting, giving the runs `dense-sif-<model>`:

1. w_t = tf(t, x) · a / (a + p(t)), with a = 10⁻³ (the paper's recommended range is 10⁻⁴–10⁻³), and p(t) the unigram probability of t in the collection (cf_t / total tokens; p = 0, i.e. weight 1, for a query term that does not occur in the collection);
2. the weighted sum is divided by the number of in-vocabulary tokens (SIF averages rather than sums);
3. **common-component removal:** the first singular vector u of the N × 300 document-embedding matrix (`TruncatedSVD`, 1 component) is computed, and each document *and query* embedding is projected off it (v ← v − (v·u)u);
4. L2 normalisation, then cosine scoring as above.

SIF and tf-idf both down-weight frequent words, but differently. SIF's weight a/(a + p) saturates at 1 for all rare words and falls off smoothly for frequent ones. The common-component removal deals with a known weakness of averaged embeddings: all averages share a large common direction (related to frequency and syntax), which inflates every cosine and hides differences between documents. u is fitted on the documents only, so queries are transformed with the collection's u and never influence the index. Part 4 compares the two weightings. As a sanity check, both give similar known-item recall (Table 33).

### Out-of-vocabulary statistics

**Table 27. Query tokens unknown to each model** (retrieval tokens; `oov.md`)

| Queries | Model | OOV token fraction | Queries with ≥ 1 OOV token | Queries with no embedding | Most frequent OOV tokens |
|---|---|---:|---:|---:|---|
| KI1 (5,520 tokens) | M1 | 2.95 % | 14.0 % | 0 | rare names and compounds (*goodlooking, safian, globalwarming*), each once |
| | M2 | 2.90 % | 13.7 % | 0 | same as M1 |
| | M2s | 4.93 % | 21.5 % | **1** | P1 names that became rare in P2: *pettitte, tivo, hammersteins, transamerica* |
| | GN | **1.98 %** | **10.1 %** | 0 | our apostrophe-free forms: *isnt (4), doesnt (2)*, possessives *ecuadors, yemens* |
| KI2 (4,644 tokens) | M1 | **6.18 %** | **23.4 %** | 0 | ***coronavirus (21), covid (8), tiktok (4), omicron (3), chatbot, houthis, zelensky*** |
| | M2 | 3.38 % | 13.0 % | 0 | rare names (*shahidi, bazoum, thieriot*), each once |
| | M2s | 4.01 % | 15.0 % | 0 | rare names, each once |
| | GN | **2.52 %** | **10.9 %** | 0 | ***covid (8), tiktok (4), openai (2), brexit (2), anthropic***, *gershkovich* |
| T (36 tokens) | all | 0 % | 0 % | 0 | – |

*Interpretation.* The **temporal mismatch** shows clearly. Moving from KI1 to KI2, M1's OOV rate **doubles** (2.95 % → 6.18 %), and almost a quarter of KI2 queries contain a word M1 has never seen. The missing words are exactly the new vocabulary of the decade (*coronavirus, covid, tiktok, omicron*; compare Part 2.8). Continued training repairs this: **M2 drops to 3.38 %** on KI2, with no loss on KI1 (2.90 %), because it adds the 5,148 new P2 words and keeps all of M1's words. M2s is worst on KI1 (4.93 %, plus the only query without embedding), because P1 names that are rare after 2014 never reached min_count in P2. GN has the lowest OOV rates thanks to its 1M-entry vocabulary and case lookup, but it is frozen in 2013: it misses *covid, tiktok, openai, brexit*, the very terms that make many KI2 queries distinctive. GN's other misses come from our tokeniser, which removes apostrophes (*isnt*, *ecuadors*), forms that GN, trained on raw text, never contains. All 32 topic queries are fully covered by every model.

---

## 3.3 Embedding-based query expansion

### Implementation (`src/part3/qe.py`)

1. **Centroid** c = mean of the *unit* vectors of the query's distinct in-vocabulary terms.
2. **Candidates** are the words of the **collection vocabulary** (the BM25 index terms) that the model knows, through the lookup rule for GN. This keeps GN's phrases (`New_York`) out automatically, maps GN's capitalised entries back to our lower-case tokens, and guarantees that every expansion term exists in the index. The candidate matrix is the unit vectors of these terms: 56–123 MB, built in at most 1 s (Table 30).
3. The **m words with the highest cos(v_e, c)** are selected, **excluding the query's own words**.
4. **q′** = original terms with weight 1 + expansion terms with weight **λ · cos(v_e, c)**. Scoring is the weighted BM25 s(q′, d) = Σ_{t∈q′} w_t BM25(t, d) of Appendix B, using the same sparse matrix W as plain BM25.
5. **Grid:** m ∈ {5, 10, 20} × λ ∈ {0.5, 1.0}, giving 6 runs per model, for **M1, M2, GN** and, as a bonus, **M2s**. The top 20 neighbours are computed once per query, and m = 5 and 10 are their first entries (same centroid and order), so the whole grid costs a single neighbour search.

A query with no in-vocabulary term is not expanded (plain BM25). A check confirms that **no expansion term is a query word or outside the collection vocabulary** (0 violations among about 165,000 expansion terms, `checks.md`). All expansions (top 20 with cosines, every query, model and collection) are stored in `data/runs/expansions.parquet` for the per-topic analysis of Part 4.5.

### Expansion terms of five topic queries

**Table 28. Top-10 expansion terms on C2, per model** (best first; C1 in `expansion_terms_T-C1.md`, which is nearly identical because only the candidate vocabulary changes)

|                 |                                                                                                                    M1 |                                                                                                          M2 |                                                                                                                     GN |                                                                                                               M2s |
|----------------:|----------------------------------------------------------------------------------------------------------------------:|------------------------------------------------------------------------------------------------------------:|-----------------------------------------------------------------------------------------------------------------------:|------------------------------------------------------------------------------------------------------------------:|
|      T14 health |                   care, enrollees, insurance, uninsured, obamacares, benefits, medicaid, equalize, medicare, premiums |              care, northwell, mental, insurance, readmissions, obamacares, medical, hygiene, sajid, doctors |                heath, healthcare, wellness, nutrition, medical, welfare, dental, education, immunization, reproductive |                 care, hospices, mental, sickest, northwell, outpatient, permanente, palliative, prenatal, hygiene |
|       T17 media |                  medias, mashable, sina, multichannel, hyperlocal, interactivecorp, chernin, digitas, gigaom, decoder |               social, medias, weibo, twitter, gab, hyperpartisan, outlets, microblogging, microblog, parler |                     press, medias, journalists, newspapers, news, television, bloggers, tabloid, tabloids, blogosphere |                         social, medias, gab, weibo, presences, outlets, twitter, parler, hyperpartisan, gothamist |
| T18 middle east |                                 upper, peacemakers, peacemaking, west, 149th, rutherford, 191st, 119th, 98th, hampton |                     easterners, peacemaking, easts, west, sahel, entangling, dili, edgware, mideast, nimitz |                            west, north, south, northeast, southwest, southeast, northwest, eastern, western, southward |                  easts, nimitz, entangling, timor, peacemaking, siders, mideast, southeast, stalemated, flatlands |
|    T23 politics |      political, polarization, politicians, schisms, libertarianism, 5b, partisanship, nihilism, undertones, rightward | lerer, corasaniti, divisiveness, discourse, political, astead, tribalism, cronyism, centrism, crosscurrents |     political, partisanship, politicians, politician, politicking, realpolitik, discourse, populism, politic, ideology | lerer, corasaniti, divisiveness, political, tribalism, cronyism, piety, evangelicalism, russonello, crosscurrents |
|  T27 technology | technologies, computing, tech, software, technologys, microelectronics, fireeye, systems, podcasting, microprocessors |   tech, technologies, generative, chatbots, software, palantir, anthropic, biometrics, fireeye, blockchains | technologies, innovations, innovation, advancements, tech, technological, systems, software, nanotechnology, solutions |      technologies, tech, generative, technologys, software, palantir, deepmind, anthropic, micron, supercomputers |

*What the expansions show* (the effect on effectiveness is measured in Part 4.5):
* **The decade is visible in the expansions.** For *technology*, M1 gives P1 computing (*computing, microelectronics, microprocessors*), while M2 and M2s give *generative, chatbots, anthropic, palantir, blockchains*. For *media*, M1 gives the 2000s digital-media trade (*mashable, gigaom, hyperlocal, interactivecorp*), and M2 gives *social, twitter, weibo, parler, hyperpartisan*. For *health*, M1 gives the health-insurance debate of 2009–2014 (*insurance, uninsured, obamacares, medicaid, premiums*), and M2 gives *mental, northwell, readmissions, hygiene*. For *politics*, M2 and M2s even return the bylines of NYT politics reporters (*lerer, corasaniti, astead, russonello*), because their names co-occur with political text in P2.
* **GN gives general-purpose, "dictionary" expansions**: synonyms and related words (*healthcare, wellness, nutrition*; *press, journalists, newspapers, tabloids*; *innovations, advancements, nanotechnology*), without NYT- or period-specific entities. It also contains noise from web text: *heath* (a misspelling of *health*) and, on C1, *techology*.
* **Multi-word topics break the centroid.** For *middle east*, the centroid of *middle* and *east* is not the region. M1 returns **Manhattan street vocabulary** (*upper, west, 149th, 191st, 119th, 98th*: "Upper West Side", "East 149th Street"), and GN returns compass directions (*north, south, northeast*). Only M2/M2s find *mideast* and *peacemaking*, and in poor company (*dili, nimitz, edgware*). We expect this topic to be hurt by QE; Part 4.5 tests this. A phrase model (gensim `Phrases`, *middle_east*) would be the fix.
* **Rare-word noise.** Some expansion terms are frequent enough in the model (≥ 10 corpus occurrences) but uninformative (*equalize, sajid, 5b, enrollees*). The weight λ·cos limits their influence, and λ = 0.5 halves it.

---

## 3.4 Hybrid retrieval

### Implementation (`src/part3/hybrid.py`)

For every query, the **candidate set** D_q is the union of the BM25 top 100 (positive scores) and the dense top 100 of the same model (tf-idf weighting). **Both scores are computed exactly for every candidate**: each candidate's real BM25 score and real cosine, not only for the documents a ranker retrieved itself. Then:

* **(a) Linear fusion:** min-max normalise each score over D_q (Appendix B; ŝ = 0 if all candidates have the same score) and rank by S = α ŝ_bm25 + (1 − α) ŝ_emb for **α ∈ {0, 0.1, …, 1}**: 11 runs per model (`hyb-<M>-a<α>`).
* **(b) RRF:** S = Σ_{r∈{bm25,emb}} 1/(60 + rank_r(d)), where a document outside the top 100 of a ranker gets nothing from that ranker (`rrf-<M>`).
* The top 100 by S are returned. **Ties** are broken by the BM25 score, then the dense score, then document index. So a query without an embedding (ŝ_emb = 0 everywhere) falls back to the BM25 ranking, as the assignment requires.
* Models: **M1, M2, GN** and, as a bonus, **M2s**: 4 × (11 + 1) = 48 runs per test set.

**Endpoint check** (`hybrid_candidates.md`). By construction, α = 0 must reproduce the dense run and α = 1 the BM25 run. This holds for **every query of every test set and model** (8,256/8,256: 2,064 queries × 4 models): the score sequences are identical. Only exactly tied documents can appear in a different order, because the fusion breaks ties by the other ranker's score while the single runs break them by document index.

### Why the candidate set is a union

**Table 29. Size of the candidate set** (mean over queries; `hybrid_candidates.md`)

| Test set | M1 | M2 | M2s | GN |
|---|---:|---:|---:|---:|
| KI1 | 173.7 | 175.3 | 176.6 | 179.8 |
| KI2 | 170.7 | 167.2 | 167.5 | 177.3 |
| T-C1 | 165.0 | 165.9 | 163.0 | 171.9 |
| T-C2 | 164.9 | 163.7 | 161.6 | 172.3 |

If the candidates were only the BM25 top 100, the fusion could only **re-order BM25's list**. A document that BM25 misses because it shares no (or only common) terms with the query, which is exactly the vocabulary-mismatch case the semantic signal is supposed to fix, could never enter the result list. The dense score would only shuffle documents BM25 already found. Table 29 shows the two rankers are very different: their top-100 lists share only about 20–40 documents (the union has 160–180). So most of the dense top 100 is invisible to a BM25-only candidate set. The union also makes the fusion a true interpolation between the two systems: α = 1 is BM25, α = 0 is the dense retriever (endpoint check), and intermediate α can promote documents from either list. The first evidence is that RRF finds more known-item targets in its top 100 than BM25 itself (0.941 vs 0.933 on KI2 with M2, Table 33). Those extra targets can only come from the dense list. The cost is small: at most 200 candidates per query, whose two scores are already available from the two full score vectors.

---

## 3.5 Efficiency

**Machine:** Apple M1 Pro (6 performance + 2 efficiency cores), 16 GB RAM, Python 3.12, NumPy and SciPy with Apple Accelerate BLAS. All times are wall-clock times from a single run.

**Table 30. Indexing time and memory** (`indexing.md`; C2, the larger collection; C1 is about 20 % smaller)

| Step | Time | Memory |
|---|---:|---:|
| Load text (join on URL) + tokenise 210,664 documents (8 processes) | 5.8 s | – |
| BM25 index: sparse V × N matrix of BM25(t, d) | 2.4 s | 58 MB |
| TF-IDF index: sparse V × N matrix | 2.1 s | 58 MB |
| Dense document matrix, one model (tf-idf weighting) | 0.9–1.0 s | **241 MB** (210,664 × 300 × 4 B, float32) |
| Dense document matrix, one model (SIF, incl. SVD) | 1.1–1.2 s | 241 MB |
| QE candidate matrix (M1 / M2 / M2s / GN) | 0.1 / 0.1 / 0.1 / 1.0 s | 68 / 74 / 58 / 119 MB |

The dense matrix is the largest structure: it is about **4 × the size of the BM25 index**. It is dense, so all 300 dimensions of every document are stored, while BM25 stores only the about 43 non-zero terms per document. For all four models with both weightings, C2 would need 8 × 241 MB ≈ 1.9 GB if kept in memory at once. The pipeline therefore builds one dense matrix at a time and releases it. GN's QE candidate matrix is the largest because GN knows 73 % of the collection vocabulary (M1 knows 42 %).

**Table 31. Query latency on C2** (`latency.md`, `throughput.md`)

| Method | Single query, mean (median; p95) | Batch of 100, per query |
|---|---:|---:|
| BM25 | **0.89 ms** (0.80; 1.57) | 0.83 ms |
| Dense retrieval (M2, tf-idf) | **11.1 ms** (11.1; 11.8) | 1.7 ms |
| QE (M2, m = 10, λ = 0.5): expansion + weighted BM25 | **4.5 ms** (4.5; 5.2) | 1.5 ms |
| Hybrid, linear (M2, α = 0.5): BM25 + dense + fusion | **12.2 ms** (12.2; 13.0) | 2.8 ms (incl. all 11 α + RRF) |

*Single query* = one KI2 query processed on its own, from raw text to the top-100 list (tokenising, encoding, scoring, top-k selection, fusion), averaged over 100 random KI2 queries after one warm-up. *Batch* = the throughput of the experiment runs (100 queries per matrix product), from `throughput.md`.

*Interpretation.* BM25 is the fastest: a query touches only the posting columns of its few terms. **Dense retrieval is about 12 × slower per query** because it is brute-force exact search: every query reads the whole 241 MB matrix (210,664 × 300 multiply-adds), so a single query is bound by memory bandwidth. Batching reuses the matrix across 100 queries and brings the cost down to 1.7 ms per query. QE costs a 300 × 64,000 product for the neighbour search plus a BM25 query with up to 2–3 × more terms. The hybrid costs about the sum of its two rankers, and the fusion itself (≤ 200 candidates) is negligible. All methods are fast enough for interactive use at this scale. For millions of documents, dense retrieval would need an approximate nearest-neighbour index (e.g. HNSW or IVF-PQ) and possibly quantised vectors, while BM25 scales with an inverted index as it is.

---

## Implementation checks and a sanity check of the runs

**Table 32. Correctness checks** (`checks.md`)

| Check | Pairs | Max. abs. difference |
|---|---:|---:|
| BM25 sparse-matrix scores vs. the Appendix B formula on raw token lists (4 test sets) | 26,400 | 3.8 × 10⁻⁶ |
| Dense document matrix vs. token-by-token embedding (4 models × 2 weightings × 2 collections) | 3,200 docs | 1.7 × 10⁻⁷ |
| QE terms that are query words or outside the collection vocabulary | about 165,000 terms | 0 violations |
| Hybrid endpoints: α = 0 ≡ dense, α = 1 ≡ BM25 (score sequences) | 8,256 query–model pairs | all pass |

**Table 33. Sanity check only: fraction of known-item queries whose target is in the top 100** (`sanity_known_item_top100.md`; the evaluation with proper metrics and significance tests is Part 4)

|           run |   KI1 |   KI2 |
|--------------:|------:|------:|
|          bm25 | 0.969 | 0.933 |
|      dense-GN | 0.885 | 0.777 |
|      dense-M1 | 0.891 | 0.828 |
|      dense-M2 | 0.887 | 0.852 |
|     dense-M2s | 0.865 | 0.836 |
|  dense-sif-GN | 0.872 | 0.776 |
|  dense-sif-M1 | 0.885 | 0.815 |
|  dense-sif-M2 | 0.888 | 0.846 |
| dense-sif-M2s | 0.865 | 0.831 |
|        rrf-GN | 0.974 | 0.935 |
|        rrf-M1 | 0.975 | 0.939 |
|        rrf-M2 | 0.973 | 0.941 |
|       rrf-M2s | 0.972 | 0.944 |
|         tfidf | 0.965 | 0.917 |

The runs behave as expected for valid implementations. BM25 ≥ TF-IDF. The dense retrievers alone are clearly weaker than BM25 on known-item search, which is precision-oriented and lexical by nature: the query is the editor's slug. RRF slightly improves on BM25 (KI1 0.969 → 0.975 with M1; KI2 0.933 → 0.941 with M2 and 0.944 with M2s), which supports the union candidate set. The temporal effect of Table 27 already appears here: on **KI2, M2 (0.852) > M2s (0.836) > M1 (0.828) > GN (0.777)**, while on KI1 the three NYT models are close (0.865–0.891). Part 4 tests whether these differences are significant.

---

## 3.6 Where each required output is produced

| Requirement | Code | Output |
|---|---|---|
| Shared setup: text join, tokenisation, per-collection indexes | `part3/data.py` | `summary.json` |
| 3.1 TF-IDF, BM25 (Appendix B) | `part3/lexical.py: TfidfIndex, BM25Index` | runs `tfidf`, `bm25`; `checks.md` |
| 3.2 dense retrieval (M1, M2, M2s, GN), OOV statistics, SIF bonus | `part3/dense.py: WordVectors, DenseIndex, oov_stats` | runs `dense-<M>`, `dense-sif-<M>`; `oov.md` |
| 3.3 QE, m × λ grid, expansion terms | `part3/qe.py: Expander, expanded_weights` | runs `qe-<M>-m<m>-l<λ>`; `expansion_terms_T-C{1,2}.md`; `data/runs/expansions.parquet` |
| 3.4 linear fusion (11 α) and RRF, union of candidates | `part3/hybrid.py: fuse` | runs `hyb-<M>-a<α>`, `rrf-<M>`; `hybrid_candidates.md` |
| 3.5 indexing time, memory, latency | `part3/run.py: measure_latency, Clock` | `indexing.md`, `latency.md`, `throughput.md` |
| Run storage and TREC export | `part3/runs.py: RunStore, write_trec, load_runs` | `data/runs/*.parquet`, `runs/<test set>/*.run` |
| Checks | `part3/checks.py` | `checks.md`, `sanity_known_item_top100.md` |

## Bonus items in this part

Three of the four bonus items of the Grading table are retrieval components:
* **SIF weighting**: implemented here (Section 3.2, runs `dense-sif-<M>`).
* **M2s in the QE and hybrid experiments**: included in every QE grid and hybrid/RRF configuration here (runs `qe-M2s-*`, `hyb-M2s-*`, `rrf-M2s`).
* **Phrase detection with gensim `Phrases`**: phrase-aware models M1p/M2p and phrase runs, produced by `python src/main.py phrases` (`src/phrases/`).

The fourth, a **query-dependent fusion weight**, is built in Part 4 on top of the stored α-grid runs of 3.4. All four are evaluated in Tables 35–38 and discussed in the Bonus section of the Part 4 report.

## Assumptions

* **Stop words are removed for all Part 3 models**, dense ones included (justified above). The Word2Vec models themselves were trained with stop words (Part 2), as required.
* **BM25 query weights:** 1 per *distinct* query term; |d| is counted in retrieval tokens.
* **idf in the dense weighting** = the Appendix B idf computed on the collection (positive, defined for df = 0).
* **Raw word vectors** v_t in the dense average, as written in 3.2. QE uses unit vectors, as written in 3.3.
* **Dense run of a query without embedding** = empty list (all scores are 0, so no ranking is meaningful). In the hybrid, such a query falls back to BM25.
* **Lexical runs** return only documents with a positive score, so lists can be shorter than 100.
* **SIF:** a = 10⁻³, p(t) from the collection, common component fitted on the collection's documents and applied unchanged to queries.
* **The hybrid uses the tf-idf-weighted dense retriever.** SIF is evaluated as a separate dense run.
* **Bonus runs:** M2s in QE and in the hybrid, and SIF weighting for all four models.

## AI use

I used AI coding assistants in this assignment: Claude (Anthropic, through Claude Code) and Google Antigravity. I used them to implement the code part by part and to help prepare the write-up, under my supervision: I checked the design choices, ran the scripts, verified the outputs against the data and made changes where needed. The final report is `CS533.tex` (compiled to PDF).
