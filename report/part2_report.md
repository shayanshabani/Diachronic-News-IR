> Earlier working notes from the first experiment run. The final methods, measurements, and interpretation are in [the report](../IRS_HW1_22601496.pdf).

# CS533 Assignment 1: Word Embeddings, Semantic Drift, and Retrieval Across Two Decades of News

**Part 2: Word embeddings and semantic drift**

Mohammadshayan Shabani (22601496) · CS533 · m.shabani@bilkent.edu.tr · Assignment No. 1

---

`python src/main.py part2` produces every number below. The first run trains the three Word2Vec models (about 13.5 minutes) and converts Google News to a fast-loading file. After that, the whole analysis takes about 35 seconds, because the models are reused (`--retrain` forces retraining). Tables are saved as `.csv` + `.md` in `results/part2/`, figures as `.png`, and scalar results in `results/part2/summary.json`. Section 2.9 maps each requirement to its code. Tables and figures continue the numbering of the Part 1 report.

**Notation.** *M1*: Word2Vec trained on P1 (2005–2014). *M2*: M1 continued on P2 (2015–2025). *M2s*: Word2Vec trained on P2 from scratch. *GN*: the pretrained `word2vec-google-news-300` model (its 1M most frequent entries). All corpora are the Part 1 corpora (`data/corpora/corpus_P{1,2}.txt`): one article per line, produced by the shared tokeniser with stop words kept, using **all** cleaned articles (no down-sampling).

---

## 2.1–2.3 Training the three models

**Machine.** Apple M1 Pro (8 cores: 6 performance + 2 efficiency), 16 GB RAM, macOS, Python 3.12.16, gensim 4.4.0. All models use `workers = 8`.

All three models use exactly the prescribed settings: `vector_size=300, window=5, sg=1, negative=5, min_count=10, sample=1e-3, epochs=5, seed=42`, trained with `corpus_file=`. M2 follows the assignment's recipe literally. M1 is saved first, then reloaded from disk, so the saved M1 is never overwritten. The script then calls `build_vocab(corpus_file=corpus_P2.txt, update=True)` and `train(..., total_examples=m.corpus_count, total_words=m.corpus_total_words, epochs=m.epochs)` (`src/part2/embeddings.py`).

**Table 15. The four models** (`models.md`, `data/models/training_log.json`)

| Model | Trained on | Initialised from | Vocabulary | Words added | Training time |
|---|---|---|---:|---:|---:|
| M1 | `corpus_P1.txt` (563,736 articles, 46.6 M tokens) | random | **67,433** | – | **370.5 s** (6.2 min) |
| M2 | `corpus_P2.txt` (406,976 articles, 29.8 M tokens) | M1 | **72,581** | **+5,148** | **221.8 s** (3.7 min; of which `build_vocab` 6.2 s) |
| M2s | `corpus_P2.txt` | random | **51,738** | – | **218.7 s** (3.6 min) |
| GN | Google News, ~100 B words (released 2013) | – | 1,000,000 (of 3 M) | – | pretrained |

Vocabulary arithmetic shows what continued training does. P2 has 51,738 words with at least 10 occurrences (= M2s). Of these, 5,148 are new and 46,590 already were in M1, so M2 = 67,433 + 5,148 = 72,581. M2 **keeps all 67,433 M1 words**, including **20,843** that occur fewer than 10 times in P2, 4,439 of which do not occur in P2 at all. These words get few or no updates during continued training, so their M2 vectors are essentially their old M1 vectors ("stale" vectors). This matters for the neighbour lists below (Section 2.5).

Training times are wall-clock times for one run. M1 was trained while the 1.6 GB GN file was downloading in the background, so its time may be slightly inflated. As the assignment notes, with `workers > 1` gensim training is not bit-for-bit reproducible even with a fixed seed. Our gensim 4.4 build also prints harmless `Exception ignored in: 'gensim.models.word2vec_inner.our_dot_float'` messages during training. We checked that the trained vectors are all finite and that the neighbours are sensible (Table 16), and a small test corpus trains cleanly.

**Sanity check.** **Table 16. 8 nearest neighbours in M1** (cosine in brackets; `sanity_neighbours_M1.md`)

|           |                                                                                                                  M1: 8 nearest neighbours |
|----------:|------------------------------------------------------------------------------------------------------------------------------------------:|
|     obama |                     barack (0.80), romney (0.77), obamas (0.76), mitt (0.74), mccain (0.68), bush (0.61), romneys (0.61), gingrich (0.60) |
|    iphone |                  ipad (0.79), iphones (0.74), 4s (0.73), ios (0.68), smartphone (0.68), android (0.67), apples (0.66), smartphones (0.65) |
| recession | downturn (0.71), recessions (0.64), economy (0.59), contraction (0.58), downturns (0.57), slump (0.57), bottoming (0.55), slowdown (0.55) |
|     paris |             bourget (0.60), french (0.57), schohajas (0.57), quai (0.57), mattiussi (0.56), tachmans (0.55), france (0.54), palais (0.54) |
|    soccer |             soccers (0.61), hooligan (0.59), rugby (0.57), basketball (0.56), hockey (0.56), striker (0.55), tottenham (0.55), mls (0.55) |

The neighbours are what we expect from 2005–2014 news. *obama*'s neighbours are the 2008/2012 campaign figures (*romney, mccain, gingrich*). *iphone* sits with *ipad, 4s, ios, android*. *recession*'s neighbours are near-synonyms (*downturn, slump, contraction*), and *soccer* sits with other sports. *paris* is the only odd one: *schohajas*, *mattiussi* and *tachmans* are photographer names from the repetitive "Photos of the Moment | Paris Fashion Week" slideshow captions (80 such lines in P1). Word2Vec turns repeated boilerplate into very tight contexts, which is a property of this dataset worth keeping in mind.

---

## 2.4 Looking up our tokens in GN

GN is case-sensitive and contains phrases (`New_York`), but our tokens are lower-case single words. **Lookup rule**, used everywhere (function `gn_key` in `src/part2/embeddings.py`): try `w`, then `w.capitalize()`, then `w.upper()`. Use the first form that exists; if none does, the word is out of GN's vocabulary.

On M1's vocabulary this resolves **63,922 of 67,433 words (94.8 %)**: 44,124 as `w`, 19,261 as `w.capitalize()` (names such as *weiwei → Weiwei*) and 537 as `w.upper()` (acronyms such as *nato → NATO*). 3,511 are not found (`summary.json → 2.4_M1_vocab_lookup_forms`). Our tokeniser removes apostrophes and dots, so many possessive forms (*trumps, obamas*) and collapsed acronyms (*us → US*, but *nba* only as *NBA*) are found only through the later forms of the rule.

Trying the lower-case form first is the natural default: lower-case forms are the most frequent ones for common words, and our queries are lower-case. It has a known cost. For words that are both a common noun and a name, GN's lower-case entry gives the *common-noun* sense: `apple` (fruit) rather than `Apple`, `trump` (the verb) rather than `Trump`, `tesla` (the SI unit), `uber` (the prefix "über"), `delta` (river delta). All 49 target words exist in GN in lower case except *isis*, which resolves to `Isis` (`gn_lookup.md`). Of the 2.8 words, *covid, tiktok* and *brexit* are not in GN at all (the model is from 2013), and *instagram* is found only as `Instagram`. Section 2.6 shows what this does to the comparison.

---

## 2.5 Measuring semantic drift

### Method

For every target word (the 30 drift candidates and 9 control words of Table 1, plus **10 of our own**) we compute:

* **(a) cos_cont(w) = cos(M1[w], M2[w]).** This is meaningful because M2 started from M1's vectors and shares its coordinate system.
* **(b) cos_align(w) = cos(M1[w], M2s[w] R).** R comes from orthogonal Procrustes (`scipy.linalg.orthogonal_procrustes`) on the length-normalised vectors of the **20,000 most frequent M1 words that are also in M2s**: the rows of A are M2s vectors and the rows of B are M1 vectors, in the same word order. The least frequent anchor is *ugandan*. R is orthogonal to within 1e-6. Alignment raises the mean anchor cosine from 0.110 (unaligned) to **0.593**.
* **(c) NN@10(w) = |N10_M1(w) ∩ N10_M2(w)| / 10.** This needs no alignment. We also report NN@10 between M1 and M2s as an extra column.

**Neighbour candidate sets (assumption).** M1 neighbours are searched in M1's vocabulary. M2 and M2s neighbours are searched among the words that occur at least 10 times in P2 (= M2s's vocabulary). Without this restriction, M2's neighbour lists could contain the 20,843 stale vectors described above. Those are P1 vectors that never moved, and they would make M2 look artificially like M1.

**Our own words (10).** *tablet* (pill → iPad), *app*, *followers* (disciples → social-media followers), *unicorn* (myth → start-up valued above $1 B), *surge* (the 2007 Iraq troop "surge" → infection surges), *isis* (Egyptian goddess / company names → the Islamic State), *cell* (biology / prison → phones), *handle* (verb → social-media handle), *feed* (verb → news feed) and *drone* (bee / monotone → UAV). We first also chose *crypto* and *influencer*, but both occur fewer than 10 times in P1, so they are not in M1 and cannot be measured. We replaced them with *cell* and *drone*.

**Drift ranking.** The table is sorted by the **mean of the three per-measure ranks** (rank 1 = lowest similarity = most drift). We do not trust any single measure on its own. NN@10 has only 11 possible values, so there are many ties. cos_cont and cos_align have opposite frequency biases (see the correlations below). Averaging ranks is a simple ensemble that reduces each measure's specific bias. The ranking by cos_cont alone is very similar (ρ = 0.88 with cos_align), and the top 5 are identical under all three single-measure orders except for NN@10 ties.

**Table 17. Drift measures for all 49 target words, most drifted first** (`drift_table.md`; percentiles of each word within a random sample of 5,000 ordinary words are in `drift_percentiles.md`)

|   # | word       | group           |   cos_cont |   cos_align |   NN@10 (M1,M2) |   NN@10 (M1,M2s) |   freq P1 |   freq P2 |   mean rank |
|----:|:-----------|:----------------|-----------:|------------:|----------------:|-----------------:|----------:|----------:|------------:|
|   1 | zoom       | drift candidate |      0.272 |       0.190 |             0.0 |              0.0 |       158 |       669 |         2.0 |
|   2 | pence      | drift candidate |      0.311 |       0.247 |             0.0 |              0.0 |       287 |     1,015 |         2.7 |
|   3 | ai         | drift candidate |      0.315 |       0.257 |             0.0 |              0.0 |       194 |     1,955 |         3.3 |
|   4 | distancing | drift candidate |      0.348 |       0.269 |             0.0 |              0.0 |        75 |       649 |         4.0 |
|   5 | meta       | drift candidate |      0.349 |       0.315 |             0.0 |              0.0 |        99 |       500 |         4.7 |
|   6 | booster    | drift candidate |      0.428 |       0.346 |             0.1 |              0.1 |       144 |       597 |         9.3 |
|   7 | variant    | drift candidate |      0.379 |       0.376 |             0.1 |              0.1 |       111 |     1,552 |         9.7 |
|   8 | lockdown   | drift candidate |      0.426 |       0.374 |             0.1 |              0.1 |        98 |     1,463 |         9.7 |
|   9 | podcast    | drift candidate |      0.499 |       0.417 |             0.0 |              0.0 |       927 |     2,746 |         9.7 |
|  10 | mask       | drift candidate |      0.447 |       0.354 |             0.1 |              0.1 |       480 |     1,715 |        10.0 |
|  11 | trump      | drift candidate |      0.357 |       0.325 |             0.2 |              0.2 |     1,208 |    59,290 |        11.7 |
|  12 | delta      | drift candidate |      0.569 |       0.469 |             0.0 |              0.1 |     1,577 |     1,066 |        11.7 |
|  13 | stream     | drift candidate |      0.464 |       0.429 |             0.1 |              0.1 |     1,217 |     1,830 |        12.0 |
|  14 | unicorn    | own             |      0.574 |       0.466 |             0.1 |              0.1 |        37 |       132 |        14.3 |
|  15 | tweet      | drift candidate |      0.478 |       0.426 |             0.2 |              0.2 |       292 |       577 |        15.7 |
|  16 | streaming  | drift candidate |      0.582 |       0.531 |             0.1 |              0.3 |       920 |     3,504 |        17.0 |
|  17 | quarantine | drift candidate |      0.488 |       0.477 |             0.2 |              0.2 |       117 |       967 |        17.7 |
|  18 | app        | own             |      0.595 |       0.569 |             0.2 |              0.1 |     2,270 |     3,747 |        21.7 |
|  19 | remote     | drift candidate |      0.622 |       0.582 |             0.2 |              0.2 |     1,772 |     1,762 |        23.3 |
|  20 | chair      | drift candidate |      0.613 |       0.497 |             0.3 |              0.2 |     1,792 |     1,510 |        24.3 |
|  21 | platform   | drift candidate |      0.661 |       0.584 |             0.2 |              0.2 |     1,549 |     1,952 |        25.7 |
|  22 | followers  | own             |      0.689 |       0.634 |             0.1 |              0.1 |       691 |       811 |        26.7 |
|  23 | handle     | own             |      0.626 |       0.574 |             0.3 |              0.3 |     1,628 |     1,045 |        27.0 |
|  24 | isis       | own             |      0.652 |       0.627 |             0.2 |              0.2 |       400 |     1,582 |        27.0 |
|  25 | cloud      | drift candidate |      0.680 |       0.594 |             0.2 |              0.2 |     1,495 |       891 |        27.0 |
|  26 | vaccine    | drift candidate |      0.709 |       0.628 |             0.1 |              0.1 |       927 |     5,209 |        27.0 |
|  27 | spike      | drift candidate |      0.617 |       0.588 |             0.3 |              0.3 |       590 |       678 |        27.3 |
|  28 | feed       | own             |      0.659 |       0.568 |             0.3 |              0.2 |     1,066 |       865 |        27.3 |
|  29 | tesla      | drift candidate |      0.660 |       0.618 |             0.2 |              0.2 |       331 |     1,262 |        27.3 |
|  30 | cell       | own             |      0.676 |       0.519 |             0.3 |              0.3 |     2,067 |       671 |        27.7 |
|  31 | uber       | drift candidate |      0.651 |       0.613 |             0.3 |              0.3 |       383 |     1,850 |        29.7 |
|  32 | drone      | own             |      0.689 |       0.665 |             0.2 |              0.2 |       710 |     1,212 |        31.3 |
|  33 | woke       | drift candidate |      0.582 |       0.647 |             0.4 |              0.5 |       345 |       512 |        31.8 |
|  34 | bridge     | control         |      0.700 |       0.613 |             0.3 |              0.3 |     5,191 |     2,090 |        32.7 |
|  35 | tablet     | own             |      0.713 |       0.480 |             0.5 |              0.2 |       761 |       142 |        33.7 |
|  36 | bread      | control         |      0.723 |       0.643 |             0.2 |              0.2 |     1,023 |       981 |        34.0 |
|  37 | corona     | drift candidate |      0.768 |       0.460 |             0.5 |              0.2 |       306 |       128 |        34.3 |
|  38 | positive   | drift candidate |      0.721 |       0.680 |             0.2 |              0.2 |     2,112 |     2,537 |        34.7 |
|  39 | viral      | drift candidate |      0.712 |       0.712 |             0.2 |              0.1 |       470 |     1,061 |        35.0 |
|  40 | essential  | drift candidate |      0.680 |       0.597 |             0.7 |              0.5 |     1,104 |     1,276 |        36.2 |
|  41 | coffee     | control         |      0.720 |       0.634 |             0.4 |              0.3 |     3,399 |     2,340 |        38.5 |
|  42 | mountain   | control         |      0.794 |       0.685 |             0.3 |              0.2 |     3,162 |     1,755 |        40.7 |
|  43 | doctor     | control         |      0.710 |       0.703 |             0.5 |              0.5 |     2,717 |     2,232 |        41.3 |
|  44 | apple      | drift candidate |      0.721 |       0.670 |             0.5 |              0.4 |     5,399 |     4,158 |        42.0 |
|  45 | wine       | control         |      0.827 |       0.740 |             0.3 |              0.1 |     4,428 |     3,010 |        42.7 |
|  46 | surge      | own             |      0.743 |       0.724 |             0.4 |              0.3 |     1,983 |     2,533 |        43.2 |
|  47 | piano      | control         |      0.794 |       0.706 |             0.7 |              0.7 |     1,038 |       703 |        45.8 |
|  48 | river      | control         |      0.858 |       0.766 |             0.4 |              0.3 |     6,503 |     3,369 |        45.8 |
|  49 | baseball   | control         |      0.838 |       0.782 |             0.5 |              0.6 |     8,095 |     3,538 |        47.3 |

### Reading the table

* **The ranking clearly separates drift candidates from control words.** The 9 controls all fall in the bottom 16 positions, with cos_cont 0.70–0.86, cos_align 0.61–0.78 and NN@10 0.2–0.7. The top 13 positions are all drift candidates. For reference, an ordinary word (5,000 random words that occur at least 50 times in each period; `drift_background_stats.md`) has median cos_cont 0.742, cos_align 0.596 and NN@10 0.3. The top five words are below the 1st percentile of that distribution on all three measures (`drift_percentiles.md`).
* **The most drifted words are mostly *referent* changes, made visible by lower-casing.** *zoom* (camera zoom → the video-call company), *pence* (the British currency in business news → Mike Pence), *ai* (Ai Weiwei → artificial intelligence) and *meta* (crossword "meta" puzzles → Meta Platforms) are cases where one lower-cased token covers two unrelated entities, and the dominant one switched between the decades. *distancing* is a true usage change: from "distancing himself from" to "social distancing". *trump* has the second-lowest cos_cont (0.357), because the businessman of P1 became the president of P2, with 49 × more mentions.
* **COVID vocabulary drifted strongly:** *booster, variant, lockdown, mask, quarantine*, and also *delta* (airline → variant) and *stream / streaming / podcast* (media).
* **Some candidates did not drift in this corpus**, and the neighbours explain why. *apple* is the company in **both** periods (M1: *iphone, ipad, itunes*; M2: *microsoft, google, iphones*), so the fruit → company change happened before 2005. *corona* is the Queens neighbourhood (Corona, Flushing, Elmhurst) in both periods: the virus is written *coronavirus*, which is a separate token. *essential* keeps its neighbours (NN@10 = 0.7). *viral* already had its internet sense in P1 (M1: *memes, youtube, lonelygirl15*; M2: *tiktok, memes, unboxing*). *positive* keeps its "test result" sense, but the topic moves from doping (*epo, amphetamines*) to COVID testing (*asymptomatic, pcr*). That is a change of topic, not of meaning, and its cosines are those of an ordinary word. *woke* is still mostly "woke up" in news text (M1 and M2: *awoke, wakes, waking*). Its political sense is too rare in P2 to dominate the vector.
* **Measures disagree on rare words.** *corona* (128 occurrences in P2) and *tablet* (142) have high cos_cont (0.77, 0.71) but low cos_align (0.46, 0.48). A word that is rare in P2 gets few updates during continued training, so M2 stays close to M1 whatever its usage. M2s, on the other hand, learns a noisy vector from 128 occurrences. The two failure modes point in opposite directions, which is why we rank by all three.

### Spearman correlations between the measures

**Table 18. Spearman ρ between the drift measures and log-frequency** (`spearman_targets.md`, `spearman_background.md`)

| Pair | 49 target words | 5,000 random words (freq ≥ 50 in both periods) |
|---|---:|---:|
| cos_cont vs cos_align | **0.880** (p = 9e-17) | **0.473** |
| cos_cont vs NN@10 | **0.743** (p = 1e-9) | **0.238** |
| cos_align vs NN@10 | **0.662** (p = 2e-7) | **0.531** |
| NN@10(M1,M2) vs NN@10(M1,M2s) | 0.858 | 0.834 |
| cos_cont vs log freq in P2 | 0.258 (p = 0.07) | **−0.356** |
| cos_align vs log freq in P2 | 0.361 (p = 0.01) | **+0.448** |

All correlations in the background column have p < 1e-17.

On the target words the three measures agree strongly (ρ = 0.66–0.88). These words span a wide range of real drift, from *zoom* to *river*, and all three measures detect large changes. On ordinary words, which mostly did not drift, the agreement is much weaker. The frequency correlations show why: **the two cosine measures have opposite frequency biases.** cos_cont *decreases* with P2 frequency (ρ = −0.36). Continued training restarts the learning rate, so frequent P2 words receive many updates and move away from M1, while rare ones barely move. cos_align *increases* with frequency (ρ = +0.45), because independently trained vectors of rare words are noisy in both models. This is the well-known frequency effect in drift measurement [Hamilton et al. 2016]. When there is no real change, these artefacts dominate. It also supports our rank-averaged ranking. The two neighbour-overlap variants agree closely (ρ ≈ 0.85), so the alignment-free measure behaves the same whether P2 is modelled by M2 or by M2s.

### Neighbours of the five most drifted and the two most stable words

**Table 19. 8 nearest neighbours in M1 and in M2** (M2 neighbours among words seen ≥ 10 times in P2; `drift_neighbours.md`)

|            |                                                           M1 (2005-2014) neighbours |                                                               M2 (2015-2025) neighbours |
|-----------:|------------------------------------------------------------------------------------:|----------------------------------------------------------------------------------------:|
|       zoom |                       easyshare, zeiss, megapixel, pentax, telephoto, d50, m8, slrs | facetime, videoconferencing, virtual, seders, skype, schoolwork, conferencing, remotely |
|      pence |         kronor, petrohawk, unitab, graincorp, bpb, valuing, ferrovials, undervalues |                             mike, pences, vice, kaine, pompeo, huckabee, kamala, harris |
|         ai |                            weiwei, weiweis, qiang, guo, xiaogang, cai, artist, zhen |         artificial, generative, chatgpt, chatbots, deepseek, chatbot, anthropic, openai |
| distancing | distanced, disqualifying, assailing, emboldening, shies, rebuking, steeling, shying |         masks, quarantines, social, mask, precautions, lockdowns, masking, restrictions |
|       meta |          conceals, cluing, rebus, clued, insightful, punny, digressive, cruciverbal |               metas, facebooks, facebook, google, zuckerberg, openai, googles, twitters |
|      river |  hudson, tributary, brahmaputra, anacostia, liffey, housatonic, tigris, tributaries |                  tributary, hudson, tigris, tiber, mekong, thames, yangtze, tributaries |
|   baseball |              baseballs, league, chass, volquez, leagues, leaguers, edinson, pitcher |                         baseballs, mlb, league, leagues, mlbs, ichiro, yankees, pitcher |

Every M2 list matches the new referent: *zoom* → *facetime, videoconferencing, skype*. *pence* → *mike, vice, kaine, pompeo*. *ai* → *artificial, generative, chatgpt, openai*. *distancing* → *masks, quarantines, lockdowns*. *meta* → *facebook, zuckerberg*. The most stable words keep the same kind of neighbours: *river* keeps rivers and tributaries, and *baseball* keeps league and pitcher terms. Only the named players change (*volquez, edinson* → *ichiro, yankees*), and the shorthand *mlb* becomes more common.

### Why unaligned comparisons are meaningless

Word2Vec's objective depends only on dot products between word and context vectors. Applying any orthogonal rotation Q to all vectors (and contexts) gives an equally good model. Two separately trained models (M1 and M2s, or M1 and GN) therefore end up in **arbitrarily rotated** coordinate systems. The k-th coordinate of M1 and the k-th coordinate of M2s do not refer to the same thing, so cos(M1[w], M2s[w]) compares a word with an unrelated vector. It measures the accidental angle between two coordinate systems, not a change of meaning. For GN it is even worse: GN was trained on a different corpus, with a different vocabulary and casing, and is equally arbitrary up to rotation. Only M2 escapes this problem, because it *inherits* M1's coordinates. Alignment (R) or alignment-free measures (NN@10) are needed for every other pair.

**Table 20. The same word compared across spaces, for three stable control words** (`unaligned_demo.md`)

|     word |   cos(M1,M2) [continued] |   cos(M1,M2s) [unaligned] |   cos(M1,M2s R) [aligned] |   cos(M1,GN) [unaligned] |
|---------:|-------------------------:|--------------------------:|--------------------------:|-------------------------:|
|    river |                   0.8578 |                    0.0393 |                    0.7656 |                  0.02648 |
|   coffee |                   0.7197 |                    0.1921 |                    0.6341 |                 -0.03764 |
| baseball |                   0.8376 |                    0.2151 |                    0.7824 |                 -0.02125 |

**Table 21. The same word vs. a random pair of different words** (19,470 frequent words that are in M1, M2s and GN; 20,000 random pairs; `unaligned_baseline.md`)

|           M1 vs |   n words |   cos of the two mean vectors |   same word: mean cos |   random pair: mean cos |   same word, centred |   random pair, centred |
|----------------:|----------:|------------------------------:|----------------------:|------------------------:|---------------------:|-----------------------:|
| M2s (unaligned) |    19,470 |                         0.742 |                0.1096 |                 0.08982 |              0.02306 |              0.0004421 |
| M2s R (aligned) |    19,470 |                        0.9998 |                 0.594 |                  0.1198 |               0.5383 |             -0.0005725 |
|  GN (unaligned) |    19,470 |                      -0.08141 |             -0.006375 |               -0.007616 |            0.0002413 |             -0.0009254 |

These three words are among the most stable in the corpus. The meaningful measures (continued: 0.72–0.86; aligned: 0.63–0.78) agree that they hardly changed. Without alignment, *river* would score **0.04** against M2s and **0.03** against GN, which would put it among the "most drifted" words in the vocabulary. *coffee* would get −0.04 against GN and *baseball* −0.02, a *negative* similarity of a word with itself. Table 21 shows that these numbers carry no information. Without alignment, the mean cosine of a word with **itself** (0.110 for M2s, −0.006 for GN) is about the same as the cosine of two **random different** words (0.090 and −0.008).

The small positive value for M2s is not semantic. Both models share a dominant mean direction (the cosine of the two mean vectors is 0.74), probably because gensim derives each word's initial vector from a hash of the word and the same `seed=42`, so shared words start from identical random vectors. After each space's mean vector is removed, same-word and random-pair cosines are 0.023 and 0.000. After Procrustes alignment, the same word scores 0.538 (centred) while random pairs stay at 0.000, so the aligned measure is specific to the word.

---

## 2.6 The pretrained model's view

**Setup.** GN neighbours are searched only among words of M1's vocabulary, mapped to GN with the rule of 2.4, as required. To make the three neighbour lists exactly comparable, GN, M1 and M2 all search the **same candidate set C**: the 45,467 M1 words that GN can look up *and* that occur at least 10 times in P2. Any difference between lists is then caused by the models, not by the candidate words. The query vector for GN is GN[lookup(w)]. All per-word lists are in `gn_neighbours.md`, and the overlaps are in `gn_overlap.md`.

**Table 22. Mean NN@10 between GN and the two NYT models** (`gn_overlap_summary.md`; paired Wilcoxon signed-rank test over words)

|           words |   n |   mean NN@10(GN,M1) |   mean NN@10(GN,M2) |   mean NN@10(M1,M2) |   #closer to M1 |   #closer to M2 |   #ties |   Wilcoxon p (GN-M1 vs GN-M2) |
|----------------:|----:|--------------------:|--------------------:|--------------------:|----------------:|----------------:|--------:|------------------------------:|
|             all |  49 |              0.2286 |              0.2286 |              0.3388 |              14 |              14 |      21 |                        0.9909 |
|         control |   9 |              0.3444 |              0.3222 |              0.5111 |               4 |               2 |       3 |                        0.5938 |
| drift candidate |  30 |                0.18 |                0.17 |                0.28 |               8 |               9 |      13 |                        0.8863 |
|             own |  10 |                0.27 |                0.32 |                0.36 |               2 |               3 |       5 |                        0.4375 |

**Which period does GN resemble more? Neither, on average.** Over all 49 words, NN@10(GN, M1) = NN@10(GN, M2) = 0.229. 14 words are closer to M1, 14 closer to M2 and 21 are ties (Wilcoxon p = 0.99). Both overlaps are much lower than the overlap between the two NYT models (0.339), and for the controls 0.34 vs 0.51. GN is mainly a model of *a different corpus*, and that difference is larger than any decade effect. The per-word picture is more informative, and the two factors the assignment points to explain most of it.

**Table 23. GN vs. M1 vs. M2 for selected words** (top-5 of the top-10 lists within C; full lists in `gn_neighbours.md`)

| word | GN key | GN neighbours | M1 neighbours | M2 neighbours | NN@10 GN–M1 | NN@10 GN–M2 |
|---|---|---|---|---|---:|---:|
| zoom | zoom | zooming, zooms, panoramic, scrolling, zoomed | camera, lenses, heftier, reflex, toggling | facetime, videoconferencing, virtual, skype, schoolwork | 0.2 | 0.0 |
| pence | pence | cents, euros, kroner, hbos, rupees | valuing, undervalues, cents, billion, share | mike, vice, kaine, pompeo, huckabee | 0.3 | 0.0 |
| distancing | distancing | distanced, isolating, isolate, transcending, separating | distanced, disqualifying, assailing, emboldening, rebuking | masks, quarantines, social, mask, precautions | 0.1 | 0.0 |
| stream | stream | streams, streaming, torrent, tributary, creek | streaming, streams, torrent, steady, trickle | documentaries, hulu, streaming, movies, tv | 0.6 | 0.1 |
| lockdown | lockdown | quarantine, curfew, shutdown, evacuation, siege | siege, curfews, quetta, manhunt, gunfight | quarantine, pandemic, quarantines, curfew, isolation | 0.2 | 0.3 |
| vaccine | vaccine | vaccines, vaccination, vaccinations, vaccinated, vaccinate | flu, vaccines, antibiotic, antiviral, chickenpox | vaccines, doses, pfizer, astrazeneca, vaccination | 0.3 | 0.5 |
| ai | ai | che, te, mai, ti, sui | weiwei, qiang, guo, cai, artist | artificial, technology, bots, weiwei, tech | 0.0 | 0.0 |
| tesla | tesla | kelvin, newtons, watts, magnetic, neutron | teslas, motors, roadster, vauxhall, supercar | teslas, musk, elon, automaker, motors | 0.0 | 0.0 |
| uber | uber | super, insanely, ultra, fabulously, brainy | airbnb, yelp, app, hailing, sidecar | hailing, ride, drivers, airbnb, driverless | 0.0 | 0.0 |
| apple | apple | apples, pear, fruit, berry, pears | apples, iphone, ipad, itunes, iphones | apples, microsoft, google, iphones, sonos | 0.1 | 0.1 |
| corona | corona | nebula, galaxies, enceladus, comet, galaxy | queens, flushing, lefferts, woodhaven, rego | flushing, queens, woodhaven, bushwick, rego | 0.0 | 0.0 |
| isis | Isis | athena, galapagos, salix, prometheus, collaborations | syria, airstrikes, militants, syrian, merga | islamic, syria, qaeda, mosul, iraq | 0.0 | 0.0 |

**1. When GN was trained (2013).** GN predates every P2 sense change, so for the strongly drifted words it agrees with **P1 and has zero overlap with P2**: *zoom* (camera; 0.2 vs 0.0), *pence* (currency; 0.3 vs 0.0), *distancing* (0.1 vs 0.0), *stream* (water and generic "streaming"; 0.6 vs 0.1), *delta* (0.1 vs 0.0) and *streaming* (0.1 vs 0.0). GN has no idea of social distancing, Zoom calls or Vice-President Pence. The pattern reverses only where P1's NYT usage was **narrower** than general web news: P1's *lockdown* is military and police (*siege, manhunt, quetta*), while GN's general sense (*quarantine, curfew, shutdown*) happens to look like the pandemic usage of P2 (0.2 vs 0.3). Likewise, P1's *podcast* means the NYT Book Review podcast (its neighbours are critics: *tanenhaus, kakutani*), while GN and M2 both have the generic medium (0.0 vs 0.2). So "GN resembles P1" holds for exactly the words whose meaning changed after 2013. For words whose NYT usage is idiosyncratic in either period, both overlaps are low.

**2. Case-sensitivity: GN disagrees with *both* NYT models when lower-casing merged a name with a common word.** Our rule picks GN's lower-case entry, and in GN that entry is the common word, because Google News keeps case. GN's *ai* is Italian function words (*che, te, mai*), *tesla* is physics units, *uber* is the German prefix (*super, ultra*), *apple* is fruit, *corona* is astronomy, *isis* → `Isis` is mythology and company names, and *meta* is "semantic, referential". In the NYT corpus, which we lower-cased, these tokens are dominated by the *name*: Ai Weiwei, Tesla Motors, Uber, Apple Inc., Corona (Queens), the Islamic State. So GN–M1 and GN–M2 are both 0.0, even when M1 and M2 agree with each other (e.g. *corona* 0.6, *apple* 0.7, *tesla* 0.4).

Querying GN with the capitalised form instead (`gn_casing.md`) brings back the named sense where it exists in 2013: `Tesla` → *teslas, daimler, automaker* (NN@10 with M1/M2 = 0.3/0.4 instead of 0/0), `Delta` → *airline, lufthansa, qantas* (0.3/0.1), `Ai` → *weiwei, zhang* (0.2/0.1), `Streaming` (0.4/0.2). But it hurts common words: `Bread` → *bakery, panera, babka*, giving 0.0 instead of 0.5. On average the capitalised form is *not* better (drift candidates: 0.153 vs 0.180 with M1; `gn_casing_summary.md`). **No single casing rule works**, because a lower-cased NYT token mixes senses in a word-specific proportion. This is a direct cost of the lower-casing decision of Part 1.3. It would matter for using GN in Parts 3–4, for both dense retrieval and query expansion, for exactly the entity-heavy words where drift is largest.

---

## 2.7 Visualising the drift

![Figure 2](../results/part2/drift_pca.png)

**Figure 2.** Four drifted words, each with its 8 nearest neighbours in M1 (blue circles, M1 vectors) and in M2 (orange squares, M2 vectors), projected with a PCA fitted on the 18 unit vectors of each panel. The arrow goes from the word's M1 position to its M2 position (`results/part2/drift_pca.png`).

**Choice of words.** We plot four of the six words with the lowest cos_cont, chosen to show four kinds of change rather than the strict top four by drift rank (which would include two very similar name collisions, *pence* and *ai*): a product name (*zoom*), an acronym vs. a person (*ai*), a new collocation (*distancing*) and a person whose role changed (*trump*). The words are set in `config.PLOT_WORDS`. Their cos_cont values are 0.27–0.36, and *trump* is 11th by mean rank only because its NN@10 (0.2) keeps *donald, trumps*.

**What the plots show.** In every panel the M1 neighbourhood and the M2 neighbourhood form two separate clusters, and the word's arrow leads from one to the other. *zoom* moves from camera models (*pentax, megapixel, telephoto*) to remote meetings (*videoconferencing, skype, facetime, schoolwork*). *ai* moves from the Chinese art scene (*weiwei, xiaogang*) to *chatgpt, openai, anthropic*. *distancing* moves from verbs of political positioning (*rebuking, assailing*) to *masks, lockdowns, restrictions*. *trump* moves from his family and real-estate world (*ivana, ivanka, helmsley*) to *president, obama, biden*. *donald* appears on both sides, and its two copies are far apart: the neighbours drifted too.

**Why one plot for M1 and M2 is legitimate, but not for M1 and GN.** M2 is not an independent model. It *is* M1, trained further with the same objective, starting from M1's vectors (word and context matrices). The coordinate system is therefore inherited, and positions in M1 and M2 can be compared directly. Ordinary words barely move: the median cos_cont of a random vocabulary word is 0.74, and the control words reach 0.70–0.86. So a long arrow reflects a change in the word's usage, not a change of axes. GN is trained independently and is defined only up to an arbitrary rotation. Its vectors have no relation to M1's coordinates: the same word scores −0.006 on average, the same as random pairs (Table 21). A joint PCA of M1 and GN vectors would split the points into an "M1 cloud" and a "GN cloud". The arrows would measure the rotation between the two models, not meaning. To plot GN, we would first have to align it to M1 with Procrustes, as we did for M2s.

**Why PCA (not t-SNE).** (i) PCA is **linear**: the arrow in the plot is the exact projection of the difference vector M2[w] − M1[w], and relative distances are preserved, up to the discarded dimensions. (ii) It is **deterministic** and has no tuning parameters. (iii) Each axis reports its explained variance (PC1 25–39 %, PC2 9–10 %), so the reader can see how much of the 300-D geometry is shown. t-SNE suits large point sets with local cluster structure. With 18 points its perplexity must be tiny, it distorts distances non-linearly (arrow lengths would mean nothing), and its layout changes with the random seed. **Limitations:** the projection is fitted *per panel*, so arrow lengths cannot be compared across panels (use cos_cont for that). Two dimensions capture only about 35–50 % of the variance of these points, so points that look close may not be close in 300-D.

![Figure 3](../results/part2/drift_measures_scatter.png)

**Figure 3.** cos_cont (x) against cos_align (y) for the target words (marker size = NN@10) over 5,000 random vocabulary words (grey). Drift candidates (orange) fill the low-similarity tail, and the control words (blue) sit in the upper-right core with the ordinary words (`results/part2/drift_measures_scatter.png`).

---

## 2.8 Emerging words and temporal analogues

### (a) Emerging words

**Table 24. The 20 most frequent P2 words that are not in M1's vocabulary** (fewer than 10 occurrences in P1; `emerging_words.md`)

|   rank |           word |   freq_P2 |   freq_P1 |
|-------:|---------------:|----------:|----------:|
|      1 |    coronavirus |    17,777 |         4 |
|      2 |          covid |     7,511 |         0 |
|      3 |         tiktok |     1,933 |         0 |
|      4 |         brexit |     1,582 |         0 |
|      5 |           kyiv |     1,435 |         2 |
|      6 |         wordle |     1,349 |         3 |
|      7 |        omicron |     1,167 |         0 |
|      8 |       zelensky |     1,025 |         0 |
|      9 |         macron |       993 |         2 |
|     10 |       stitcher |       825 |         2 |
|     11 |           audm |       778 |         0 |
|     12 | cryptocurrency |       749 |         1 |
|     13 |          musks |       732 |         6 |
|     14 |      volodymyr |       730 |         5 |
|     15 |          metoo |       710 |         0 |
|     16 |          lgbtq |       690 |         1 |
|     17 |         crypto |       670 |         9 |
|     18 |           zika |       622 |         7 |
|     19 |      lockdowns |       569 |         7 |
|     20 |    radiopublic |       475 |         0 |

The list is a timeline of 2015–2025 news. The pandemic: *coronavirus, covid, omicron, lockdowns*, and *zika* (2016). Politics: *brexit, macron, metoo, lgbtq*. The war in Ukraine: *kyiv, zelensky, volodymyr*. Technology and culture: *tiktok, cryptocurrency, crypto, wordle*. *musks* shows Elon Musk's rise in the news (as a possessive). *kyiv* is a **spelling change**, not a new entity: the NYT switched from *Kiev* to *Kyiv*, so an older query would miss newer articles even though nothing about the city changed. *stitcher, audm* and *radiopublic* are not news vocabulary at all. They come from the "listen to this article / podcast on Stitcher, Audm, RadioPublic" boilerplate in P2 lead paragraphs, another artefact of how the dataset was built (like the slideshow captions of 2.1).

### (b) Temporal analogues

For each word w we list the 5 M1 words closest to M2[w] (directly comparable, because M2 continued from M1) and the 5 M1 words closest to M2s[w] R (after Procrustes alignment), excluding w itself. *covid, tiktok* and *brexit* have no M1 vector at all. Their M2 vectors were learned only from P2 text, but in M1's coordinate system, and that is exactly what makes this lookup possible.

**Table 25. Temporal analogues: "what played this role in 2005–2014?"** (cosine in brackets; `temporal_analogues.md`)

|      word |   freq_P1 |   freq_P2 |   in M1 vocab |                                                               M1 words closest to M2[w] |                                                          M1 words closest to M2s[w] R |
|----------:|----------:|----------:|--------------:|----------------------------------------------------------------------------------------:|--------------------------------------------------------------------------------------:|
|     covid |         0 |     7,511 |         False |                     flu (0.63), ebola (0.60), h1n1 (0.58), vaccine (0.56), swine (0.56) |                       ebola (0.58), flu (0.58), swine (0.52), h1n1 (0.51), hiv (0.51) |
|      zoom |       158 |       669 |          True |     animatedly (0.47), goofing (0.46), keypad (0.44), conversing (0.43), yakking (0.43) |        animatedly (0.45), evite (0.45), goofing (0.44), laptops (0.43), keypad (0.42) |
|     trump |     1,208 |    59,290 |          True |                   obama (0.60), bush (0.57), romney (0.52), pres (0.51), kibakis (0.51) |                obama (0.64), romney (0.53), barack (0.53), obamas (0.53), mitt (0.52) |
|     biden |       823 |    17,609 |          True |               obama (0.69), bush (0.64), barack (0.52), obamas (0.52), president (0.50) |        obama (0.67), bush (0.62), administration (0.51), obamas (0.50), romney (0.49) |
|    tiktok |         0 |     1,933 |         False |        youtube (0.62), facebook (0.55), myspace (0.53), twitter (0.53), hashtags (0.50) |        youtube (0.60), facebook (0.55), myspace (0.52), twitter (0.51), wechat (0.50) |
| instagram |       552 |     2,668 |          True |    twitter (0.58), facebook (0.55), youtube (0.54), oversharing (0.53), hashtags (0.53) |   twitter (0.60), facebook (0.59), instagrams (0.53), youtube (0.52), hashtags (0.52) |
|   netflix |       702 |     3,971 |          True |                            hbo (0.54), syfy (0.51), movie (0.49), dvd (0.48), wb (0.47) |             hbo (0.52), syfy (0.50), sitcom (0.47), megahit (0.47), portlandia (0.47) |
|      isis |       400 |     1,582 |          True |              qaeda (0.63), militants (0.62), sunna (0.60), ansar (0.59), islamic (0.58) |     qaeda (0.63), militants (0.60), insurgents (0.59), shabab (0.56), islamist (0.56) |
|  pandemic |       284 |    15,223 |          True | recession (0.56), downturn (0.53), hurricane (0.49), katrina (0.45), stillbirths (0.45) | recession (0.54), downturn (0.52), hurricane (0.48), slackened (0.46), katrina (0.45) |
|    brexit |         0 |     1,582 |         False |                tories (0.51), austerity (0.46), labour (0.46), blairs (0.46), eu (0.45) |               austerity (0.53), tories (0.51), eu (0.49), cafta (0.45), blairs (0.45) |

**Analogues that make sense.**
* *covid* → **flu, ebola, h1n1, swine**: the epidemics that P1 news covered (2009 swine-flu pandemic, 2014 Ebola).
* *tiktok* → **youtube, facebook, myspace, twitter**: the social and video platforms of P1. *myspace* is a nice period detail.
* *trump* and *biden* → **obama, bush, romney**: the **role** of "the president / the presidential candidate" maps to the people who held it in P1. Biden was already in P1 (as Vice-President), but his P2 role is better matched by *obama* than by his own P1 self.
* *instagram* → **twitter, facebook**: the social networks of the time.
* *isis* → **qaeda, militants, insurgents, shabab**: the jihadist group that dominated P1 coverage.
* *netflix* → **hbo, syfy, movie, wb**: in P1, Netflix's neighbours were distribution services (*hulu, tivos, roku, movielink*). In P2 it produces and commissions shows, and that role was played in P1 by TV networks and studios (HBO, Syfy, WB).
* *pandemic* → **recession, downturn, hurricane, katrina**: not a synonym but a **functional** analogue. In P2, "the pandemic" is the disruptive event that frames everything ("before the pandemic"). In P1 that role was played by the Great Recession and Hurricane Katrina.

**Analogues that fail, and why.**
* *zoom* → **animatedly, goofing, keypad, conversing, yakking**: these words describe the activity (chatting, people on calls) but name no P1 counterpart. Video-calling was niche in P1. *skype* occurs only 353 times in P1, so no single P1 word played Zoom's role. When a concept is genuinely new, the nearest P1 vectors describe its *contexts*, not a predecessor.
* *brexit* → **tories, austerity, labour, blairs, eu**: these are the topic's **context** (UK politics), not an analogue. There was no comparable event in P1, and the method can only return the words of the surrounding discourse.
* Even the good lists mix in noise from rare words (*kibakis* for *trump*, *stillbirths* for *pandemic*, *cafta* for *brexit*). These are low-frequency M1 words with noisy vectors that happen to lie near the query. A frequency threshold on the candidate words would remove them.
* Analogues can be **biased by the coordinate system**. M2[w] for a new word is trained into a space that itself drifted (P2 neighbours moved too), so "nearest M1 word" mixes "same role" with "same topic". The method works best for words that have a clear one-to-one predecessor (a platform, a disease, an office holder), and worst for events and new kinds of things.

**The two methods agree.** The M2 and M2s R lists share most of their words (e.g. *covid*: 4 of 5; *tiktok*: 4 of 5; *isis*: 2 of 5 plus close variants). The analogues therefore do not depend on whether P2 is modelled by continued training or by independent training plus alignment.

---

## Bonus: phrase-aware models

For the "phrase detection with gensim `Phrases`" bonus, two more models were trained with **exactly the recipe of this part**:
* **M1p**: Word2Vec on corpus_P1 after phrase joining;
* **M2p**: M1p continued on the phrased corpus_P2.

The phrase model has 105,991 phrases (e.g. *middle_east, new_york, supreme_court*). M1p's vocabulary is 134,145, including 72,944 phrases. M2p's is 150,305 (+16,160). Phrases repair the multi-word failure seen in Part 3.3: *middle_east* gets the neighbours *mideast, north_africa, arab_world, israeli_palestinian*. Details and the retrieval evaluation are in the Bonus section of the Part 4 report (`src/phrases/`, `python src/main.py phrases`).

## 2.9 Where each required output is produced

| Requirement | Code | Output in `results/part2/` |
|---|---|---|
| 2.1 M1: vocabulary, training time, machine; sanity neighbours | `part2/embeddings.py: train_m1, machine_info`; `part2/run.py` | `models`, `sanity_neighbours_M1`, `summary.json → machine` |
| 2.2 M2: new vocabulary, words added, time | `part2/embeddings.py: train_m2_continued` | `models`, `summary.json → M2_*` |
| 2.3 M2s: vocabulary, time | `part2/embeddings.py: train_m2s` | `models` |
| 2.4 GN lookup rule | `part2/embeddings.py: prepare_gn, gn_key` | `gn_lookup`, `summary.json → 2.4_*` |
| 2.5 three measures, sorted table, Spearman, neighbours, unaligned demo | `part2/drift.py` (`fit_procrustes`, `DriftAnalysis`, `correlations`), `part2/space.py` | `drift_table`, `drift_percentiles`, `drift_background_stats`, `spearman_targets`, `spearman_background`, `drift_neighbours`, `unaligned_demo`, `unaligned_baseline`, `drift_measures_scatter.png`; R in `data/models/procrustes_R_M2s_to_M1.npy` |
| 2.6 GN neighbours within M1's vocabulary, NN@10 with M1 / M2 | `part2/gn_view.py: GNView` | `gn_overlap`, `gn_overlap_summary`, `gn_neighbours`, `gn_casing`, `gn_casing_summary` |
| 2.7 drift plots | `part2/visualise.py: drift_figure` | `drift_pca.png` |
| 2.8 emerging words, temporal analogues | `part2/emerging.py` | `emerging_words`, `temporal_analogues` |

## Assumptions

* **Neighbour candidate sets.** M1 neighbours are searched among M1's vocabulary. M2/M2s neighbours are searched among words with at least 10 occurrences in P2, which excludes M2's stale, never-updated P1 vectors. For 2.6, all three models search the same set C (M1 vocabulary ∩ GN-lookupable ∩ seen ≥ 10 times in P2, 45,467 words). C is a subset of M1's vocabulary, as required. In every case the query word itself is excluded from its own neighbours.
* **Anchors for Procrustes.** We take "most frequent" to mean M1 corpus frequency, which is gensim's vocabulary order. Vectors are length-normalised before fitting and before every cosine. No mean-centring is applied, as prescribed.
* **Drift ranking** is the mean of the three per-measure ranks (justified in 2.5). "Five most-drifted" and "two most stable" refer to this ranking.
* **Own words** were chosen *before* looking at the results, for plausible sense changes. Two (*crypto, influencer*) had to be replaced because they are not in M1's vocabulary. A word with fewer than 10 occurrences in P1 cannot have a measurable drift.
* **Plot words** (2.7) are four of the six words with the lowest cos_cont, chosen for variety (see 2.7). The default code path (`PLOT_WORDS = None`) plots the top-4 drift candidates instead.
* **GN** is loaded with `limit=1_000_000`, as suggested. Its lookups therefore miss rare GN entries. 94.8 % of M1's vocabulary is still found.
* **Frequencies** in the tables are raw token counts in our corpora, computed with the shared tokeniser. They include words below `min_count`, which gensim's vocabulary does not keep.

## AI use

I used AI coding assistants in this assignment: Claude (Anthropic, through Claude Code) and Google Antigravity. I used them to implement the code part by part and to help prepare the write-up, under my supervision: I checked the design choices, ran the scripts, verified the outputs against the data and made changes where needed. The final report is `CS533.tex` (compiled to PDF).
