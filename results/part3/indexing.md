|                                         |   seconds |   memory_MB |   collection terms known |   docs without embedding |
|----------------------------------------:|----------:|------------:|-------------------------:|-------------------------:|
| ('C1', 'load text + tokenise (shared)') |     6.525 |             |                          |                          |
|         ('C1', 'BM25 (sparse |V| x N)') |     2.647 |       47.96 |                          |                          |
|       ('C1', 'TF-IDF (sparse |V| x N)') |     2.421 |       47.96 |                          |                          |
|            ('C1', 'QE candidates (M1)') |    0.1508 |       72.55 |                          |                          |
|              ('C1', 'Dense M1 (tfidf)') |     1.063 |       198.7 |                   63,398 |                        0 |
|                ('C1', 'Dense M1 (sif)') |     1.123 |       198.7 |                   63,398 |                        0 |
|            ('C1', 'QE candidates (M2)') |    0.2042 |        75.7 |                          |                          |
|              ('C1', 'Dense M2 (tfidf)') |     1.061 |       198.7 |                   66,151 |                        0 |
|                ('C1', 'Dense M2 (sif)') |     1.151 |       198.7 |                   66,151 |                        0 |
|           ('C1', 'QE candidates (M2s)') |     0.122 |       55.46 |                          |                          |
|             ('C1', 'Dense M2s (tfidf)') |     0.945 |       198.7 |                   48,466 |                        0 |
|               ('C1', 'Dense M2s (sif)') |      1.12 |       198.7 |                   48,466 |                        0 |
|            ('C1', 'QE candidates (GN)') |     2.337 |       122.8 |                          |                          |
|              ('C1', 'Dense GN (tfidf)') |     1.082 |       198.7 |                  107,335 |                        0 |
|                ('C1', 'Dense GN (sif)') |     1.432 |       198.7 |                  107,335 |                        0 |
| ('C2', 'load text + tokenise (shared)') |     8.088 |             |                          |                          |
|         ('C2', 'BM25 (sparse |V| x N)') |     3.097 |       57.93 |                          |                          |
|       ('C2', 'TF-IDF (sparse |V| x N)') |     2.804 |       57.93 |                          |                          |
|            ('C2', 'QE candidates (M1)') |    0.1294 |       68.13 |                          |                          |
|              ('C2', 'Dense M1 (tfidf)') |     1.587 |       241.1 |                   59,537 |                        1 |
|                ('C2', 'Dense M1 (sif)') |     1.778 |       241.1 |                   59,537 |                        1 |
|            ('C2', 'QE candidates (M2)') |    0.1918 |       73.65 |                          |                          |
|              ('C2', 'Dense M2 (tfidf)') |     1.305 |       241.1 |                   64,352 |                        1 |
|                ('C2', 'Dense M2 (sif)') |     1.407 |       241.1 |                   64,352 |                        1 |
|           ('C2', 'QE candidates (M2s)') |    0.1134 |        58.1 |                          |                          |
|             ('C2', 'Dense M2s (tfidf)') |     1.254 |       241.1 |                   50,766 |                        1 |
|               ('C2', 'Dense M2s (sif)') |     1.649 |       241.1 |                   50,766 |                        1 |
|            ('C2', 'QE candidates (GN)') |     1.696 |       118.7 |                          |                          |
|              ('C2', 'Dense GN (tfidf)') |     1.184 |       241.1 |                  103,736 |                        1 |
|                ('C2', 'Dense GN (sif)') |     2.241 |       241.1 |                  103,736 |                        1 |
