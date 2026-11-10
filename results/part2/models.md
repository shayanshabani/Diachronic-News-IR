|   model |                      trained on |   initialised from |   vocab_size |   words_added |   train_seconds |   workers |
|--------:|--------------------------------:|-------------------:|-------------:|--------------:|----------------:|----------:|
|      M1 |                   corpus_P1.txt |             random |       67,433 |               |           370.5 |         8 |
|      M2 |                   corpus_P2.txt |                 M1 |       72,581 |         5,148 |           221.8 |         8 |
|     M2s |                   corpus_P2.txt |             random |       51,738 |               |           218.7 |         8 |
|      GN | Google News (~100B words, 2013) |                  - |    1,000,000 |               |                 |           |
