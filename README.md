# CinePlot - Movie Genre Classification

CinePlot is a Hoa Sen University team project that predicts one or more movie genres from a Vietnamese or English plot summary. The classifier uses text as input, with TF-IDF features and a TensorFlow/Keras neural network.

## My contribution

I presented the bilingual dataset, explained the genre distribution, and presented the film-level split. The split keeps both language versions of a movie in the same partition.

## Evaluation

The archived course run reported micro-F1 of 0.557 and macro-F1 of 0.248 on 28 held-out films. See [archived-results.json](archived-results.json). The included training script is a different revision of the split configuration (27 test films); this repository does not claim to reproduce the archived metric.

## Source code

`train.py` reads a local `catalog.json` prepared for the course project. It expects 136 film records, including 50 records marked as anime. Each record needs a unique `id`, an `anime` boolean, a list of genre `labels`, the English summary in `plot`, and the Vietnamese summary in `vi`.

If you have the prepared catalog and permission to use it, place it beside `train.py` and run:

```console
python -m pip install -r requirements.txt
python train.py
```

The source-code showcase includes the training script and the archived evaluation. The original browser demo, movie summaries, posters, and model exports are kept in the course bundle. For the dataset background, see the [MM-IMDb project](https://github.com/johnarevalo/gmu-mmimdb).
