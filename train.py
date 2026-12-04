"""Train a multilabel Keras classifier using the 136-film bilingual catalog."""
import base64
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SEED = 73


def train():
    from tensorflow import keras
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import f1_score
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

    films = json.loads((ROOT / 'catalog.json').read_text(encoding='utf-8'))
    classes = sorted({label for film in films for label in film['labels']})
    labels = np.array([[label in film['labels'] for label in classes] for film in films], dtype=np.float32)
    assert len(films) == len({film['id'] for film in films}) == 136
    assert sum(film['anime'] for film in films) == 50
    languages = ['plot', 'vi']

    def split(indices, count, seed):
        method = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=count, random_state=seed)
        first, second = next(method.split(np.zeros(len(indices)), labels[indices]))
        return indices[first], indices[second]

    work, test = split(np.arange(len(films)), 27, SEED)
    learn, val = split(work, 22, SEED + 1)

    def data(ids):
        return [films[index][language] for index in ids for language in languages], np.repeat(labels[ids], 2, axis=0)

    def vectorizer(text):
        return TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                               dtype=np.float32).fit(text)

    def network(width):
        keras.utils.set_random_seed(SEED)
        model = keras.Sequential([keras.Input((width,)), keras.layers.Dense(64, activation='relu'),
                                  keras.layers.Dropout(.25), keras.layers.Dense(len(classes), activation='sigmoid')])
        model.compile(keras.optimizers.Adam(.004), 'binary_crossentropy')
        return model

    train_text, train_y = data(learn)
    val_text, val_y = data(val)
    vector = vectorizer(train_text)
    transform = lambda texts: vector.transform(texts).toarray()
    model = network(len(vector.vocabulary_))
    results = model.fit(transform(train_text), train_y, validation_data=(transform(val_text), val_y),
                        epochs=36, verbose=0, batch_size=16, callbacks=[
                            keras.callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)])
    epoch = int(np.argmin(results.history['val_loss'])) + 1
    validation = model.predict(transform(val_text), verbose=0)
    threshold = float(max(np.arange(.10, .61, .025),
                          key=lambda t: f1_score(val_y, validation >= t, average='micro', zero_division=0)))
    test_text, test_y = data(test)
    scores = model.predict(transform(test_text), verbose=0)
    metrics = {
        'micro_f1': float(f1_score(test_y, scores >= threshold, average='micro', zero_division=0)),
        'macro_f1': float(f1_score(test_y, scores >= threshold, average='macro', zero_division=0)),
        'counts': {'train': len(learn), 'validation': len(val), 'test': len(test)},
        'epoch': epoch, 'threshold': threshold,
        'test_by_language': {locale: float(f1_score(test_y[i::2], scores[i::2] >= threshold, average='micro',
                                                     zero_division=0)) for i, locale in enumerate(['en', 'vi'])},
    }
    (ROOT / 'results.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    split_ids = {name: [films[index]['id'] for index in group]
                 for name, group in [('train', learn), ('validation', val), ('test', test)]}
    (ROOT / 'split.json').write_text(json.dumps(split_ids, indent=2), encoding='utf-8')
    all_text, all_y = data(range(len(films)))
    vector = vectorizer(all_text)
    production = network(len(vector.vocabulary_))
    production.fit(transform(all_text), all_y, epochs=epoch, batch_size=16, verbose=0)
    production.save(ROOT / 'cineplot.keras')

    def pack(values):
        return base64.b64encode(np.asarray(values, dtype='<f4').tobytes()).decode('ascii')

    payload = {
        'labels': classes, 'vocabulary': vector.get_feature_names_out().tolist(), 'idf': pack(vector.idf_),
        'weights': [{'shape': list(value.shape), 'data': pack(value)} for value in production.get_weights()],
        'metrics': metrics,
    }
    (ROOT / 'model.js').write_text('const MODEL_DATA = ' + json.dumps(payload, ensure_ascii=False) + ';\n',
                                 encoding='utf-8')
    demo_scores = production.predict(transform([films[0]['plot'], films[0]['vi']]), verbose=0)
    (ROOT / 'model-test.json').write_text(json.dumps(demo_scores.tolist()), encoding='utf-8')
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == '__main__':
    train()
