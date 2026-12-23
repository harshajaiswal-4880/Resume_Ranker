"""Tokenization, stop word removal and lemmatization with NLTK."""
from functools import lru_cache

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer

# Keeps technical terms whole: c++, c#, node.js, .net
_tokenizer = RegexpTokenizer(r"\.?[a-z][a-z0-9]*(?:\.[a-z0-9]+)*[+#]*")
_lemmatizer = WordNetLemmatizer()


@lru_cache(maxsize=1)
def _stop_words() -> frozenset:
    for name in ("stopwords", "wordnet"):
        try:
            nltk.data.find(f"corpora/{name}")
        except LookupError:
            try:
                nltk.data.find(f"corpora/{name}.zip")
            except LookupError:
                if not nltk.download(name, quiet=True):
                    raise RuntimeError(
                        f"NLTK data '{name}' is missing. Run: python -m nltk.downloader stopwords wordnet"
                    )
    wordnet.ensure_loaded()
    return frozenset(stopwords.words("english"))


@lru_cache(maxsize=20000)
def _lemma(token: str) -> str:
    if not token.isalpha() or len(token) <= 3:
        return token
    noun = _lemmatizer.lemmatize(token, "n")
    return noun if noun != token else _lemmatizer.lemmatize(token, "v")


def preprocess(text: str) -> list[str]:
    stops = _stop_words()
    return [_lemma(t) for t in _tokenizer.tokenize(text.lower()) if t not in stops]
