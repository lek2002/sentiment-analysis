"""
Text Preprocessor
=================
Handles all NLP pre-processing steps before features are extracted.
"""

import re
import string
import unicodedata

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download required NLTK assets once
for resource in ("punkt", "stopwords", "wordnet", "omw-1.4", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)


class TextPreprocessor:
    """
    Cleans and normalises raw review text.

    Steps applied (in order):
        1. Unicode normalisation
        2. Lower-casing
        3. URL / email removal
        4. HTML tag stripping
        5. Contraction expansion (basic)
        6. Punctuation removal
        7. Number removal (optional)
        8. Tokenisation
        9. Stop-word removal
        10. Lemmatisation
    """

    CONTRACTIONS = {
        "won't": "will not", "can't": "cannot", "n't": " not",
        "'re": " are", "'s": " is", "'d": " would", "'ll": " will",
        "'t": " not", "'ve": " have", "'m": " am",
    }

    def __init__(self, remove_numbers: bool = True, min_token_len: int = 2):
        self.remove_numbers = remove_numbers
        self.min_token_len = min_token_len
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))

    # ------------------------------------------------------------------

    def clean(self, text: str) -> str:
        """Full pipeline: returns a cleaned string ready for vectorisation."""
        if not isinstance(text, str) or not text.strip():
            return ""

        text = self._normalise_unicode(text)
        text = text.lower()
        text = self._remove_urls(text)
        text = self._remove_html(text)
        text = self._expand_contractions(text)
        text = self._remove_punctuation(text)
        if self.remove_numbers:
            text = re.sub(r"\d+", "", text)
        text = re.sub(r"\s+", " ", text).strip()

        tokens = word_tokenize(text)
        tokens = [
            self.lemmatizer.lemmatize(t)
            for t in tokens
            if t not in self.stop_words and len(t) >= self.min_token_len
        ]
        return " ".join(tokens)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise_unicode(text: str) -> str:
        return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("utf-8")

    @staticmethod
    def _remove_urls(text: str) -> str:
        return re.sub(r"http\S+|www\.\S+", " ", text)

    @staticmethod
    def _remove_html(text: str) -> str:
        return re.sub(r"<[^>]+>", " ", text)

    def _expand_contractions(self, text: str) -> str:
        for contraction, expansion in self.CONTRACTIONS.items():
            text = text.replace(contraction, expansion)
        return text

    @staticmethod
    def _remove_punctuation(text: str) -> str:
        return text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
