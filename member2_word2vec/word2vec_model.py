import re
import numpy as np

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression


class Word2VecLR:

    def __init__(
        self,
        vector_size=100,
        window=5,
        min_count=1,
        sg=1,
        epochs=10,
        remove_stopwords=True,
        expand_contractions=True,
        seed=123
    ):

        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.sg = sg
        self.epochs = epochs

        self.remove_stopwords = remove_stopwords
        self.expand_contractions = expand_contractions

        self.seed = seed
        self.stop_words = set(stopwords.words("english"))

        self.model = None

        self.clf = LogisticRegression(
            random_state=seed,
            max_iter=1000
        )

    def uncontract(self,text):
        text = re.sub(r"(\b)([Aa]re|[Cc]ould|[Dd]id|[Dd]oes|[Dd]o|[Hh]ad|[Hh]as|[Hh]ave|[Ii]s|[Mm]ight|[Mm]ust|[Ss]hould|[Ww]ere|[Ww]ould)n't", r"\1\2 not", text)
        text = re.sub(r"(\b)([Hh]e|[Ii]|[Ss]he|[Tt]hey|[Ww]e|[Ww]hat|[Ww]ho|[Yy]ou)'ll", r"\1\2 will", text)
        text = re.sub(r"(\b)([Tt]hey|[Ww]e|[Ww]hat|[Ww]ho|[Yy]ou)'re", r"\1\2 are", text)
        text = re.sub(r"(\b)([Ii]|[Ss]hould|[Tt]hey|[Ww]e|[Ww]hat|[Ww]ho|[Ww]ould|[Yy]ou)'ve", r"\1\2 have", text)

        text = re.sub(r"(\b)([Cc]a)n't", r"\1\2n not", text)
        text = re.sub(r"(\b)([Ii])'m", r"\1\2 am", text)
        text = re.sub(r"(\b)([Ll]et)'s", r"\1\2 us", text)
        text = re.sub(r"(\b)([Ii]t)'s", r"\1\2 is", text)
        text = re.sub(r"(\b)([Tt]here)'s", r"\1\2 is", text)
        text = re.sub(r"(\b)([Ww])on't", r"\1\2ill not", text)
        text = re.sub(r"(\b)([Ss])han't", r"\1\2hall not", text)
        text = re.sub(r"(\b)([Yy])(?:'all|a'll)", r"\1\2ou all", text)

        return text

    def tokenize_text(self,text):
        tokens = word_tokenize(text)

        return tokens

    def lowercase_tokens(self,tokens):
        tokens = [t.lower() for t in tokens]

        return tokens

    def remove_punctuation_digits(self,tokens):
        tokens = [t for t in tokens if t.isalpha()]

        return tokens

    def remove_stopwords_tokens(self,tokens):
        stop_words = stopwords.words('english')

        tokens = [t for t in tokens if t not in self.stop_words]

        return tokens

    def preprocessing_text(self,text):
        if self.expand_contractions:
            text = self.uncontract(text)

        tokens = self.tokenize_text(text)
        tokens = self.lowercase_tokens(tokens)
        tokens = self.remove_punctuation_digits(tokens)

        if self.remove_stopwords:
            tokens = self.remove_stopwords_tokens(tokens)

        return tokens

    def get_document_vector(self, document_tokens):
        document_vectors = []
        for t in document_tokens:

            if t in self.model.wv:
                document_vectors.append(self.model.wv[t])

        if not document_vectors:
            return np.zeros(self.vector_size)

        return np.mean(document_vectors, axis=0)

    def fit(self, texts, labels):

        # Preprocess training texts
        clean_tokens_train = [self.preprocessing_text(t) for t in texts]

        # Train Word2Vec
        self.model = Word2Vec(
            sentences=clean_tokens_train,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            sg=self.sg,
            epochs=self.epochs,
            seed=self.seed
        )

        # Create document vectors
        train_vectors = np.array([self.get_document_vector(t) for t in clean_tokens_train])

        # Train Logistic Regression
        self.clf.fit(train_vectors, labels)

        return self

    def predict(self, texts):

        # Preprocess unseen texts
        clean_tokens_test = [self.preprocessing_text(t) for t in texts]

        # Create document vectors
        test_vectors = np.array([self.get_document_vector(t) for t in clean_tokens_test])

        # Predict labels
        return self.clf.predict(test_vectors)
