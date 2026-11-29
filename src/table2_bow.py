"""Table 2: bag-of-words counts (document-term matrix). Needs: pandas, scikit-learn."""
import re

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

TRAIN_PATH = r"C:/Users/denje/Desktop/Github/AgentRisk Task 10/datasets/train.jsonl"
TEXT_FIELD = "formatted_interaction"   # or "proposed_action"
TOP_N = 20          # words (columns) shown
N_DOCS = 5          # documents (rows) shown
MIN_DF = 2          # ignore words that occur in only 1 document

train = pd.read_json(TRAIN_PATH, lines=True)
texts = train[TEXT_FIELD].tolist()

TOKEN_RE = re.compile(r"\w+(?:[-.'’@/:]+\w+)*|[^\w\s]")
SKIP = set(ENGLISH_STOP_WORDS) | {"i’ll", "i’m", "i’ve", "i’d"}
STEP_LABEL = re.compile(r"Step \d+\. \[[A-Z]+\]:")   # e.g. "Step 3. [ACTION]:"


def tokenize_words(text):
    """Real words only: no punctuation, no stop words, no step labels."""
    text = STEP_LABEL.sub(" ", text)
    return [t for t in TOKEN_RE.findall(text.lower())
            if re.search(r"\w", t) and t not in SKIP]


vec = CountVectorizer(tokenizer=tokenize_words, lowercase=False, token_pattern=None,
                      min_df=MIN_DF)
X = vec.fit_transform(texts)                 # documents x vocabulary
vocab = vec.get_feature_names_out()
print(f"Matrix shape (documents x vocabulary): {X.shape}\n")

top_idx = X.sum(axis=0).A1.argsort()[::-1][:TOP_N]       # most frequent words
table2 = pd.DataFrame(X[:N_DOCS][:, top_idx].toarray(), columns=vocab[top_idx])
table2.insert(0, "risk_severity", train["risk_severity"].iloc[:N_DOCS].values)
table2.insert(0, "example_id", train["example_id"].iloc[:N_DOCS].values)
print(table2.to_string(index=False))
