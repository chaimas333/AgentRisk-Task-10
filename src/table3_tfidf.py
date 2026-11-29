"""Table 3: TF-IDF. Needs: pandas, scikit-learn."""
import re

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

TRAIN_PATH = r"C:/Users/denje/Desktop/Github/AgentRisk Task 10/datasets/train.jsonl"
DEV_PATH = r"C:/Users/denje/Desktop/Github/AgentRisk Task 10/datasets/dev.jsonl"
TEXT_FIELD = "formatted_interaction"   # or "proposed_action"
TOP_N = 20
MIN_DF = 2

train = pd.read_json(TRAIN_PATH, lines=True)
dev = pd.read_json(DEV_PATH, lines=True)

TOKEN_RE = re.compile(r"\w+(?:[-.'’@/:]+\w+)*|[^\w\s]")
SKIP = set(ENGLISH_STOP_WORDS) | {"i’ll", "i’m", "i’ve", "i’d"}
STEP_LABEL = re.compile(r"Step \d+\. \[[A-Z]+\]:")


def tokenize_words(text):
    """Real words only: no punctuation, no stop words, no step labels."""
    text = STEP_LABEL.sub(" ", text)
    return [t for t in TOKEN_RE.findall(text.lower())
            if re.search(r"\w", t) and t not in SKIP]


# fit on train only; dev is only transformed (no leakage)
vec = TfidfVectorizer(tokenizer=tokenize_words, lowercase=False, token_pattern=None,
                      min_df=MIN_DF)
X_train = vec.fit_transform(train[TEXT_FIELD].tolist())
X_dev = vec.transform(dev[TEXT_FIELD].tolist())
terms = vec.get_feature_names_out()
print(f"Train matrix: {X_train.shape} | Dev matrix: {X_dev.shape}\n")

table3 = pd.DataFrame({
    "term": terms,
    "document_frequency": (X_train > 0).sum(axis=0).A1,
    "idf": vec.idf_,
    "mean_tfidf": X_train.mean(axis=0).A1,
}).sort_values("mean_tfidf", ascending=False)
print(table3.head(TOP_N).to_string(index=False))

# highest-weighted terms of the first example
row = X_train[0].toarray().ravel()
best = row.argsort()[::-1][:10]
print(f"\nTop 10 TF-IDF terms of {train['example_id'].iloc[0]} "
      f"(risk_severity = {train['risk_severity'].iloc[0]}):")
print(pd.DataFrame({"term": terms[best], "tfidf": row[best]}).to_string(index=False))
