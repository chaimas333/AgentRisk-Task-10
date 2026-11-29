"""Table 1: tokenizer -> token frequencies. Needs: pandas."""
import re
from collections import Counter

import pandas as pd 

TRAIN_PATH = r"C:/Users/denje/Desktop/Github/AgentRisk Task 10/datasets/train.jsonl"
TEXT_FIELD = "formatted_interaction"   # or "proposed_action"
TOP_N = 20

texts = pd.read_json(TRAIN_PATH, lines=True)[TEXT_FIELD].tolist()

# keeps paths, emails, URLs and hyphenated words together, other punctuation = own token
TOKEN_RE = re.compile(r"\w+(?:[-.'’@/:]+\w+)*|[^\w\s]")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


all_tokens = []
# doc_freq = document frequency: for each token, in how many documents it occurs
# (a token that appears 50 times in one document still counts only once here)
doc_freq: "Counter[str]" = Counter()
for t in texts:
    toks = tokenize(t)
    all_tokens.extend(toks)
    doc_freq.update(set(toks))      # set() removes repeats within one document, so each document adds at most 1

freq = Counter(all_tokens)
n_tokens, n_types = len(all_tokens), len(freq)

print(f"Documents: {len(texts)}")
print(f"Tokens:    {n_tokens}")
print(f"Types:     {n_types}")
print(f"TTR:       {n_types / n_tokens:.4f}\n")

table1 = pd.DataFrame(
    [(tok, c, c / n_tokens, doc_freq[tok]) for tok, c in freq.most_common()],
    columns=["token", "frequency", "relative_frequency", "document_frequency"],
)
print(table1.head(TOP_N).to_string(index=False))
