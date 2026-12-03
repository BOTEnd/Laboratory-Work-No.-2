from pathlib import Path
import argparse
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
try:
    import pymorphy3
    MORPH = pymorphy3.MorphAnalyzer()
except ImportError:
    MORPH = None
    warnings.warn("pymorphy3 не установлен: используется запасная нормализация слов.")
STOP_WORDS = set("""
а без более бы был была были было быть в вам вас весь во вот все всего
вы где да даже для до его ее если есть ещё же за здесь и из или им их
к как ко когда кто ли либо мне может мы на над надо наш не него нее нет
ни них но ну о об один она они оно от по под при про с со так такой там
те тем то того тоже той только том ты у уже хотя чего чем что чтобы эта
эти это я """.split())
TOKEN_RE = re.compile(r"[а-яё]+|[a-z]+", re.IGNORECASE)
def tokenize(text):
    return TOKEN_RE.findall(str(text).lower().replace("ё", "е"))
def lemmatize_token(token):
    if MORPH is not None:
        return MORPH.parse(token)[0].normal_form
    try:
        from nltk.stem.snowball import RussianStemmer
        global _STEMMER
        if "_STEMMER" not in globals():
            _STEMMER = RussianStemmer()
        return _STEMMER.stem(token)
    except ImportError:
        return token
def preprocess(text, use_lemma=True, remove_stop=False):
    tokens = tokenize(text)
    if use_lemma:
        tokens = [lemmatize_token(t) for t in tokens]
    if remove_stop:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    return " ".join(tokens)
def load_data(data_dir):
    data_dir = Path(data_dir)
    docs = pd.read_csv(data_dir / "documents.csv", encoding="utf-8-sig")
    queries = pd.read_csv(data_dir / "queries.csv", encoding="utf-8-sig")
    relevance = pd.read_csv(data_dir / "dev_relevance.csv", encoding="utf-8-sig")
    required_docs = {"document_id", "title", "section", "text"}
    required_queries = {"query_id", "query", "difficulty"}
    if not required_docs.issubset(docs.columns):
        raise ValueError(f"В documents.csv отсутствуют поля: {required_docs-set(docs.columns)}")
    if not required_queries.issubset(queries.columns):
        raise ValueError(f"В queries.csv отсутствуют поля: {required_queries-set(queries.columns)}")
    return docs, queries, relevance
def corpus_report(docs, queries, relevance):
    print("\n=== ИССЛЕДОВАНИЕ ДАННЫХ ===")
    print(f"Документов: {len(docs)}; запросов: {len(queries)}; эталонных пар: {len(relevance)}")
    print("Типы полей документов:\n", docs.dtypes)
    print("Пропуски в документах:\n", docs.isna().sum())
    print("Дубликаты document_id:", int(docs["document_id"].duplicated().sum()))
    print("Дубликаты текстов:", int(docs["text"].duplicated().sum()))
    print("Уникальных ID запросов:", queries["query_id"].nunique())
def rank_tfidf(docs, query, config):
    use_lemma, remove_stop, ngram_range = config
    corpus = (docs["title"].fillna("") + " " + docs["section"].fillna("") + " " +
              docs["text"].fillna("")).tolist()
    processed_docs = [preprocess(x, use_lemma, remove_stop) for x in corpus]
    processed_query = preprocess(query, use_lemma, remove_stop)
    vectorizer = TfidfVectorizer(ngram_range=ngram_range, token_pattern=r"(?u)\b\w+\b")
    matrix = vectorizer.fit_transform(processed_docs)
    q_vector = vectorizer.transform([processed_query])
    scores = cosine_similarity(q_vector, matrix).ravel()
    order = np.argsort(-scores, kind="stable")[:5]
    return [(int(i), float(scores[i])) for i in order]
def rank_baseline(docs, query):
    q_tokens = set(tokenize(query))
    if not q_tokens:
        return []
    scores = []
    for i, row in docs.iterrows():
        d_tokens = set(tokenize(" ".join(map(str, [row["title"], row["section"], row["text"]]))))
        scores.append((i, len(q_tokens & d_tokens)))
    scores.sort(key=lambda x: (-x[1], x[0]))
    return [(int(i), float(s)) for i, s in scores[:5] if s > 0]
def evaluate(docs, queries, relevance, config):
    truth = dict(zip(relevance["query_id"], relevance["relevant_document_id"]))
    hits, reciprocal_ranks = [], []
    details = []
    for _, qrow in queries[queries["query_id"].isin(truth)].iterrows():
        ranked = rank_tfidf(docs, qrow["query"], config)
        ids = [docs.iloc[i]["document_id"] for i, _ in ranked]
        target = truth[qrow["query_id"]]
        rank = ids.index(target) + 1 if target in ids else None
        hits.append(1 if rank is not None else 0)
        reciprocal_ranks.append(1.0 / rank if rank is not None else 0.0)
        details.append((qrow["query_id"], target, rank, ids))
    return float(np.mean(hits)), float(np.mean(reciprocal_ranks)), details
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(Path(__file__).resolve().parent.parent / "06_Атлас_живой_природы"),
                        help="Папка с documents.csv, queries.csv, dev_relevance.csv")
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    docs, queries, relevance = load_data(args.data_dir)
    corpus_report(docs, queries, relevance)
    configs = {
        "A": (False, False, (1, 1)),
        "B": (True,  False, (1, 1)),
        "C": (True,  True,  (1, 1)),
        "D": (True,  True,  (1, 2)),
    }
    metrics = []
    all_details = {}
    for name, cfg in configs.items():
        hit, mrr, details = evaluate(docs, queries, relevance, cfg)
        metrics.append({"configuration": name, "hit_at_5": hit, "mrr_at_5": mrr})
        all_details[name] = details
        print(f"Конфигурация {name}: Hit@5={hit:.3f}; MRR@5={mrr:.3f}")
    metrics_df = pd.DataFrame(metrics)
    best_name = metrics_df.sort_values(["mrr_at_5", "hit_at_5"], ascending=False).iloc[0]["configuration"]
    best_cfg = configs[best_name]
    result_rows = []
    for _, qrow in queries.iterrows():
        ranked = rank_tfidf(docs, qrow["query"], best_cfg)
        for rank, (idx, score) in enumerate(ranked, start=1):
            result_rows.append({
                "query_id": qrow["query_id"], "rank": rank,
                "document_id": docs.iloc[idx]["document_id"], "score": score
            })
    results_df = pd.DataFrame(result_rows, columns=["query_id", "rank", "document_id", "score"])
    results_df.to_csv(out / "search_results.csv", index=False, encoding="utf-8-sig")
    metrics_df.to_csv(out / "experiment_metrics.csv", index=False, encoding="utf-8-sig")
    print(f"\nЛучшая конфигурация по MRR@5 (при равенстве — Hit@5): {best_name}")
    print(f"Сохранено: {out/'search_results.csv'} ({len(results_df)} строк)")
    print(f"Сохранено: {out/'experiment_metrics.csv'}")

if __name__ == "__main__":
    main()