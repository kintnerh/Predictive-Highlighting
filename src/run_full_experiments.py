"""
Full Experimental Pipeline for Assignment 4: Predictive Highlighting (Reading Salience)
Compares sparse lexical n-grams (TF-IDF) vs. dense semantic representations (Sentence-BERT all-MiniLM-L6-v2 or LSA-256)
across isolated passages (w=0) and narrative context windows (w in {1, 2, 4}).
Includes dev-set hyperparameter tuning, untouched test-set evaluation, work-level bootstrap CIs, and error audit export.
"""

import argparse
import json
import math
import os
import random
import re
import unicodedata
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ABBREVS = {
    "mr", "mrs", "ms", "dr", "st", "sr", "jr", "prof", "rev", "hon", "capt", "col", "gen",
    "lt", "sgt", "gov", "messrs", "mme", "mlle", "vs", "mt", "ft", "fig", "vol", "chap",
    "viz", "esq", "bros", "mons", "sig", "hr",
}
BOUNDARY_RE = re.compile(r"([.!?]+[\"\u201d\u2019')\]]*)\s+")
OPENERS = "\"\u201c\u2018'(["
ALIASES = {
    "don quijote": "don quixote",
    "romeo and juliet": "the complete works of william shakespeare",
}
EXCLUDE_NON_ENGLISH = {"don quijote"}


def split_sentences(para: str):
    para = str(para)
    out, start = [], 0
    for m in BOUNDARY_RE.finditer(para):
        nxt = para[m.end():m.end() + 1]
        if not nxt or not (nxt.isupper() or nxt.isdigit() or nxt in OPENERS):
            continue
        punct = m.group(1)
        if punct.startswith(".") and not punct.startswith(".."):
            wm = re.search(r"([^\W\d_]+)$", para[start:m.start(1)])
            if wm:
                w = wm.group(1)
                if w.lower() in ABBREVS or (len(w) == 1 and w.isupper()):
                    continue
        out.append(para[start:m.end(1)].strip())
        start = m.end()
    last = para[start:].strip()
    if last:
        out.append(last)
    return out


def nk(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKD", str(t).lower()))


def work_key(title: str) -> str:
    short = re.split(r"[;:]|\bor,", str(title), maxsplit=1, flags=re.I)[0].strip().lower()
    return re.sub(r"\s+", " ", short)


def is_contaminated(sent_text: str, work_quotes) -> bool:
    ns = nk(sent_text)
    if len(ns) < 8:
        return True
    return any(ns in o or (len(o) >= 20 and o in ns) for o in work_quotes)


def build_dataset(csv_path: str, out_csv: str, seed: int = 42) -> pd.DataFrame:
    mat = pd.read_csv(csv_path, encoding="utf-8-sig")
    mat["WORK"] = mat.TITLE.map(work_key)
    mat = mat[~mat.WORK.isin(EXCLUDE_NON_ENGLISH)].copy()
    mat["WORK"] = mat["WORK"].replace(ALIASES)
    mat["_n"] = mat.QUOTE.map(nk)
    ana = mat[~mat._n.duplicated()].reset_index(drop=True)

    works = sorted(ana.WORK.unique())
    random.Random(seed).shuffle(works)
    n = len(works)
    ntr, ndv = round(0.7 * n), round(0.1 * n)
    split_map = {
        w: ("train" if i < ntr else "dev" if i < ntr + ndv else "test")
        for i, w in enumerate(works)
    }
    ana["SPLIT"] = ana.WORK.map(split_map)
    ana["BEFORE QUOTE"] = ana["BEFORE QUOTE"].fillna("").astype(str)
    ana["AFTER QUOTE"] = ana["AFTER QUOTE"].fillna("").astype(str)

    by_work_quotes = {k: [nk(x) for x in g.QUOTE] for k, g in ana.groupby("WORK")}
    rng = random.Random(seed)
    records = []

    for idx, r in ana.iterrows():
        w_name = r["WORK"]
        sp = r["SPLIT"]
        q_text = str(r["QUOTE"]).strip()
        bef_sents = [s.strip() for s in split_sentences(r["BEFORE QUOTE"]) if s.strip()]
        aft_sents = [s.strip() for s in split_sentences(r["AFTER QUOTE"]) if s.strip()]

        pos_ctx = {}
        for w in [0, 1, 2, 4]:
            b = " ".join(bef_sents[-w:]) if w > 0 else ""
            a = " ".join(aft_sents[:w]) if w > 0 else ""
            pos_ctx[w] = (b, a)

        records.append({
            "example_id": f"pos_{idx}",
            "work": w_name,
            "title": r["TITLE"],
            "author": r["AUTHOR"],
            "split": sp,
            "label": 1,
            "likes": int(r["LIKES"]),
            "text": q_text,
            "ctx_before_1": pos_ctx[1][0], "ctx_after_1": pos_ctx[1][1],
            "ctx_before_2": pos_ctx[2][0], "ctx_after_2": pos_ctx[2][1],
            "ctx_before_4": pos_ctx[4][0], "ctx_after_4": pos_ctx[4][1],
        })

        work_q = by_work_quotes[w_name]
        pool = []
        for side, s_list in [("before", bef_sents), ("after", aft_sents)]:
            for si, s_txt in enumerate(s_list):
                if len(s_txt.split()) >= 5 and not is_contaminated(s_txt, work_q):
                    pool.append((side, s_list, si, s_txt))

        if pool:
            rng.shuffle(pool)
            pool.sort(key=lambda item: 0 if (
                (item[0] == "before" and item[2] <= len(item[1]) - 3) or
                (item[0] == "after" and item[2] >= 2)
            ) else 1)
            side, s_list, si, neg_txt = pool[0]

            neg_ctx = {}
            for w in [0, 1, 2, 4]:
                if w == 0:
                    neg_ctx[w] = ("", "")
                else:
                    b = " ".join(s_list[max(0, si - w):si])
                    a = " ".join(s_list[si + 1:si + 1 + w])
                    neg_ctx[w] = (b, a)

            records.append({
                "example_id": f"neg_{idx}",
                "work": w_name,
                "title": r["TITLE"],
                "author": r["AUTHOR"],
                "split": sp,
                "label": 0,
                "likes": 0,
                "text": neg_txt,
                "ctx_before_1": neg_ctx[1][0], "ctx_after_1": neg_ctx[1][1],
                "ctx_before_2": neg_ctx[2][0], "ctx_after_2": neg_ctx[2][1],
                "ctx_before_4": neg_ctx[4][0], "ctx_after_4": neg_ctx[4][1],
            })

    df_full = pd.DataFrame(records)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df_full.to_csv(out_csv, index=False)
    return df_full


def compute_dcg_at_k(rels, k):
    return sum(r / math.log2(i + 2) for i, r in enumerate(rels[:k]))


def compute_ndcg_at_k(ranked_labels, k=5):
    if not ranked_labels or sum(ranked_labels) == 0:
        return 0.0
    dcg = compute_dcg_at_k(ranked_labels, k)
    idcg = compute_dcg_at_k(sorted(ranked_labels, reverse=True), k)
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_predictions(eval_df, probs, threshold=0.5):
    y_true = eval_df["label"].values
    y_pred = (probs >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    macro_f1 = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)[2]
    roc_auc = roc_auc_score(y_true, probs)
    pr_auc = average_precision_score(y_true, probs)

    ndcg5_list, ndcg10_list = [], []
    for _, grp in eval_df.groupby("work"):
        idx = grp.index.values
        order = np.argsort(probs[idx])[::-1]
        ranked = y_true[idx][order].tolist()
        ndcg5_list.append(compute_ndcg_at_k(ranked, 5))
        ndcg10_list.append(compute_ndcg_at_k(ranked, 10))

    return {
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "macro_f1": round(float(macro_f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "macro_ndcg5": round(float(np.mean(ndcg5_list)), 4),
        "macro_ndcg10": round(float(np.mean(ndcg10_list)), 4),
    }


def bootstrap_work_ci(eval_df, probs, threshold=0.5, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    works = eval_df["work"].unique()
    work_groups = {w: eval_df[eval_df["work"] == w].index.values for w in works}
    f1s, aucs, ndcg5s = [], [], []
    y_all = eval_df["label"].values

    for _ in range(n_boot):
        sampled = rng.choice(works, size=len(works), replace=True)
        idx = np.concatenate([work_groups[w] for w in sampled])
        yt = y_all[idx]
        yp_prob = probs[idx]
        yp = (yp_prob >= threshold).astype(int)
        f1s.append(precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)[2])
        if len(np.unique(yt)) > 1:
            aucs.append(roc_auc_score(yt, yp_prob))
        w_ndcgs = []
        for w in sampled:
            w_idx = work_groups[w]
            order = np.argsort(probs[w_idx])[::-1]
            w_ndcgs.append(compute_ndcg_at_k(y_all[w_idx][order].tolist(), 5))
        ndcg5s.append(np.mean(w_ndcgs))

    ci = lambda arr: [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]
    return {"macro_f1_ci": ci(f1s), "roc_auc_ci": ci(aucs), "macro_ndcg5_ci": ci(ndcg5s)}


def run_sbert_comparison(train_df, dev_df, test_df, model_name="sentence-transformers/all-MiniLM-L6-v2"):
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(model_name)
    out = []
    for window in [0, 2]:
        X_tr_cand = encoder.encode(train_df["text"].tolist(), show_progress_bar=False)
        X_dv_cand = encoder.encode(dev_df["text"].tolist(), show_progress_bar=False)
        X_te_cand = encoder.encode(test_df["text"].tolist(), show_progress_bar=False)

        if window == 0:
            X_tr, X_dv, X_te = X_tr_cand, X_dv_cand, X_te_cand
            label = f"SBERT ({model_name}, Isolated w=0)"
        else:
            ctx = lambda d: (d[f"ctx_before_{window}"] + " " + d[f"ctx_after_{window}"]).str.strip().tolist()
            X_tr = np.hstack([X_tr_cand, encoder.encode(ctx(train_df), show_progress_bar=False)])
            X_dv = np.hstack([X_dv_cand, encoder.encode(ctx(dev_df), show_progress_bar=False)])
            X_te = np.hstack([X_te_cand, encoder.encode(ctx(test_df), show_progress_bar=False)])
            label = f"SBERT ({model_name}, Separate Context w={window})"

        clf = MLPClassifier(hidden_layer_sizes=(128, 32), alpha=1.0, early_stopping=True,
                            validation_fraction=0.1, max_iter=100, random_state=42)
        clf.fit(X_tr, train_df["label"])
        dv_m = evaluate_predictions(dev_df, clf.predict_proba(X_dv)[:, 1])
        te_probs = clf.predict_proba(X_te)[:, 1]
        te_m = evaluate_predictions(test_df, te_probs)
        te_ci = bootstrap_work_ci(test_df, te_probs)
        out.append({"model": label, "window": window, **{f"dev_{k}": v for k, v in dv_m.items()},
                    **{f"test_{k}": v for k, v in te_m.items()}, **te_ci})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-csv", default="data/gutenberg_goodreads_quotes_with_context.csv")
    ap.add_argument("--dataset-csv", default="outputs/salience_dataset.csv")
    ap.add_argument("--results-json", default="outputs/experiment_results.json")
    ap.add_argument("--use-sbert", action="store_true", help="Also run Sentence-BERT all-MiniLM-L6-v2 comparison")
    args = ap.parse_args()

    if os.path.exists(args.dataset_csv):
        df = pd.read_csv(args.dataset_csv).fillna("")
    else:
        df = build_dataset(args.input_csv, args.dataset_csv).fillna("")

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    dev_df = df[df["split"] == "dev"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # Tune C on dev
    vec0 = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)
    X_tr0 = vec0.fit_transform(train_df["text"])
    X_dv0 = vec0.transform(dev_df["text"])
    best_c, best_f1 = 0.5, -1.0
    for c in [0.1, 0.5, 1.0, 2.0, 5.0]:
        clf = LogisticRegression(C=c, max_iter=1000, random_state=42).fit(X_tr0, train_df["label"])
        f1 = evaluate_predictions(dev_df, clf.predict_proba(X_dv0)[:, 1])["macro_f1"]
        if f1 > best_f1:
            best_f1, best_c = f1, c

    configs = [
        ("TF-IDF + LogReg (Isolated w=0)", 0, "concat_text", False),
        ("TF-IDF + LogReg (Concat Context w=1)", 1, "concat_text", False),
        ("TF-IDF + LogReg (Concat Context w=2)", 2, "concat_text", False),
        ("TF-IDF + LogReg (Concat Context w=4)", 4, "concat_text", False),
        ("TF-IDF + LogReg (Separate Context w=1)", 1, "separate_ctx", False),
        ("TF-IDF + LogReg (Separate Context w=2)", 2, "separate_ctx", False),
        ("TF-IDF + LogReg (Separate Context w=4)", 4, "separate_ctx", False),
        ("LSA-256 Dense + 2-Layer MLP (Isolated w=0)", 0, "concat_text", True),
        ("LSA-256 Dense + 2-Layer MLP (Separate Context w=2)", 2, "separate_ctx", True),
    ]

    results = []
    for name, w, mode, use_svd in configs:
        if w == 0:
            vec = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)
            X_tr = vec.fit_transform(train_df["text"])
            X_dv = vec.transform(dev_df["text"])
            X_te = vec.transform(test_df["text"])
        elif mode == "concat_text":
            join_txt = lambda d: (d[f"ctx_before_{w}"] + " " + d["text"] + " " + d[f"ctx_after_{w}"]).str.strip()
            vec = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)
            X_tr = vec.fit_transform(join_txt(train_df))
            X_dv = vec.transform(join_txt(dev_df))
            X_te = vec.transform(join_txt(test_df))
        else:
            vc = TfidfVectorizer(ngram_range=(1, 2), max_features=7500, sublinear_tf=True)
            vx = TfidfVectorizer(ngram_range=(1, 2), max_features=2500, sublinear_tf=True)
            ctx_only = lambda d: (d[f"ctx_before_{w}"] + " " + d[f"ctx_after_{w}"]).str.strip()
            X_tr = hstack([vc.fit_transform(train_df["text"]), vx.fit_transform(ctx_only(train_df))])
            X_dv = hstack([vc.transform(dev_df["text"]), vx.transform(ctx_only(dev_df))])
            X_te = hstack([vc.transform(test_df["text"]), vx.transform(ctx_only(test_df))])

        if use_svd:
            svd = TruncatedSVD(n_components=256, random_state=42)
            sc = StandardScaler()
            X_tr = sc.fit_transform(svd.fit_transform(X_tr))
            X_dv = sc.transform(svd.transform(X_dv))
            X_te = sc.transform(svd.transform(X_te))
            clf = MLPClassifier(hidden_layer_sizes=(128, 32), alpha=1.0, early_stopping=True,
                                validation_fraction=0.1, max_iter=100, random_state=42)
        else:
            clf = LogisticRegression(C=best_c, max_iter=1000, random_state=42)

        clf.fit(X_tr, train_df["label"])
        dv_m = evaluate_predictions(dev_df, clf.predict_proba(X_dv)[:, 1])
        te_probs = clf.predict_proba(X_te)[:, 1]
        te_m = evaluate_predictions(test_df, te_probs)
        te_ci = bootstrap_work_ci(test_df, te_probs)
        results.append({
            "model": name, "window": w, "mode": mode,
            **{f"dev_{k}": v for k, v in dv_m.items()},
            **{f"test_{k}": v for k, v in te_m.items()},
            **te_ci,
        })

    if args.use_sbert:
        results.extend(run_sbert_comparison(train_df, dev_df, test_df))

    os.makedirs(os.path.dirname(args.results_json), exist_ok=True)
    with open(args.results_json, "w") as f:
        json.dump(results, f, indent=2)
    print(pd.DataFrame(results)[["model", "dev_macro_f1", "test_macro_f1", "test_roc_auc", "test_macro_ndcg5"]].to_string(index=False))


if __name__ == "__main__":
    main()
