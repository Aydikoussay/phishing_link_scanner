"""Page web locale pour tester une URL avec les modèles exportés par le notebook (section 17).

Lancement :  python app.py   puis ouvrir http://127.0.0.1:5000
L'URL saisie n'est jamais visitée : seul son nom d'hôte est analysé.
"""
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, render_template, request

import phishing_features as pf

MODEL_PATH = Path(__file__).parent / "models" / "detecteur_phishing.joblib"
MAX_URL_LENGTH = 2048
# Variables affichées sur la page (celles qui restent informatives sur l'hôte normalisé)
DISPLAYED_FEATURES = ["host_length", "domain_length", "n_dots", "n_hyphens", "n_digits", "entropy",
                      "n_subdomains", "is_ip", "tld_length", "common_tld", "longest_token", "vowel_ratio"]

app = Flask(__name__)
bundle = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
_encoder = None


def encoder():
    """Charge le modèle d'embeddings à la première demande (quelques secondes)."""
    global _encoder
    if _encoder is None:
        from sentence_transformers import SentenceTransformer
        _encoder = SentenceTransformer(bundle["embedding_model"], device="cpu")
    return _encoder


def analyse(url: str) -> dict:
    host = pf.normalize_host(url if "://" in url else "http://" + url)
    if not host:
        raise ValueError("Impossible d'extraire un nom d'hôte de cette URL.")

    XA = pf.matrix_A([host])[bundle["feature_names"]]
    emb = None
    models = []
    for name, m in bundle["models"].items():
        if m["rep"] == "A":
            X = XA
        elif m["rep"] == "B":
            X = [host]
        else:
            if emb is None:
                emb = encoder().encode([host], normalize_embeddings=True)
            X = np.hstack([XA.values, emb])
        score = float(m["model"].predict_proba(X)[0, 1])
        models.append({"name": name, "score": score, "threshold": m["thr_op"],
                       "phishing": score >= m["thr_op"], "pr_auc": m["pr_auc_test"]})

    best = next(m for m in models if m["name"] == bundle["reference_model"])
    features = XA.iloc[0].to_dict()
    return {"url": url, "host": host, "best": best, "models": models,
            "features": {k: features[k] for k in DISPLAYED_FEATURES},
            "has_subdomain": features["n_subdomains"] >= 1}


@app.route("/", methods=["GET", "POST"])
def index():
    if bundle is None:
        return render_template("index.html", missing_model=True, model_path=MODEL_PATH)
    url = (request.form.get("url") or request.args.get("url") or "").strip()
    result, error = None, None
    if url:
        if len(url) > MAX_URL_LENGTH:
            error = f"URL trop longue (plus de {MAX_URL_LENGTH} caractères)."
        else:
            try:
                result = analyse(url)
            except ValueError as e:
                error = str(e)
    return render_template("index.html", url=url, result=result, error=error,
                           info=bundle["info"], missing_model=False)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
