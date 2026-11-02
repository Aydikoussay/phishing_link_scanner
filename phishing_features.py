"""Représentation A (caractéristiques manuelles) partagée entre le notebook et la page web.

Copie exacte des fonctions de la section 3 et 5 du notebook ; la section 17 du notebook vérifie que
ce module donne les mêmes valeurs avant d'exporter les modèles.
"""
import re
from collections import Counter
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import tldextract

EXTRACT = tldextract.TLDExtract(suffix_list_urls=())   # liste de suffixes embarquée : aucun accès réseau

COMMON_TLDS = {"com", "org", "net", "edu", "gov", "fr", "de", "uk", "co.uk", "it", "es", "nl", "ca", "au", "jp", "in", "br", "com.br", "ru", "ch", "se", "pl", "be", "us", "info"}
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def normalize_host(u: str) -> str:
    try:
        host = (urlsplit(u.strip()).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = np.array(list(Counter(s).values()), dtype=float)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def features_A(text: str) -> dict:
    """Caractéristiques d'une URL brute ou d'un hôte normalisé (même fonction pour les deux protocoles)."""
    if "://" in text:
        parts = urlsplit(text)
        scheme, host = parts.scheme, (parts.hostname or "")
        rest = text.split(parts.netloc, 1)[-1] if parts.netloc else ""
    else:
        scheme, host, rest = "", text, ""
    e = EXTRACT(host)
    sub = e.subdomain
    tokens = re.split(r"[.\-_/?=&]", text)
    letters = [c for c in e.domain if c.isalpha()]
    return {
        "length": len(text),
        "host_length": len(host),
        "domain_length": len(e.domain),
        "n_dots": text.count("."),
        "n_hyphens": text.count("-"),
        "n_digits": sum(c.isdigit() for c in text),
        "digit_ratio": sum(c.isdigit() for c in text) / max(len(text), 1),
        "n_at": text.count("@"),
        "n_special": sum((not c.isalnum()) and c not in ".-/:" for c in text),
        "entropy": shannon_entropy(text),
        "is_https": int(scheme == "https"),
        "has_www": int(text.startswith("https://www.") or text.startswith("http://www.") or text.startswith("www.")),
        "path_length": len(rest),
        "n_slash": rest.count("/"),
        "n_equals": rest.count("="),
        "n_subdomains": len([s for s in sub.split(".") if s]) - (1 if sub.startswith("www") else 0) if sub else 0,
        "is_ip": int(bool(IP_RE.match(host))),
        "tld_length": len(e.suffix),
        "common_tld": int(e.suffix in COMMON_TLDS),
        "longest_token": max((len(t) for t in tokens), default=0),
        "vowel_ratio": sum(c in "aeiouy" for c in letters) / max(len(letters), 1),
    }


def matrix_A(texts) -> pd.DataFrame:
    return pd.DataFrame([features_A(t) for t in texts])
