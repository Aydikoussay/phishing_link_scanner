# Détection d'URL de phishing : caractéristiques manuelles, TF-IDF et embeddings pré-entraînés

Projet du module Machine Learning (SSIR-5, Tek-up). Enseignant : Radhouene Tlili.
**Cahier des charges n° 7 : embeddings pré-entraînés pour le phishing.**

| Membre | Responsabilités |
|---|---|
| Koussay Aydi | Données, nettoyage, découpage par domaine, représentation A et socle commun, protocole d'évaluation |
| Belgacem Balty | Représentations B (TF-IDF) et C (embeddings), combinaison A + C, mesure des coûts |
| Mariem Baraket | Mesure de l'artefact, analyse d'erreurs, robustesse à l'obfuscation, analyse critique |

## Question étudiée

Quelle représentation d'une URL détecte le phishing de façon fiable et peu coûteuse ?

- **A** : 21 caractéristiques construites à la main, avec une régression logistique (baseline), une forêt aléatoire et XGBoost.
- **B** : n-grammes de caractères TF-IDF, avec une régression logistique.
- **C** : embeddings `all-MiniLM-L6-v2` (sentence-transformers), utilisés en inférence seule, avec une régression logistique et XGBoost.
- **A + C** : les deux représentations combinées.

Le rapport (problématique, données, méthodes, résultats, analyse critique, limites) est rédigé **dans le notebook**.

## Contenu du dépôt

```
phishing_embeddings_sujet7.ipynb    notebook et rapport, exécutable de haut en bas
figures/                            courbes PR et matrices de confusion produites par le notebook
app.py, templates/                  page web locale pour tester une URL
phishing_features.py                représentation A pour la page web (identique au notebook, vérifié en section 17)
requirements.txt                    dépendances aux versions fixées
```

Les dossiers `data/` (données brutes), `cache/` (embeddings calculés), `models/` (modèles exportés) et `.venv/` ne sont pas versionnés.

## Données

**PhiUSIIL Phishing URL Dataset** de Prasad et Chandra (2024), dépôt UCI n° 967, licence CC BY 4.0 :
<https://archive.ics.uci.edu/dataset/967>

Il n'y a rien à télécharger à la main : la première cellule de données du notebook télécharge l'archive depuis l'UCI dans `data/` si elle n'y est pas déjà. Seules les colonnes `URL` et `label` sont utilisées (attention, dans ce jeu `label` vaut 1 pour une URL légitime et 0 pour du phishing).

## Installation et exécution

Utilisez Python 3.11.

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
jupyter notebook phishing_embeddings_sujet7.ipynb
```

Ensuite, faites *Run All*. Comptez environ 15 à 20 minutes sur un CPU, dont environ 1 minute pour l'encodage des embeddings, qui est mis en cache pour les exécutions suivantes. Le modèle `all-MiniLM-L6-v2` (environ 90 Mo) est téléchargé automatiquement depuis Hugging Face au premier lancement.

Le notebook fonctionne aussi sur Google Colab : il suffit d'exécuter `!pip install tldextract sentence-transformers xgboost` en première cellule.

## Tester une URL

Il existe deux façons de tester une URL. Dans les deux cas, il faut d'abord exécuter le notebook jusqu'au bout, car les modèles sont entraînés par le notebook.

- **Dans le notebook (section 16)**, utilisez `tester_url("https://exemple.com")`.
- **Avec la page web locale** : la section 17 du notebook exporte les modèles dans `models/detecteur_phishing.joblib`. Lancez ensuite :

  ```bash
  python app.py
  ```

  puis ouvrez <http://127.0.0.1:5000>. La page affiche le verdict du meilleur modèle (A + C · XGBoost), le score de chaque modèle par rapport à son seuil, ainsi que les caractéristiques extraites. Le premier test d'une URL prend quelques secondes, le temps de charger le modèle d'embeddings.

La page n'analyse que le **nom d'hôte** et ne visite jamais l'URL. Elle a les mêmes limites que les modèles, décrites dans la section 15 du notebook. Un site légitime avec un sous-domaine, comme `mail.google.com`, peut être signalé à tort. À l'inverse, un phishing sur un nom banal en `.com` peut passer pour légitime.

## Reproductibilité et rigueur

- Graine fixée (`SEED = 42`). Les versions des bibliothèques sont affichées en tête du notebook.
- Les doublons sont supprimés **avant** le découpage.
- Le découpage se fait **par domaine enregistré** (64 / 16 / 20 %), et la validation croisée utilise `GroupKFold`.
- Les opérations apprises (standardisation, TF-IDF) sont placées dans des `Pipeline` et ajustées sur l'entraînement uniquement.
- Le seuil d'alerte est choisi sur la validation. Le test n'est utilisé qu'une fois.

## Éthique

Le projet n'utilise que des données publiques. Les transformations d'URL du test de robustesse sont simulées hors ligne : aucune URL n'est visitée et aucun système réel n'est attaqué.
