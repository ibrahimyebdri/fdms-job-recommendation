# sudo apt update && sudo apt install -y python3 python3-venv python3-pip
# mkdir -p ~/tp2 && cd ~/tp2
# python3 -m venv venv && source venv/bin/activate
# pip install numpy pandas scipy scikit-learn networkx matplotlib
# python3 -c "import sklearn, networkx, pandas; print('ok')"
#python3 1234final.py --csv ./t.csv --outdir resultats_1234final
#
#
# 4) Module « entreprise » (facultatif : c'est l'entreprise qui cherche des candidats compétents) :
#      python3 1234final.py --offre "We are hiring a Python developer with SQL and cloud experience"
#      python3 1234final.py --profil "registered nurse with five years of hospital experience"
#      python3 1234final.py --offre "..." --profils-fichier candidats.txt    # un profil par ligne
#    Sans option, le programme montre le module avec 4 offres réelles du jeu de test et 5 profils
#    illustratifs ; le résultat est écrit dans resultats_1234final/module_entreprise.txt
# =============================================================================

"""
TP-II  Fouille de Données & Médias Sociaux  (M2 SID, USTO-MB, 2026-2027)
Thème 2 : Méthodes pour la recommandation d'offres d'emploi dans les réseaux sociaux
Dataset  : Kaggle "Job Vacancy Tweets" (prasad22)

FICHIER 1234final.py : méthodes 1, 2, 3 et 4 (la méthode 5 n'est PAS dans ce fichier).

  1. TF-IDF + similarité cosinus          (recommandation par le contenu, référence)
  2. LSA + K-Means                        (clustering des offres, recommandation dans le cluster)
  3. LDA (modèle de thèmes)               (recommandation par proximité des distributions de thèmes)
  4. Graphe kNN + Louvain + Random Walk   (détection de communautés, classement par
                                           PageRank personnalisé à l'intérieur de la communauté)

Les quatre techniques sont comparées sur le MÊME découpage avec les mêmes métriques.

Données : UNIQUEMENT le fichier réel Job_Tweets.csv (colonne "Text"), lu en entier (aucune donnée
générée). Les doublons exacts sont retirés ; les lieux ("in Houston, TX") sont enlevés du texte
avant la vectorisation, sinon les noms de villes dominent la similarité (option --keep-locations
pour les conserver).

Protocole apprentissage / test : le corpus nettoyé est coupé au hasard (graine 42) en 80 % pour
l'APPRENTISSAGE (traitement) et 20 % pour le TEST (option --test-size). TOUS les modèles (TF-IDF, LSA,
K-Means, LDA, graphe kNN, communautés) sont ajustés sur les 80 % seulement. Les offres du test sont
seulement projetées avec ces modèles (transform) : ce sont des offres nouvelles. Chaque offre de test
sert de requête ; on lui recommande les offres de l'apprentissage les plus proches, puis on mesure la
qualité (précision@k, MRR, ...) avec les pseudo-étiquettes de métier.

Module « entreprise » (recommandation dans les DEUX sens). Aujourd'hui c'est l'entreprise qui cherche les
candidats compétents. Le dataset ne contient que des offres (aucun candidat) : le module réutilise donc les
modèles appris sur les offres (TF-IDF, LSA, K-Means, LDA, graphe Louvain) pour comparer n'importe quel texte
(offre ou profil) à tout le catalogue :
  - côté ENTREPRISE : pour une offre, le « profil recherché » (compétences et mots-clés dominants du groupe
    K-Means, de la communauté Louvain et du thème LDA de l'offre) et, si des profils candidats sont fournis
    (--profil, --profils-fichier), leur CLASSEMENT par adéquation à l'offre (cosinus TF-IDF + LSA), avec les
    compétences communes et les mots-clés manquants ;
  - côté CANDIDAT : pour un profil, les offres recommandées par chacune des quatre techniques.
Les profils de démonstration (DEMO_PROFILS) sont écrits à la main et ne sont pas des données du dataset.
Il n'y a pas de vérité terrain côté candidats : ce module n'est donc pas évalué par des métriques.

Utilisation (Linux), Job_Tweets.csv placé dans le dossier courant :
    python3 1234final.py
    python3 1234final.py --csv chemin/vers/Job_Tweets.csv --outdir mes_resultats

Tous les graphes (PNG) et tableaux (CSV/TXT) sont écrits dans --outdir (défaut : resultats_1234final).
"""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice

import matplotlib

matplotlib.use("Agg")  # pas d'écran nécessaire (serveur / terminal Linux)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import Normalizer

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# 0. PARAMÈTRES MODIFIABLES
# =============================================================================

# Mots présents dans presque TOUTES les offres (observés sur le vocabulaire réel de Job_Tweets.csv) :
# ils ne distinguent pas un métier d'un autre, on les retire.
DOMAIN_STOPWORDS = {
    "job", "jobs", "hiring", "hire", "hires", "hired", "apply", "vacancy", "vacancies", "opening",
    "openings", "position", "positions", "latest", "new", "today", "now", "link", "click", "amp", "com",
    "http", "https", "www", "retweet", "via", "needed", "wanted", "looking", "alert", "urgent", "join",
    "team", "career", "careers", "work", "working", "opportunity", "opportunities", "recruiting",
    "recruitment", "required", "requirement", "requirements", "candidate", "candidates", "description",
    "visit", "interested", "check", "jobsearch", "hiringnow", "nowhiring", "jobopening", "jobalert",
    "jobseekers", "jobseeker", "joblisting", "jobfair", "details", "currently", "send", "information",
    "learn", "know", "people", "like", "want", "help", "resume", "time", "location", "great", "just",
    "will", "can", "get", "please", "one", "day", "role", "need", "open", "find", "ready", "come",
    "start", "available", "experience", "interview", "company",
}

# Lexique servant UNIQUEMENT à fabriquer des "pseudo-étiquettes" de famille de métier, pour
# évaluer les recommandations (le dataset n'a pas de vérité terrain). Construit à partir des
# intitulés les plus fréquents du fichier réel. Modifiable.
LEXICON = {
    "tech": [
        "developer", "software", "programmer", "python", "java", "javascript", "devops", "cloud",
        "cybersecurity", "cyber security", "frontend", "backend", "full stack", "fullstack",
        "data scientist", "data engineer", "data analyst", "machine learning", "sql", "web developer",
        "it support", "information technology", "network engineer", "systems administrator",
        "qa engineer",
    ],
    "sante": [
        "nurse", "nursing", "lpn", "cna", "medical", "healthcare", "hospital", "clinic", "clinical",
        "patient", "pharmacist", "pharmacy", "physician", "doctor", "therapist", "caregiver", "dental",
        "dentist", "paramedic", "home health", "phlebotomist", "radiology",
    ],
    "vente_marketing": [
        "sales", "marketing", "seo", "business development", "account executive", "retail",
        "merchandiser", "social media", "cashier", "store manager",
    ],
    "finance_admin": [
        "accountant", "accounting", "finance", "financial", "audit", "auditor", "bookkeeper", "payroll",
        "banking", "bank", "receptionist", "administrative", "office assistant", "clerk",
        "human resources", "executive assistant", "data entry",
    ],
    "ingenierie_metiers": [
        "mechanical", "electrical", "civil", "construction", "welder", "plumber", "electrician",
        "mechanic", "maintenance", "carpenter", "hvac", "field technician", "service technician",
        "machinist", "site engineer",
    ],
    "logistique": [
        "driver", "warehouse", "logistics", "courier", "delivery", "forklift", "trucking",
        "supply chain", "cdl", "shipping", "material handler", "dispatcher",
    ],
    "education_restauration": [
        "teacher", "tutor", "lecturer", "school", "professor", "chef", "cook", "restaurant", "hotel",
        "waiter", "waitress", "barista", "housekeeping", "food service", "kitchen", "bartender",
        "instructor",
    ],
    "service_client": ["customer service", "call center", "customer support", "customer success"],
}

# États américains : servent à repérer les lieux du type "in Houston, TX" (voir clean_tweet).
US_STATES = (
    "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM "
    "NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY"
).split()

TOKEN_PATTERN = r"(?u)\b[^\W\d_]{3,}\b"  # mots de >= 3 lettres
BONUS = 10.0  # bonus "même groupe" : place le groupe avant le reste du classement
METHODS = ["TF-IDF cosinus", "K-Means (LSA)", "LDA", "Louvain + RWR"]
PALETTE = plt.get_cmap("tab10")


# =============================================================================
# 1. CHARGEMENT ET NETTOYAGE
# =============================================================================
_T_LAST = [time.perf_counter()]


def tick(label: str) -> None:
    """Affiche le temps écoulé depuis la dernière étape (suivi de performance)."""
    now = time.perf_counter()
    print(f"[temps] {label} : {now - _T_LAST[0]:.1f} s")
    _T_LAST[0] = now


def load_dataset(path: str, text_col: str) -> pd.DataFrame:
    """Lit le fichier CSV réel (AUCUNE donnée générée) et vérifie la colonne de texte."""
    if not os.path.isfile(path):
        raise SystemExit(f"Fichier introuvable : {path}\n"
                         "Placez Job_Tweets.csv à côté du script, ou utilisez --csv chemin/vers/fichier.csv")
    last_err = None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False)
            break
        except UnicodeDecodeError as e:
            last_err = e
    else:
        raise SystemExit(f"Impossible de lire {path} : {last_err}")
    if text_col not in df.columns:
        raise SystemExit(f"Colonne '{text_col}' absente. Colonnes disponibles : {list(df.columns)}")
    return df


_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\w+)")
_RT = re.compile(r"^\s*rt\s+", re.IGNORECASE)
# "in Houston, TX" / "at Saint Louis Park, MN" / "Location: Boston, MA"
_LOC = re.compile(r"\b(?:(?i:in|at|near)\s+|(?i:location):\s*)"
                  r"((?:[A-Z][\w.'’-]*\s){0,3}[A-Z][\w.'’-]*),\s*(?:" + "|".join(US_STATES) + r")\b")


def _split_hashtag(m: re.Match) -> str:
    # "#DataEngineer" -> " Data Engineer " (on coupe le CamelCase avant de passer en minuscules)
    return " " + re.sub(r"(?<=[a-z])(?=[A-Z])", " ", m.group(1)) + " "


def _strip_location(s: str) -> str:
    """Retire les lieux "in Ville, ST" et les hashtags qui répètent la ville (#Houston, #HoustonJobs).
    Sans cela, les noms de villes (rares donc très pondérés par TF-IDF) dominent la similarité :
    on recommanderait des offres de la même ville au lieu du même métier."""
    m = _LOC.search(s)
    if not m:
        return s
    words = re.findall(r"[A-Za-z]+", m.group(1).lower())
    joined = "".join(words)
    s = _LOC.sub(" ", s)

    def drop_tag(h: re.Match) -> str:
        tag = h.group(1).lower()
        if tag in words or tag == joined or (tag.startswith(joined) and tag[len(joined):] in ("job", "jobs", "hiring")):
            return " "
        return h.group(0)

    return _HASHTAG.sub(drop_tag, s)


def clean_tweet(text: str, strip_loc: bool = True) -> str:
    """Nettoyage : entités HTML, URL, lieux, mentions, RT, hashtags découpés, ponctuation, chiffres."""
    t = html.unescape(str(text))
    t = _URL.sub(" ", t)
    if strip_loc:
        t = _strip_location(t)
    t = _MENTION.sub(" ", t)
    t = _RT.sub(" ", t)
    t = _HASHTAG.sub(_split_hashtag, t)
    t = t.lower()
    t = re.sub(r"[^a-zàâçéèêëîïôûùüÿñæœ\s]", " ", t)
    return " ".join(w for w in t.split() if len(w) > 2)


def prepare_corpus(raw_df: pd.DataFrame, text_col: str, keep_locations: bool, max_docs: int, seed: int) -> pd.DataFrame:
    """Corpus complet : on garde TOUS les tweets, sauf ceux trop courts et les doublons exacts."""
    raw = raw_df[text_col].fillna("").astype(str)
    full = raw.map(lambda s: clean_tweet(s, False))            # texte nettoyé, lieux conservés
    clean = full if keep_locations else raw.map(lambda s: clean_tweet(s, True))
    df = pd.DataFrame({"raw": raw, "clean": clean, "_full": full})
    if "Timestamp" in raw_df.columns:
        df["date"] = pd.to_datetime(raw_df["Timestamp"], errors="coerce", utc=True)
    if "Source" in raw_df.columns:
        df["source"] = raw_df["Source"].astype(str).str.extract(r">([^<]+)<")[0].fillna("autre")
    df["hashtags"] = raw.map(lambda s: [h.lower() for h in _HASHTAG.findall(s)])
    df["n_tokens"] = df["clean"].str.split().str.len()
    n0 = len(df)
    df = df[df["n_tokens"] >= 3]
    n1 = len(df)
    df = df.drop_duplicates(subset="_full")  # doublons exacts (même tweet publié plusieurs fois)
    n2 = len(df)
    n_loc = int((df["clean"] != df["_full"]).sum())
    df = df.drop(columns="_full")
    if max_docs and len(df) > max_docs:
        df = df.sample(max_docs, random_state=seed)
    df = df.reset_index(drop=True)
    print(f"[corpus] lignes lues={n0} | >=3 mots={n1} | sans doublons exacts={n2} | retenues={len(df)}"
          f" | tweets dont le lieu a été retiré={n_loc}")
    return df


# =============================================================================
# 2. REPRÉSENTATIONS (TF-IDF, comptages, LSA)
# =============================================================================
@dataclass
class Features:
    df: pd.DataFrame
    X: sp.csr_matrix          # TF-IDF (unigrammes + bigrammes)
    vocab: np.ndarray
    C: sp.csr_matrix          # comptages de mots (pour LDA)
    c_vocab: np.ndarray
    Z: np.ndarray             # espace LSA normalisé (commun à K-Means, kNN, diversité)
    tfidf: TfidfVectorizer = None   # modèles APPRIS sur l'apprentissage, réutilisés pour projeter le test
    cv: CountVectorizer = None
    svd: TruncatedSVD = None


def build_features(df: pd.DataFrame, stop: set[str], lsa_dim: int, seed: int) -> Features:
    stop_list = sorted(stop)
    tfidf = TfidfVectorizer(stop_words=stop_list, ngram_range=(1, 2), min_df=3, max_df=0.3,
                            sublinear_tf=True, max_features=80000, token_pattern=TOKEN_PATTERN)
    X = tfidf.fit_transform(df["clean"])
    cv = CountVectorizer(stop_words=stop_list, min_df=max(3, int(0.0002 * len(df))), max_df=0.3,
                         max_features=8000, token_pattern=TOKEN_PATTERN)
    C = cv.fit_transform(df["clean"])
    keep = (X.getnnz(axis=1) > 0) & (C.getnnz(axis=1) > 0)  # documents devenus vides : on les retire
    if keep.sum() < len(df):
        print(f"[features] {int((~keep).sum())} documents vides après filtrage des mots vides")
    df = df[keep].reset_index(drop=True)
    X, C = X[keep].tocsr(), C[keep].tocsr()
    n_comp = int(min(lsa_dim, X.shape[1] - 1, X.shape[0] - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=seed)
    Z = Normalizer(copy=False).fit_transform(svd.fit_transform(X)).astype(np.float32)  # float32 : 2x moins de mémoire
    print(f"[features] docs={X.shape[0]} | TF-IDF termes={X.shape[1]} | LDA termes={C.shape[1]} "
          f"| LSA dim={n_comp} (variance expliquée={svd.explained_variance_ratio_.sum():.2%})")
    return Features(df, X, tfidf.get_feature_names_out(), C, cv.get_feature_names_out(), Z, tfidf, cv, svd)


@dataclass
class Queries:
    """Offres du jeu de TEST (20 %) projetées dans les espaces appris sur l'apprentissage (80 %).
    Elles n'ont JAMAIS servi à ajuster un modèle : ce sont des offres nouvelles pour le système."""
    df: pd.DataFrame
    X: sp.csr_matrix                 # TF-IDF (vocabulaire de l'apprentissage)
    C: sp.csr_matrix                 # comptages (vocabulaire LDA de l'apprentissage)
    Z: np.ndarray                    # espace LSA de l'apprentissage
    theta: np.ndarray = None         # distribution de thèmes LDA (rempli dans main)
    nn_idx: np.ndarray = None        # k plus proches voisins dans l'apprentissage (insertion dans le graphe kNN)
    nn_w: np.ndarray = None          # poids (cosinus) de ces voisins

    def __len__(self) -> int:
        return self.X.shape[0]

    def part(self, sel) -> "Queries":
        pick = lambda a: None if a is None else a[sel]  # noqa: E731
        df = self.df.iloc[sel].reset_index(drop=True)
        return Queries(df, self.X[sel], self.C[sel], self.Z[sel], pick(self.theta), pick(self.nn_idx), pick(self.nn_w))


def split_train_test(df: pd.DataFrame, test_size: float, seed: int):
    """Découpage aléatoire reproductible : (1 - test_size) pour l'apprentissage, test_size pour le test."""
    perm = np.random.default_rng(seed).permutation(len(df))
    n_test = int(round(test_size * len(df)))
    test = df.iloc[np.sort(perm[:n_test])].reset_index(drop=True)
    train = df.iloc[np.sort(perm[n_test:])].reset_index(drop=True)
    return train, test


def transform_queries(F: Features, test_df: pd.DataFrame) -> Queries:
    """Projette le jeu de test avec les modèles ajustés sur l'apprentissage (transform, jamais fit)."""
    X = F.tfidf.transform(test_df["clean"])
    C = F.cv.transform(test_df["clean"])
    keep = (X.getnnz(axis=1) > 0) & (C.getnnz(axis=1) > 0)
    if keep.sum() < len(test_df):
        print(f"[test] {int((~keep).sum())} offres de test vides après filtrage (retirées)")
    df = test_df[keep].reset_index(drop=True)
    X, C = X[keep].tocsr(), C[keep].tocsr()
    Z = Normalizer(copy=False).fit_transform(F.svd.transform(X)).astype(np.float32)
    return Queries(df, X, C, Z)


def query_neighbors(Zq: np.ndarray, Zt: np.ndarray, k: int, chunk: int = 500):
    """k plus proches voisins (cosinus) de chaque offre de test parmi les offres d'apprentissage :
    c'est l'insertion de la nouvelle offre dans le graphe kNN, sans reconstruire le graphe."""
    kk = min(k, Zt.shape[0])
    idx = np.empty((len(Zq), kk), dtype=np.int64)
    w = np.empty((len(Zq), kk), dtype=np.float32)
    for s in range(0, len(Zq), chunk):
        S = Zq[s:s + chunk] @ Zt.T
        part = np.argpartition(S, Zt.shape[0] - kk, axis=1)[:, Zt.shape[0] - kk:]
        idx[s:s + chunk] = part
        w[s:s + chunk] = np.clip(np.take_along_axis(S, part, axis=1), 1e-6, None)
    return idx, w


def vote_labels(nn_idx: np.ndarray, nn_w: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Groupe d'une nouvelle offre = vote pondéré (cosinus) de ses voisins d'apprentissage."""
    nb = labels[nn_idx]
    return np.array([np.bincount(nb[i], weights=nn_w[i]).argmax() for i in range(len(nb))], dtype=int)


def top_terms(X, vocab: np.ndarray, labels: np.ndarray, n: int = 10) -> dict:
    """Termes les plus pondérés (TF-IDF moyen) de chaque groupe."""
    out = {}
    for g in np.unique(labels):
        idx = np.where(labels == g)[0]
        m = np.asarray(X[idx].mean(axis=0)).ravel()
        out[int(g)] = vocab[np.argsort(m)[::-1][:n]].tolist()
    return out


# =============================================================================
# 3. LES QUATRE TECHNIQUES
# =============================================================================
def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices des k meilleurs scores par ligne (colonnes = offres du catalogue d'apprentissage)."""
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
    return np.take_along_axis(part, order, axis=1)


class Recommender:
    """Interface commune : chaque technique fournit une matrice de scores (offres de TEST x offres
    d'APPRENTISSAGE). On recommande donc, pour une offre nouvelle, les offres connues les plus proches."""
    name = "base"
    batch = 250

    def score_matrix(self, Q: Queries) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def recommend(self, Q: Queries, k: int) -> np.ndarray:
        out = []
        for i in range(0, len(Q), self.batch):
            out.append(top_k_indices(self.score_matrix(Q.part(slice(i, i + self.batch))), k))
        return np.vstack(out)


# --- T1 : TF-IDF + cosinus ---------------------------------------------------
class TfidfCosine(Recommender):
    name = METHODS[0]

    def __init__(self, X: sp.csr_matrix):
        self.X = X  # lignes déjà normalisées L2 -> produit scalaire = cosinus

    def score_matrix(self, Q):
        return (Q.X @ self.X.T).toarray()


# --- T2 : LSA + K-Means ------------------------------------------------------
def fit_kmeans(Z: np.ndarray, k_grid: list[int], k_fixed: int | None, seed: int):
    """Choix de k par silhouette (grille avec n_init=3 : rapide), puis modèle final soigné (n_init=10)."""
    rows = []
    if k_fixed:
        best_k = k_fixed
    else:
        for k in k_grid:
            km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(Z)
            sil = silhouette_score(Z, km.labels_, sample_size=min(5000, len(Z)), random_state=seed)
            rows.append({"k": k, "inertie": km.inertia_, "silhouette": sil})
        sel_tmp = pd.DataFrame(rows)
        best_k = int(sel_tmp.loc[sel_tmp["silhouette"].idxmax(), "k"])
    km = KMeans(n_clusters=best_k, n_init=5, random_state=seed).fit(Z)
    print(f"[K-Means] k choisi = {best_k} (silhouette max)")
    if rows and best_k == max(k_grid):
        print("[K-Means] note : la silhouette est encore croissante au bord de la grille ; "
              "--k-max permet de l'élargir (ou --k-clusters de fixer k).")
    return km, pd.DataFrame(rows), best_k


class KMeansRec(Recommender):
    name = METHODS[1]

    def __init__(self, Z: np.ndarray, labels: np.ndarray, km: KMeans):
        self.Z, self.labels, self.km = Z, labels, km

    def score_matrix(self, Q):
        qlab = self.km.predict(Q.Z)  # cluster de la nouvelle offre = centroïde le plus proche
        sim = Q.Z @ self.Z.T
        same = qlab[:, None] == self.labels[None, :]
        return sim + np.float32(BONUS) * same  # d'abord le cluster, classé par cosinus ; sinon repli global


# --- T3 : LDA ----------------------------------------------------------------
def umass_coherence(B: sp.csc_matrix, topic_word: np.ndarray, top_n: int = 10) -> float:
    """Cohérence UMass moyenne (plus proche de 0 = thèmes plus cohérents). B = présence binaire doc x mot."""
    scores = []
    for t in topic_word:
        top = np.argsort(t)[::-1][:top_n]
        sub = B[:, top]
        co = (sub.T @ sub).toarray()
        d = np.diag(co)
        s = 0.0
        for m in range(1, len(top)):
            for l in range(m):
                s += math.log((co[m, l] + 1.0) / d[l])
        scores.append(s)
    return float(np.mean(scores))


def fit_lda(C: sp.csr_matrix, k_grid: list[int], k_fixed: int | None, seed: int, sample_size: int = 6000):
    """Le nombre de thèmes est choisi sur un échantillon (rapide) ; le modèle FINAL est appris sur
    TOUS les documents."""
    B = (C > 0).astype(np.float32).tocsc()  # calculé une seule fois (cohérence sur le corpus entier)
    rows = []
    if k_fixed:
        best_k = k_fixed
    else:
        rng = np.random.default_rng(seed)
        Cs = C[np.sort(rng.choice(C.shape[0], size=min(sample_size, C.shape[0]), replace=False))]
        for k in k_grid:
            t0 = time.perf_counter()
            m = LatentDirichletAllocation(n_components=k, learning_method="online", max_iter=8,
                                          batch_size=1024, random_state=seed, n_jobs=-1).fit(Cs)
            rows.append({"k": k, "coherence_umass": umass_coherence(B, m.components_),
                         "perplexite_echantillon": m.perplexity(Cs), "secondes": time.perf_counter() - t0})
        sel_tmp = pd.DataFrame(rows)
        best_k = int(sel_tmp.loc[sel_tmp["coherence_umass"].idxmax(), "k"])
    lda = LatentDirichletAllocation(n_components=best_k, learning_method="online", max_iter=12,
                                    batch_size=1024, random_state=seed, n_jobs=-1).fit(C)
    print(f"[LDA] nombre de thèmes choisi = {best_k} (cohérence UMass max) ; modèle final sur {C.shape[0]} documents")
    return lda, pd.DataFrame(rows), best_k


class LDARec(Recommender):
    name = METHODS[2]

    def __init__(self, theta: np.ndarray):
        # coefficient de Bhattacharyya = 1 - distance de Hellinger^2 : sum(sqrt(p*q))
        self.sq = np.sqrt(theta)

    def score_matrix(self, Q):
        return np.sqrt(Q.theta) @ self.sq.T


# --- T4 : graphe kNN + Louvain + marche aléatoire avec redémarrage ------------
def _knn_block(Z: np.ndarray, s: int, e: int, kk: int):
    S = Z[s:e] @ Z.T                                   # cosinus (Z est normalisé), float32
    S[np.arange(e - s), np.arange(s, e)] = -np.inf     # on exclut le document lui-même
    n = S.shape[1]
    part = np.argpartition(S, n - kk, axis=1)[:, n - kk:]  # kk plus grandes similarités
    return s, e, part, np.clip(np.take_along_axis(S, part, axis=1), 1e-6, None)


def build_knn_graph(Z: np.ndarray, k: int, chunk: int = 400) -> sp.csr_matrix:
    """Matrice d'adjacence symétrique pondérée par le cosinus (graphe des k plus proches voisins).
    Calcul EXACT par blocs en float32, blocs traités en parallèle (threads : numpy libère le GIL) ;
    on ne construit jamais la matrice n x n complète (mémoire bornée)."""
    n = Z.shape[0]
    kk = min(k, n - 1)
    rows = np.repeat(np.arange(n), kk)
    cols = np.empty(n * kk, dtype=np.int32)
    w = np.empty(n * kk, dtype=np.float32)
    starts = range(0, n, chunk)
    workers = max(1, min(3, os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for s0, e0, part, val in ex.map(lambda s: _knn_block(Z, s, min(s + chunk, n), kk), starts):
            cols[s0 * kk:e0 * kk] = part.ravel()
            w[s0 * kk:e0 * kk] = val.ravel()
    A = sp.coo_matrix((w, (rows, cols)), shape=(n, n)).tocsr()
    return A.maximum(A.T).tocsr()


def run_louvain(G: nx.Graph, resolution: float, seed: int) -> np.ndarray:
    comms = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    comms = sorted(comms, key=len, reverse=True)  # communauté 0 = la plus grande
    labels = np.empty(G.number_of_nodes(), dtype=int)
    for c, members in enumerate(comms):
        labels[list(members)] = c
    return labels


def _louvain_point(G: nx.Graph, r: float, seed: int) -> dict:
    lab = run_louvain(G, r, seed)
    comms = [set(np.where(lab == c)[0].tolist()) for c in np.unique(lab)]
    return {"resolution": r, "n_communautes": len(comms),
            "modularite": nx.community.modularity(G, comms, weight="weight")}  # modularité standard


def louvain_sweep(G: nx.Graph, resolutions: list[float], seed: int, known: dict | None = None) -> pd.DataFrame:
    """Balayage de la résolution (résultats déjà connus réutilisés ; le reste en parallèle)."""
    known = known or {}
    todo = [r for r in resolutions if r not in known]
    rows = Parallel(n_jobs=max(1, min(len(todo), os.cpu_count() or 1)))(
        delayed(_louvain_point)(G, r, seed) for r in todo) if todo else []
    rows += list(known.values())
    return pd.DataFrame(sorted(rows, key=lambda d: d["resolution"]))


class LouvainRWR(Recommender):
    name = METHODS[3]

    def __init__(self, A: sp.csr_matrix, labels: np.ndarray, alpha: float = 0.15, n_iter: int = 30):
        deg = np.asarray(A.sum(axis=1)).ravel()
        deg[deg == 0] = 1.0
        self.PT = (sp.diags(1.0 / deg) @ A).T.tocsr().astype(np.float32)  # transposée de la matrice de transition
        self.labels, self.alpha, self.n_iter = labels, alpha, n_iter
        self.needs_nn = True  # la nouvelle offre est insérée dans le graphe via ses voisins (query_neighbors)

    def score_matrix(self, Q):
        n, nq = self.PT.shape[0], len(Q)
        # nouvelle offre = nouveau noeud relié à ses k plus proches voisins : le redémarrage se fait sur eux
        E = np.zeros((n, nq), dtype=np.float32)
        E[Q.nn_idx.T, np.arange(nq)[None, :]] = (Q.nn_w / Q.nn_w.sum(axis=1, keepdims=True)).T
        R = E.copy()
        for _ in range(self.n_iter):  # r <- alpha*e + (1-alpha) * P^T r
            R = self.alpha * E + (1 - self.alpha) * (self.PT @ R)
        qlab = vote_labels(Q.nn_idx, Q.nn_w, self.labels)  # communauté de la nouvelle offre (vote des voisins)
        same = qlab[:, None] == self.labels[None, :]
        return R.T + np.float32(BONUS) * same  # communauté d'abord, puis proximité dans le graphe




# =============================================================================
# 4. ÉVALUATION
# =============================================================================
def weak_labels(texts: pd.Series, lexicon: dict) -> np.ndarray:
    """Pseudo-étiquette = catégorie dont le lexique est le plus présent ('' si aucune ou égalité)."""
    cats = list(lexicon)
    pats = [re.compile(r"\b(?:" + "|".join(re.escape(t) for t in sorted(lexicon[c], key=len, reverse=True))
                       + r")s?\b") for c in cats]
    out = []
    for t in texts:
        counts = np.array([len(p.findall(t)) for p in pats])
        top = counts.max()
        out.append("" if top == 0 or (counts == top).sum() > 1 else cats[int(counts.argmax())])
    return np.array(out, dtype=object)


def precision_curves(recs: np.ndarray, q_labels: np.ndarray, labels: np.ndarray) -> dict:
    """P@k (k=1..K), MRR, Hit@K, part de recommandations étiquetées. Précision calculée sur les items étiquetés."""
    K = recs.shape[1]
    rl = labels[recs]
    ql = q_labels[:, None]  # pseudo-étiquette de l'offre de TEST ; `labels` = celles du catalogue d'apprentissage
    labeled = rl != ""
    rel = (rl == ql) & labeled
    p_at = []
    for k in range(1, K + 1):
        denom = labeled[:, :k].sum(axis=1)
        ok = denom > 0
        p_at.append(float(np.mean(rel[ok, :k].sum(axis=1) / denom[ok])) if ok.any() else float("nan"))
    first = np.where(rel.any(axis=1), rel.argmax(axis=1) + 1, 0)
    mrr = float(np.mean(np.where(first > 0, 1.0 / np.maximum(first, 1), 0.0)))
    return {"p_at": p_at, "mrr": mrr, "hit": float(rel.any(axis=1).mean()),
            "labeled_share": float(labeled.mean())}


def intra_list_diversity(recs: np.ndarray, Z: np.ndarray) -> float:
    V = Z[recs]  # (nq, k, d)
    k = recs.shape[1]
    G = np.einsum("qkd,qld->qkl", V, V)
    tr = np.einsum("qkk->q", G)
    mean_sim = (G.sum(axis=(1, 2)) - tr) / (k * (k - 1))
    return float(1.0 - mean_sim.mean())


def partition_quality(Z: np.ndarray, labels: np.ndarray, seed: int) -> dict:
    n_groups = len(np.unique(labels))
    if n_groups < 2 or n_groups >= len(labels):
        return {"n_groupes": n_groups, "silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    return {"n_groupes": n_groups,
            "silhouette": silhouette_score(Z, labels, sample_size=min(5000, len(Z)), random_state=seed),
            "davies_bouldin": davies_bouldin_score(Z, labels),
            "calinski_harabasz": calinski_harabasz_score(Z, labels)}


def agreement_matrices(parts: dict, wl: np.ndarray):
    """NMI et ARI entre partitions (et pseudo-étiquettes, sur les documents étiquetés)."""
    names = list(parts) + ["Pseudo-étiquettes"]
    allp = {**parts, "Pseudo-étiquettes": wl}
    lab = wl != ""
    nmi = np.eye(len(names))
    ari = np.eye(len(names))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j:
                continue
            m = lab if ("Pseudo-étiquettes" in (a, b)) else np.ones_like(lab, dtype=bool)
            if m.sum() < 2:
                nmi[i, j] = ari[i, j] = np.nan
                continue
            nmi[i, j] = normalized_mutual_info_score(allp[a][m], allp[b][m])
            ari[i, j] = adjusted_rand_score(allp[a][m], allp[b][m])
    return names, nmi, ari


def jaccard_overlap(recs_by_method: dict) -> pd.DataFrame:
    names = list(recs_by_method)
    M = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for a in names:
        for b in names:
            if a == b:
                continue
            ra, rb = recs_by_method[a], recs_by_method[b]
            js = [len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(ra, rb)]
            M.loc[a, b] = float(np.mean(js))
    return M


# =============================================================================
# 5. GRAPHES
# =============================================================================
def save(fig, outdir: str, name: str) -> None:
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, name), dpi=150)
    plt.close(fig)
    print(f"[graphe] {name}")


def colors_for(labels: np.ndarray, top: int = 10):
    """Couleur par groupe pour les `top` plus gros groupes, gris pour les autres."""
    counts = Counter(labels.tolist())
    keep = [g for g, _ in counts.most_common(top)]
    cmap = {g: PALETTE(i % 10) for i, g in enumerate(keep)}
    return [cmap.get(g, (0.8, 0.8, 0.8, 1.0)) for g in labels], cmap


def plot_eda(F: Features, outdir: str) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].hist(F.df["n_tokens"], bins=30, color="#4C78A8", edgecolor="white")
    ax[0].set(title="Longueur des tweets nettoyés", xlabel="nombre de mots", ylabel="tweets")
    df_ = np.asarray((F.C > 0).sum(axis=0)).ravel()
    top = np.argsort(df_)[::-1][:20][::-1]
    ax[1].barh(F.c_vocab[top], df_[top], color="#F58518")
    ax[1].set(title="20 mots les plus fréquents (nb de tweets)", xlabel="tweets")
    save(fig, outdir, "01_eda_longueur_et_mots.png")

    tags = Counter(h for hs in F.df["hashtags"] for h in set(hs))
    if tags:
        common = tags.most_common(20)[::-1]
        fig, ax = plt.subplots(figsize=(8, 5.5))
        ax.barh([f"#{h}" for h, _ in common], [c for _, c in common], color="#54A24B")
        ax.set(title="20 hashtags les plus utilisés", xlabel="tweets")
        save(fig, outdir, "02_hashtags.png")

    if "source" in F.df.columns:
        top = F.df["source"].value_counts().head(10)[::-1]
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.barh(top.index, top.values, color="#E45756")
        ax.set(title="10 sources (clients) qui publient le plus d'offres", xlabel="tweets")
        save(fig, outdir, "03a_sources.png")

    if "date" in F.df.columns:
        d = pd.to_datetime(F.df["date"], utc=True, errors="coerce").dropna()
        if len(d) > 10 and (d.max() - d.min()).days >= 30:
            monthly = d.dt.tz_localize(None).dt.to_period("M").value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(10, 3.8))
            ax.bar(monthly.index.astype(str), monthly.values, color="#B279A2")  # seuls les mois présents dans le fichier
            ax.set(title="Nombre d'offres par mois (mois présents dans le fichier)", xlabel="mois", ylabel="tweets")
            ax.tick_params(axis="x", rotation=45)
            save(fig, outdir, "03b_offres_par_mois.png")


def plot_kmeans_selection(sel: pd.DataFrame, best_k: int, outdir: str) -> None:
    if len(sel) < 2:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(sel["k"], sel["inertie"], "o-")
    ax[0].set(title="K-Means : méthode du coude", xlabel="k", ylabel="inertie")
    ax[1].plot(sel["k"], sel["silhouette"], "o-", color="#E45756")
    ax[1].set(title="K-Means : coefficient de silhouette", xlabel="k", ylabel="silhouette")
    for a in ax:
        a.axvline(best_k, ls="--", color="grey")
    save(fig, outdir, "04_kmeans_choix_k.png")


def plot_lda_selection(sel: pd.DataFrame, best_k: int, outdir: str) -> None:
    if len(sel) < 2:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(sel["k"], sel["coherence_umass"], "o-", color="#72B7B2")
    ax[0].set(title="LDA : cohérence UMass (haut = mieux)", xlabel="nombre de thèmes", ylabel="UMass")
    ax[1].plot(sel["k"], sel["perplexite_echantillon"], "o-", color="#FF9DA6")
    ax[1].set(title="LDA : perplexité (échantillon)", xlabel="nombre de thèmes", ylabel="perplexité")
    for a in ax:
        a.axvline(best_k, ls="--", color="grey")
    save(fig, outdir, "05_lda_choix_k.png")


def plot_lda_topics(lda: LatentDirichletAllocation, vocab: np.ndarray, outdir: str, n_words: int = 8) -> None:
    K = lda.components_.shape[0]
    ncols = 4
    nrows = math.ceil(K / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    for t in range(nrows * ncols):
        ax = axes[t // ncols][t % ncols]
        if t >= K:
            ax.axis("off")
            continue
        comp = lda.components_[t] / lda.components_[t].sum()
        top = np.argsort(comp)[::-1][:n_words][::-1]
        ax.barh(vocab[top], comp[top], color=PALETTE(t % 10))
        ax.set_title(f"Thème {t}", fontsize=10)
        ax.tick_params(labelsize=8)
    save(fig, outdir, "06_lda_themes.png")


def plot_projection(Z: np.ndarray, parts: dict, outdir: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z), size=min(4000, len(Z)), replace=False)
    P = PCA(n_components=2, random_state=seed).fit_transform(Z[idx])
    fig, ax = plt.subplots(1, len(parts), figsize=(5.2 * len(parts), 4.8))
    for a, (name, lab) in zip(np.atleast_1d(ax), parts.items()):
        cols, _ = colors_for(lab[idx])
        a.scatter(P[:, 0], P[:, 1], c=cols, s=6, alpha=0.7)
        a.set(title=f"{name} ({len(np.unique(lab))} groupes)", xticks=[], yticks=[])
    fig.suptitle("Projection ACP 2D de l'espace LSA (10 plus gros groupes colorés)")
    save(fig, outdir, "07_projection_partitions.png")


def plot_group_sizes(parts: dict, outdir: str) -> None:
    fig, ax = plt.subplots(1, len(parts), figsize=(5 * len(parts), 3.8))
    for a, (name, lab) in zip(np.atleast_1d(ax), parts.items()):
        sizes = np.sort(np.bincount(lab))[::-1][:30]
        a.bar(range(len(sizes)), sizes, color="#4C78A8")
        a.set(title=f"{name} : taille des groupes", xlabel="groupe (trié)", ylabel="documents")
    save(fig, outdir, "08_tailles_des_groupes.png")


def plot_louvain_sweep(sweep: pd.DataFrame, chosen: float, outdir: str) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
    ax[0].plot(sweep["resolution"], sweep["n_communautes"], "o-")
    ax[0].set(title="Louvain : nombre de communautés", xlabel="résolution", ylabel="communautés")
    ax[1].plot(sweep["resolution"], sweep["modularite"], "o-", color="#E45756")
    ax[1].set(title="Louvain : modularité", xlabel="résolution", ylabel="Q")
    for a in ax:
        a.axvline(chosen, ls="--", color="grey")
    save(fig, outdir, "09_louvain_resolution.png")


def plot_community_graph(A: sp.csr_matrix, labels: np.ndarray, terms: dict, outdir: str, seed: int,
                         max_nodes: int = 40) -> None:
    """Graphe des communautés : un nœud = une communauté, une arête = liens kNN entre communautés."""
    nc = int(labels.max()) + 1
    sizes = np.bincount(labels)
    M = sp.csr_matrix((np.ones(len(labels)), (labels, np.arange(len(labels)))), shape=(nc, len(labels)))
    W = (M @ A @ M.T).toarray()
    np.fill_diagonal(W, 0.0)
    nodes = list(range(min(nc, max_nodes)))  # communautés triées par taille décroissante
    H = nx.Graph()
    H.add_nodes_from(nodes)
    for i in nodes:  # on garde les 3 liens les plus forts de chaque communauté
        for j in sorted(nodes, key=lambda x: -W[i, x])[:3]:
            if j != i and W[i, j] > 0:
                H.add_edge(i, j, weight=W[i, j])
    n_iso = sum(1 for c in list(H.nodes()) if H.degree(c) == 0)
    H.remove_nodes_from([c for c in list(H.nodes()) if H.degree(c) == 0])  # nœuds isolés : hors dessin
    wmax = max([d["weight"] for _, _, d in H.edges(data=True)] or [1.0])
    # k grand = nœuds plus espacés ; beaucoup d'itérations pour bien déplier les hubs
    pos = nx.spring_layout(H, weight="weight", seed=seed, k=3.0 / math.sqrt(max(H.number_of_nodes(), 1)),
                           iterations=300)
    fig, ax = plt.subplots(figsize=(13, 9))
    nx.draw_networkx_edges(H, pos, ax=ax, alpha=0.35,
                           width=[0.5 + 5 * H[u][v]["weight"] / wmax for u, v in H.edges()])
    nx.draw_networkx_nodes(H, pos, ax=ax, node_size=[60 + 40 * math.sqrt(sizes[c]) for c in H.nodes()],
                           node_color=[PALETTE(c % 10) for c in H.nodes()], alpha=0.85)
    nx.draw_networkx_labels(H, pos, ax=ax, font_size=7,
                            labels={c: f"C{c}: " + ", ".join(terms.get(c, [])[:2]) for c in H.nodes()},
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    ax.set_title(f"Graphe des communautés Louvain ({len(nodes)} plus grandes sur {nc}"
                 f"{f', {n_iso} isolée(s) non dessinée(s)' if n_iso else ''}) — taille du nœud ∝ nombre d'offres")
    ax.axis("off")
    save(fig, outdir, "10_louvain_graphe_communautes.png")


def plot_sample_subgraph(G: nx.Graph, labels: np.ndarray, outdir: str, seed: int, n_nodes: int = 360,
                         fname: str = "11_louvain_sous_graphe.png", method: str = "Louvain") -> None:
    """Sous-graphe d'offres (kNN) : on explore autour de quelques offres de grosses communautés."""
    rng = np.random.default_rng(seed)
    big = [c for c, _ in Counter(labels.tolist()).most_common(4)]
    per = n_nodes // len(big)
    nodes = set()
    for c in big:
        start = int(rng.choice(np.where(labels == c)[0]))
        nodes.add(start)
        for _, v in islice(nx.bfs_edges(G, start), per):
            nodes.add(v)
    sub = G.subgraph(nodes)
    pos = nx.spring_layout(sub, seed=seed, iterations=80)
    cols, cmap = colors_for(labels[list(sub.nodes())], top=10)
    fig, ax = plt.subplots(figsize=(10, 8))
    nx.draw_networkx_edges(sub, pos, ax=ax, alpha=0.2, width=0.6)
    nx.draw_networkx_nodes(sub, pos, ax=ax, node_size=28, node_color=cols)
    ax.legend(handles=[Line2D([0], [0], marker="o", ls="", color=col, label=f"communauté {g}")
                       for g, col in cmap.items()], fontsize=8, loc="best")
    ax.set_title(f"Sous-graphe kNN de {sub.number_of_nodes()} offres, coloré par communauté {method}")
    ax.axis("off")
    save(fig, outdir, fname)


def plot_comparison(table: pd.DataFrame, pk_curves: dict, outdir: str, top_k: int) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    sup = [c for c in ("P@5", f"P@{top_k}", "MRR", f"Hit@{top_k}") if c in table.columns]
    table.set_index("methode")[sup].plot.bar(ax=ax[0], rot=20)
    ax[0].set(title="Qualité des recommandations (pseudo-étiquettes)", ylim=(0, 1.05))
    table.set_index("methode")[[f"Diversite@{top_k}", "Couverture"]].plot.bar(ax=ax[1], rot=20, color=["#54A24B", "#B279A2"])
    ax[1].set(title="Diversité et couverture du catalogue")
    table.set_index("methode")["ms_par_requete"].plot.bar(ax=ax[2], rot=20, color="#E45756", logy=True)
    ax[2].set(title="Temps de recommandation (ms / requête, échelle log)")
    for a in ax[:2]:  # légendes sous les graphes : elles ne masquent plus les barres
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=4, fontsize=8, frameon=False)
    save(fig, outdir, "12_comparaison_techniques.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for m, curve in pk_curves.items():
        ax.plot(range(1, len(curve) + 1), curve, "o-", label=m)
    ax.set(title="Précision@k selon k", xlabel="k", ylabel="précision", ylim=(0, 1.05))
    ax.legend()
    save(fig, outdir, "13_precision_selon_k.png")


def plot_agreement(names, nmi, overlap: pd.DataFrame, outdir: str) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    for a, mat, labels_, title in ((ax[0], nmi, names, "NMI entre partitions"),
                                   (ax[1], overlap.values, list(overlap.index), "Chevauchement (Jaccard) des recommandations")):
        im = a.imshow(mat, vmin=0, vmax=1, cmap="viridis")
        a.set_xticks(range(len(labels_)), labels_, rotation=30, ha="right")
        a.set_yticks(range(len(labels_)), labels_)
        for i in range(len(labels_)):
            for j in range(len(labels_)):
                v = mat[i][j]
                a.text(j, i, "—" if np.isnan(v) else f"{v:.2f}", ha="center", va="center",
                       color="white" if (not np.isnan(v) and v < 0.6) else "black", fontsize=9)
        a.set_title(title)
        fig.colorbar(im, ax=a, fraction=0.046)
    save(fig, outdir, "14_accord_entre_techniques.png")


# =============================================================================
# 6. SORTIES TEXTE
# =============================================================================
def write_group_terms(path: str, blocks: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for title, (labels, terms) in blocks.items():
            sizes = np.bincount(labels)
            f.write(f"=== {title} ===\n")
            for g in np.argsort(-sizes)[:25]:
                f.write(f"  groupe {g:>3} | {sizes[g]:>5} offres | " + ", ".join(terms.get(int(g), [])) + "\n")
            f.write("\n")


def write_examples(path: str, F: Features, qdf: pd.DataFrame, recs: dict, n_examples: int = 5, show: int = 5) -> None:
    rng = np.random.default_rng(1)
    pick = rng.choice(len(qdf), size=min(n_examples, len(qdf)), replace=False)
    with open(path, "w", encoding="utf-8") as f:
        for p in pick:
            f.write("#" * 100 + "\n")
            f.write("OFFRE REQUÊTE : " + qdf["raw"].iloc[p].replace("\n", " ")[:220] + "\n")
            for m, r in recs.items():
                f.write(f"\n  -> {m}\n")
                for j in r[p][:show]:
                    f.write("     • " + F.df["raw"].iloc[j].replace("\n", " ")[:160] + "\n")
            f.write("\n")


# =============================================================================
# 7. PROGRAMME PRINCIPAL
# =============================================================================
# =============================================================================
# 4. MODULE « ENTREPRISE » : l'entreprise cherche des candidats compétents
# =============================================================================
# Profils ILLUSTRATIFS écrits à la main : ce ne sont PAS des données du dataset (qui ne contient aucun candidat)
# ni des données générées. Ils montrent seulement le fonctionnement du module ; --profil / --profils-fichier
# permettent de fournir les vôtres.
DEMO_PROFILS = [
    "Registered nurse with five years of hospital experience in patient care and emergency nursing",
    "Python developer with experience in software engineering, SQL databases and cloud deployment",
    "Accountant skilled in financial reporting, tax preparation, auditing and Excel",
    "Sales manager with experience in customer relations, marketing and business development",
    "Truck driver with commercial license, delivery and logistics experience",
]
DEMO_FAMILLES = ["sante", "tech", "finance_admin", "logistique"]
SEUIL_ADEQUATION = 0.15  # en dessous, aucun profil n'est considéré comme réellement adéquat  # familles des offres de démonstration


def texte_vers_requete(texte: str, ctx: dict):
    """Même chaîne que pour une offre de test (nettoyage, TF-IDF, LSA, LDA, voisins kNN) pour un texte libre."""
    df = pd.DataFrame({"raw": [texte], "clean": [clean_tweet(texte, ctx["strip_loc"])]})
    Qt = transform_queries(ctx["F"], df)
    if len(Qt) == 0:
        return None  # aucun mot connu du vocabulaire
    th = ctx["lda"].transform(Qt.C)
    Qt.theta = th / th.sum(axis=1, keepdims=True)
    Qt.nn_idx, Qt.nn_w = query_neighbors(Qt.Z, ctx["F"].Z, ctx["knn"])
    return Qt


def mots_cles(Qt, ctx: dict, n: int = 8) -> list:
    row = Qt.X[0].toarray().ravel()
    return [ctx["F"].vocab[i] for i in np.argsort(-row)[:n] if row[i] > 0]


def groupes_de(Qt, ctx: dict):
    """Groupe K-Means (centroïde le plus proche), communauté Louvain (vote des voisins), thème LDA dominant."""
    return (int(ctx["km"].predict(Qt.Z)[0]),
            int(vote_labels(Qt.nn_idx, Qt.nn_w, ctx["louv_labels"])[0]),
            int(Qt.theta[0].argmax()))


def profil_recherche(texte: str, ctx: dict):
    """Côté ENTREPRISE : quel profil l'offre recherche-t-elle ? (compétences dominantes des offres du même groupe)"""
    Qo = texte_vers_requete(texte, ctx)
    if Qo is None:
        return None, ["  (offre sans aucun mot connu du vocabulaire : impossible de la traiter)"]
    g_km, g_lv, th = groupes_de(Qo, ctx)
    fam = weak_labels(Qo.df["clean"], LEXICON)[0] or "non déterminée"
    lignes = [
        f"  Mots-clés de l'offre : {', '.join(mots_cles(Qo, ctx, 10))}",
        f"  Famille de métier estimée (lexique) : {str(fam).replace('_', ' ')}",
        "  PROFIL RECHERCHÉ (compétences et mots-clés dominants des offres du même groupe) :",
        f"    - groupe K-Means {g_km} ({int((ctx['km_labels'] == g_km).sum())} offres) : {', '.join(ctx['km_terms'][g_km])}",
        f"    - communauté Louvain {g_lv} ({int((ctx['louv_labels'] == g_lv).sum())} offres) : {', '.join(ctx['louv_terms'][g_lv])}",
        f"    - thème LDA {th} : {', '.join(ctx['lda_terms'][th])}"]
    return Qo, lignes


def classer_candidats(Qo, profils: list, ctx: dict) -> list:
    """Côté ENTREPRISE : classe des profils candidats par adéquation à l'offre (moyenne des cosinus TF-IDF et LSA)."""
    g_km_o, g_lv_o, _ = groupes_de(Qo, ctx)
    mots_o = mots_cles(Qo, ctx, 12)
    res = []
    for p in profils:
        Qp = texte_vers_requete(p, ctx)
        if Qp is None:
            res.append({"score": -1.0, "profil": p, "ok": False})
            continue
        s_tf = float((Qo.X @ Qp.X.T).toarray()[0, 0])
        s_lsa = float(Qo.Z[0] @ Qp.Z[0])
        g_km_p, g_lv_p, _ = groupes_de(Qp, ctx)
        mots_p = set(mots_cles(Qp, ctx, 40))
        res.append({"score": 0.5 * (s_tf + s_lsa), "tfidf": s_tf, "lsa": s_lsa, "profil": p, "ok": True,
                    "meme_km": g_km_p == g_km_o, "meme_lv": g_lv_p == g_lv_o,
                    "communs": [w for w in mots_o if w in mots_p], "manquants": [w for w in mots_o if w not in mots_p][:6]})
    return sorted(res, key=lambda d: -d["score"])


def lignes_classement(res: list) -> list:
    out = ["  CLASSEMENT DES PROFILS CANDIDATS (score = moyenne des cosinus TF-IDF et LSA) :"]
    if not res or res[0]["score"] < SEUIL_ADEQUATION:
        out.append(f"    ! aucun profil réellement adéquat (meilleur score < {SEUIL_ADEQUATION}) : classement donné à titre indicatif")
    for rang, d in enumerate(res, 1):
        if not d["ok"]:
            out.append(f"    {rang}. profil non exploitable (aucun mot connu) : {d['profil'][:90]}")
            continue
        out.append(f"    {rang}. score {d['score']:.3f} (TF-IDF {d['tfidf']:.3f}, LSA {d['lsa']:.3f}) | même groupe K-Means : "
                   f"{'oui' if d['meme_km'] else 'non'} | même communauté Louvain : {'oui' if d['meme_lv'] else 'non'}")
        out.append(f"       profil : {d['profil'][:110]}")
        out.append(f"       compétences communes : {', '.join(d['communs']) or '—'} | mots-clés de l'offre absents du profil : "
                   f"{', '.join(d['manquants']) or '—'}")
    return out


def offres_pour_profil(profil: str, ctx: dict, k: int = 5) -> list:
    """Côté CANDIDAT : offres recommandées par chacune des quatre techniques pour un profil."""
    Qp = texte_vers_requete(profil, ctx)
    out = [f"PROFIL CANDIDAT : {profil}"]
    if Qp is None:
        return out + ["  (profil sans aucun mot connu du vocabulaire : impossible de le traiter)"]
    g_km, g_lv, th = groupes_de(Qp, ctx)
    fam = weak_labels(Qp.df["clean"], LEXICON)[0] or "non déterminée"
    out.append(f"  Famille estimée : {str(fam).replace('_', ' ')} | groupe K-Means {g_km} | communauté Louvain {g_lv} | thème LDA {th}")
    for r in ctx["recommenders"]:
        out.append(f"  -> {r.name}")
        for j in r.recommend(Qp, k)[0]:
            out.append("     • " + str(ctx["F"].df["raw"].iloc[j]).replace("\n", " ")[:150])
    return out


def module_entreprise(args, ctx: dict, Q_all, wl_q: np.ndarray, path: str) -> None:
    profils = list(args.profil or [])
    if args.profils_fichier:
        with open(args.profils_fichier, encoding="utf-8") as f:
            profils += [ligne.strip() for ligne in f if ligne.strip()]
    demo_p, demo_o = not profils, not args.offre
    if demo_p:
        profils = list(DEMO_PROFILS)
    offres = list(args.offre or [])
    if demo_o:  # offres RÉELLES du jeu de test, une par famille de métier
        rng = np.random.default_rng(args.seed + 1)
        for fam in DEMO_FAMILLES:
            raw = Q_all.df["raw"].astype(str)
            typique = (raw.str.contains("#hiring", case=False) & (raw.str.len() < 120)).to_numpy()
            pool = np.where((wl_q == fam) & typique)[0]  # offres courtes de type « We are #hiring ... »
            if not len(pool):
                pool = np.where(wl_q == fam)[0]
            if len(pool):
                offres.append(str(Q_all.df["raw"].iloc[int(rng.choice(pool))]))
    sortie = ["=" * 100, "MODULE ENTREPRISE : l'entreprise cherche des candidats compétents", "=" * 100]
    if demo_p:
        sortie.append("(profils candidats de démonstration : écrits à la main, ce ne sont pas des données du dataset)")
    if demo_o:
        sortie.append("(offres de démonstration : offres réelles du jeu de test, une par famille de métier)")
    sortie += ["", "A. CÔTÉ ENTREPRISE : profil recherché et classement des candidats", "-" * 100]
    for i, o in enumerate(offres, 1):
        sortie.append(f"OFFRE {i} : {o.replace(chr(10), ' ')[:200]}")
        Qo, lignes = profil_recherche(o, ctx)
        sortie += lignes
        if Qo is not None:
            sortie += lignes_classement(classer_candidats(Qo, profils, ctx))
        sortie.append("")
    sortie += ["B. CÔTÉ CANDIDAT : offres recommandées pour chaque profil", "-" * 100]
    for p in profils:
        sortie += offres_pour_profil(p, ctx) + [""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(sortie) + "\n")
    if demo_o and demo_p:  # démonstration : on n'affiche que la première offre, le reste est dans le fichier
        fin = next((i for i, s in enumerate(sortie) if s.startswith("OFFRE 2")), len(sortie))
        print("\n".join(sortie[:fin]))
        print(f"... (suite dans {path})")
    else:
        print("\n".join(sortie))


def parse_args():
    p = argparse.ArgumentParser(description="TP-II FDMS : recommandation d'offres d'emploi (4 techniques)")
    p.add_argument("--csv", default="Job_Tweets.csv", help="fichier du dataset (défaut : Job_Tweets.csv)")
    p.add_argument("--text-col", default="Text", help="colonne contenant le texte des tweets")
    p.add_argument("--outdir", default="resultats_1234final")
    p.add_argument("--test-size", type=float, default=0.2,
                   help="part du corpus réservée au TEST (défaut 0.2 : 80 %% apprentissage / 20 %% test)")
    p.add_argument("--max-docs", type=int, default=0, help="0 = TOUT le fichier (défaut) ; sinon échantillon")
    p.add_argument("--keep-locations", action="store_true",
                   help="garde les villes dans le texte (par défaut elles sont retirées : voir _strip_location)")
    p.add_argument("--lda-sample", type=int, default=6000, help="taille de l'échantillon pour choisir le nb de thèmes LDA")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lsa-dim", type=int, default=100)
    p.add_argument("--k-min", type=int, default=10)
    p.add_argument("--k-max", type=int, default=60)
    p.add_argument("--k-step", type=int, default=10)
    p.add_argument("--k-clusters", type=int, help="forcer le k de K-Means")
    p.add_argument("--topics-min", type=int, default=10, help="LDA : nombre minimal de thèmes testés")
    p.add_argument("--topics-max", type=int, default=40, help="LDA : nombre maximal de thèmes testés")
    p.add_argument("--topics-step", type=int, default=10)
    p.add_argument("--n-topics", type=int, help="forcer le nombre de thèmes LDA")
    p.add_argument("--knn", type=int, default=10, help="voisins du graphe kNN (Louvain)")
    p.add_argument("--resolution", type=float, default=1.0, help="résolution de Louvain")
    p.add_argument("--top-k", type=int, default=10, help="taille des listes de recommandation")
    p.add_argument("--n-queries", type=int, default=0,
                   help="0 = TOUTES les offres de test étiquetées (défaut) ; sinon sous-échantillon de ce nombre")
    p.add_argument("--offre", action="append", default=[],
                   help="module entreprise : texte d'une offre (option répétable) ; profil recherché + classement des profils")
    p.add_argument("--profil", action="append", default=[],
                   help="module entreprise : texte d'un profil candidat (option répétable)")
    p.add_argument("--profils-fichier", help="fichier texte, un profil candidat par ligne (fourni par vous, hors dataset)")
    p.add_argument("--sans-module", action="store_true", help="ne pas exécuter le module entreprise")
    p.add_argument("--blind-eval", action="store_true",
                   help="retire les mots du lexique des modèles : évalue sans 'tricher' avec les mots-clés")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    t_start = time.perf_counter()
    _T_LAST[0] = t_start

    # ---- chargement : UNIQUEMENT le fichier réel (aucune donnée générée) -----------
    raw_df = load_dataset(args.csv, args.text_col)
    print(f"[données] {len(raw_df)} lignes, colonnes={list(raw_df.columns)} | colonne texte = '{args.text_col}'")
    df = prepare_corpus(raw_df, args.text_col, args.keep_locations, args.max_docs, args.seed)
    del raw_df
    if len(df) < 100:
        raise SystemExit("Corpus trop petit (<100 offres) après nettoyage.")

    # ---- représentations ----------------------------------------------------
    stop = set(ENGLISH_STOP_WORDS) | DOMAIN_STOPWORDS
    if args.blind_eval:
        stop |= {w for terms in LEXICON.values() for t in terms for w in t.split()}
        print("[eval] mode aveugle : les mots du lexique sont retirés du vocabulaire des modèles")
    train_df, test_df = split_train_test(df, args.test_size, args.seed)
    print(f"[découpage] apprentissage (traitement) = {len(train_df)} offres ({100 * (1 - args.test_size):.0f} %) | "
          f"test = {len(test_df)} offres ({100 * args.test_size:.0f} %) | graine = {args.seed}")
    del df
    F = build_features(train_df, stop, args.lsa_dim, args.seed)  # tous les modèles sont appris sur l'apprentissage SEULEMENT
    n = len(F.df)
    Q_all = transform_queries(F, test_df)                          # le test est seulement PROJETÉ (transform)
    Q_all.nn_idx, Q_all.nn_w = query_neighbors(Q_all.Z, F.Z, args.knn)
    print(f"[test] {len(Q_all)} offres de test projetées (TF-IDF, LSA, voisins kNN) avec les modèles de l'apprentissage")
    plot_eda(F, args.outdir)
    tick("découpage, nettoyage, TF-IDF, LSA, projection du test, graphes exploratoires")

    # ---- T1 : TF-IDF cosinus ------------------------------------------------
    t0 = time.perf_counter()
    rec_tfidf = TfidfCosine(F.X)
    fit_time = {METHODS[0]: time.perf_counter() - t0}

    # ---- T2 : K-Means -------------------------------------------------------
    t0 = time.perf_counter()
    k_grid = list(range(args.k_min, args.k_max + 1, args.k_step))
    km, km_sel, km_k = fit_kmeans(F.Z, k_grid, args.k_clusters, args.seed)
    km_labels = km.labels_.astype(int)
    rec_km = KMeansRec(F.Z, km_labels, km)
    fit_time[METHODS[1]] = time.perf_counter() - t0
    plot_kmeans_selection(km_sel, km_k, args.outdir)
    tick("K-Means (choix de k + modèle final)")

    # ---- T3 : LDA -----------------------------------------------------------
    t0 = time.perf_counter()
    topics_grid = list(range(args.topics_min, args.topics_max + 1, args.topics_step))
    lda, lda_sel, lda_k = fit_lda(F.C, topics_grid, args.n_topics, args.seed, args.lda_sample)
    theta = lda.transform(F.C)
    theta = theta / theta.sum(axis=1, keepdims=True)
    lda_labels = theta.argmax(axis=1).astype(int)
    t_q = time.perf_counter()
    Q_all.theta = lda.transform(Q_all.C)                           # thèmes des offres de test : transform seulement
    Q_all.theta = Q_all.theta / Q_all.theta.sum(axis=1, keepdims=True)
    t_lda_q = time.perf_counter() - t_q
    rec_lda = LDARec(theta)
    fit_time[METHODS[2]] = time.perf_counter() - t0
    plot_lda_selection(lda_sel, lda_k, args.outdir)
    plot_lda_topics(lda, F.c_vocab, args.outdir)
    tick("LDA (choix des thèmes sur échantillon + modèle final complet)")

    # ---- T4 : kNN + Louvain + RWR -------------------------------------------
    t0 = time.perf_counter()
    A = build_knn_graph(F.Z, args.knn)
    G = nx.from_scipy_sparse_array(A)
    louv_labels = run_louvain(G, args.resolution, args.seed)
    comms = [set(np.where(louv_labels == c)[0].tolist()) for c in np.unique(louv_labels)]
    louv_q = nx.community.modularity(G, comms, weight="weight")
    print(f"[Louvain] arêtes={G.number_of_edges()} | communautés={len(comms)} | modularité={louv_q:.3f}")
    rec_louv = LouvainRWR(A, louv_labels)
    fit_time[METHODS[3]] = time.perf_counter() - t0
    grid_res = sorted({0.5, 1.0, 1.5, 2.0, args.resolution})
    sweep = louvain_sweep(G, grid_res, args.seed, known={args.resolution: {
        "resolution": args.resolution, "n_communautes": len(comms), "modularite": louv_q}})
    plot_louvain_sweep(sweep, args.resolution, args.outdir)

    # ---- description des groupes -------------------------------------------
    tick("communautés (graphe kNN, détection, graphes)")
    km_terms = top_terms(F.X, F.vocab, km_labels)
    lda_terms = {t: F.c_vocab[np.argsort(lda.components_[t])[::-1][:10]].tolist() for t in range(lda_k)}
    louv_terms = top_terms(F.X, F.vocab, louv_labels)
    write_group_terms(os.path.join(args.outdir, "termes_par_groupe.txt"), {
        f"K-Means (k={km_k})": (km_labels, km_terms),
        f"LDA ({lda_k} thèmes, thème dominant par offre)": (lda_labels, lda_terms),
        f"Louvain ({len(comms)} communautés)": (louv_labels, louv_terms)})

    parts = {"K-Means": km_labels, "LDA": lda_labels, "Louvain": louv_labels}
    plot_projection(F.Z, parts, args.outdir, args.seed)
    plot_group_sizes(parts, args.outdir)
    plot_community_graph(A, louv_labels, louv_terms, args.outdir, args.seed)
    plot_sample_subgraph(G, louv_labels, args.outdir, args.seed)

    # ---- évaluation des recommandations ------------------------------------
    wl = weak_labels(F.df["clean"], LEXICON)         # pseudo-étiquettes du catalogue (apprentissage)
    wl_q = weak_labels(Q_all.df["clean"], LEXICON)   # pseudo-étiquettes des offres de test
    counts = Counter(x for x in wl if x)
    usable = {c: v for c, v in counts.items() if v >= 20}
    has_sup = len(usable) >= 2
    print(f"[eval] pseudo-étiquettes (apprentissage) : {dict(counts)} | non étiquetés={int((wl == '').sum())}")
    print(f"[eval] test : {int((wl_q != '').sum())} offres étiquetées sur {len(Q_all)}")
    if not has_sup:
        print("[eval] pas assez de catégories pour une évaluation supervisée : on garde les métriques non supervisées.")
    rng = np.random.default_rng(args.seed)
    pool = np.where(wl_q != "")[0] if has_sup else np.arange(len(Q_all))
    q_pos = pool if args.n_queries <= 0 else np.sort(rng.choice(pool, size=min(args.n_queries, len(pool)), replace=False))
    Q = Q_all.part(q_pos)         # offres-requêtes = offres du JEU DE TEST ; recommandations = offres de l'APPRENTISSAGE
    q_lab = wl_q[q_pos]
    print(f"[eval] {len(Q)} offres de test servent de requêtes ; catalogue recommandé = {n} offres d'apprentissage")
    K = max(args.top_k, 10)
    recommenders = [rec_tfidf, rec_km, rec_lda, rec_louv]
    recs, q_ms = {}, {}
    for r in recommenders:
        t0 = time.perf_counter()
        recs[r.name] = r.recommend(Q, K)
        q_ms[r.name] = (time.perf_counter() - t0) / len(Q) * 1000.0
        if isinstance(r, LDARec):
            q_ms[r.name] += t_lda_q / len(Q_all) * 1000.0   # inférence LDA des offres de test
    tick("recommandations pour les offres-requêtes")

    pk_curves, rows = {}, []
    qual = {METHODS[0]: {}, METHODS[1]: partition_quality(F.Z, km_labels, args.seed),
            METHODS[2]: partition_quality(F.Z, lda_labels, args.seed),
            METHODS[3]: partition_quality(F.Z, louv_labels, args.seed)}
    for m in METHODS:
        row = {"methode": m, "n_groupes": qual[m].get("n_groupes", np.nan),
               "silhouette": qual[m].get("silhouette", np.nan),
               "davies_bouldin": qual[m].get("davies_bouldin", np.nan),
               "calinski_harabasz": qual[m].get("calinski_harabasz", np.nan)}
        if has_sup:
            pc = precision_curves(recs[m], q_lab, wl)
            pk_curves[m] = pc["p_at"]
            row.update({"P@5": pc["p_at"][4], f"P@{args.top_k}": pc["p_at"][args.top_k - 1],
                        "MRR": pc["mrr"], f"Hit@{args.top_k}": pc["hit"], "part_etiquetee": pc["labeled_share"]})
        row.update({f"Diversite@{args.top_k}": intra_list_diversity(recs[m][:, :args.top_k], F.Z),
                    "Couverture": np.unique(recs[m][:, :args.top_k]).size / n,
                    "ms_par_requete": q_ms[m], "secondes_construction": fit_time[m]})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.loc[table["methode"] == METHODS[3], "modularite"] = louv_q
    table.to_csv(os.path.join(args.outdir, "comparaison_techniques.csv"), index=False)
    if has_sup:
        plot_comparison(table, pk_curves, args.outdir, args.top_k)

    names, nmi, ari = agreement_matrices(parts, wl)
    overlap = jaccard_overlap({m: recs[m][:, :args.top_k] for m in METHODS})
    plot_agreement(names, nmi, overlap, args.outdir)
    pd.DataFrame(nmi, index=names, columns=names).to_csv(os.path.join(args.outdir, "nmi_partitions.csv"))
    pd.DataFrame(ari, index=names, columns=names).to_csv(os.path.join(args.outdir, "ari_partitions.csv"))
    overlap.to_csv(os.path.join(args.outdir, "chevauchement_recommandations.csv"))
    km_sel.to_csv(os.path.join(args.outdir, "kmeans_selection.csv"), index=False)
    lda_sel.to_csv(os.path.join(args.outdir, "lda_selection.csv"), index=False)
    sweep.to_csv(os.path.join(args.outdir, "louvain_selection.csv"), index=False)

    write_examples(os.path.join(args.outdir, "exemples_recommandations.txt"), F, Q.df,
                   {m: recs[m][:, :args.top_k] for m in METHODS})
    out = F.df[["raw", "clean"]].copy()
    out["kmeans"], out["lda_theme"], out["louvain"] = km_labels, lda_labels, louv_labels
    out["pseudo_etiquette"] = wl
    out.to_csv(os.path.join(args.outdir, "affectations.csv"), index=False)  # offres d'APPRENTISSAGE
    tq = Q_all.df[["raw", "clean"]].copy()                                   # offres de TEST
    tq["pseudo_etiquette"] = wl_q
    tq["kmeans_predit"] = km.predict(Q_all.Z)
    tq["lda_theme"] = Q_all.theta.argmax(axis=1)
    tq["requete_evaluee"] = np.isin(np.arange(len(Q_all)), q_pos)
    tq.to_csv(os.path.join(args.outdir, "offres_test.csv"), index=False)

    with open(os.path.join(args.outdir, "parametres.json"), "w", encoding="utf-8") as f:
        json.dump({**vars(args), "n_documents": n, "n_test": len(Q_all), "n_requetes": len(Q),
                   "k_kmeans": km_k, "k_lda": lda_k,
                   "n_communautes_louvain": len(comms), "modularite_louvain": louv_q},
                  f, indent=2, ensure_ascii=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n" + "=" * 100 + "\nCOMPARAISON DES QUATRE TECHNIQUES\n" + "=" * 100)
    print(table.round(3).to_string(index=False))
    if not args.sans_module:
        ctx = {"F": F, "km": km, "lda": lda, "knn": args.knn, "louv_labels": louv_labels, "km_labels": km_labels,
               "km_terms": top_terms(F.X, F.vocab, km_labels, 15), "louv_terms": top_terms(F.X, F.vocab, louv_labels, 15),
               "lda_terms": lda_terms, "recommenders": recommenders, "strip_loc": not args.keep_locations}
        module_entreprise(args, ctx, Q_all, wl_q, os.path.join(args.outdir, "module_entreprise.txt"))
    print(f"\nTerminé en {time.perf_counter() - t_start:.1f} s. Résultats dans : {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    sys.exit(main())
