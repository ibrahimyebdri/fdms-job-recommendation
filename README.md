# Social Job Vacancy Recommendation

This project compares four methods for recommending job vacancies from social media posts:

1. TF-IDF with cosine similarity
2. Latent Semantic Analysis (LSA) with K-Means
3. Latent Dirichlet Allocation (LDA)
4. A k-nearest-neighbor graph with Louvain communities and random-walk ranking

The analysis uses `t.csv` as its input dataset and writes plots, tables, and text reports to `resultats_1234final/`.

## Requirements

- Python 3.10 or newer
- Packages listed in `requirements.txt`

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python 1234final.py --csv t.csv --outdir resultats_1234final
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`.

The accompanying report is `rapport1234final.pdf`.
