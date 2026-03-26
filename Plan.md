# 🎵 Music Genre Classification — Project Plan

## Project Tree

```
music-genre-classification/
│
├── README.md                        # Description du projet, comment le lancer
├── plan.md                          # Ce fichier
│
├── data/
│   ├── raw/                         # Données brutes téléchargées (CSV, audio)
│   └── processed/                   # Données nettoyées, prêtes à l'emploi
│
├── notebooks/
│   ├── 01_exploration.ipynb         # Phase 1 : Explorer et comprendre les données
│   ├── 02_preprocessing.ipynb       # Phase 2 : Nettoyage, encodage, standardisation
│   ├── 03_baseline_models.ipynb     # Phase 3 : Premiers modèles (SVM, kNN, NB)
│   ├── 04_hyperparameters.ipynb     # Phase 4 : Optimisation des hyperparamètres
│   ├── 05_advanced_models.ipynb     # Phase 5 : Random Forest, Gradient Boosting
│   ├── 06_model_comparison.ipynb    # Phase 6 : Comparaison finale, analyse critique
│   └── 07_bonus_audio.ipynb         # Bonus  : Extraction de features audio (librosa)
│
├── src/
│   ├── preprocessing.py             # Fonctions de nettoyage et encodage
│   ├── models.py                    # Fonctions d'entraînement et évaluation
│   ├── visualization.py             # Fonctions d'affichage (confusion matrix, etc.)
│   └── utils.py                     # Fonctions utilitaires
│
├── figures/                         # Figures sauvegardées (PNG, PDF)
│
└── requirements.txt                 # Dépendances Python
```

---

## Phase 1 — Exploration des données (notebook 01)

**Objectif :** Comprendre ce qu'on a avant de coder quoi que ce soit.

**Étapes :**
1. Télécharger le dataset GTZAN depuis Kaggle
   - Chercher "GTZAN dataset music genre classification" sur kaggle.com
   - Tu trouveras un fichier CSV avec des features pré-extraites (~60 colonnes)
   - Colonnes typiques : tempo, chroma, MFCC (1 à 20), spectral centroid, rolloff, etc.

2. Charger les données avec pandas, afficher `.head()`, `.describe()`, `.info()`

3. Répondre à ces questions (comme dans le TD9 de ton cours) :
   - Combien d'exemples ? Combien de classes ? Sont-elles équilibrées ?
   - Quels types de features ? (numériques continues, catégorielles ?)
   - Y a-t-il des valeurs manquantes ? Des doublons ?
   - Y a-t-il une colonne à supprimer ? (filename par ex.)

4. Visualiser :
   - Distribution de chaque genre (bar plot)
   - Histogrammes de quelques features par genre (tempo, spectral_centroid...)
   - Matrice de corrélation entre features (`sns.heatmap`)
   - PCA 2D colorée par genre — tes données forment-elles des clusters ?

**Où chercher :**
- `pandas` : `.value_counts()`, `.corr()`, `.isnull().sum()`
- `matplotlib` / `seaborn` : `sns.countplot`, `sns.heatmap`, `plt.scatter`
- `sklearn.decomposition.PCA` — tu connais déjà !

---

## Phase 2 — Prétraitement (notebook 02)

**Objectif :** Préparer les données pour l'entraînement.

**Étapes :**
1. Supprimer les colonnes inutiles (filename, length si constante...)

2. Séparer X (features) et y (labels = genre)

3. Encoder les labels :
   - `sklearn.preprocessing.LabelEncoder` pour transformer "rock" → 0, "jazz" → 1...
   - Ou bien one-hot si nécessaire (mais pour y en classification, LabelEncoder suffit)

4. Train / Validation / Test split :
   - `sklearn.model_selection.train_test_split`
   - Suggestion : 60% train, 20% val, 20% test
   - Penser à `stratify=y` pour garder l'équilibre des classes

5. Standardisation :
   - `sklearn.preprocessing.StandardScaler`
   - ⚠️ `.fit()` uniquement sur le train set ! `.transform()` sur val et test
   - Tu sais pourquoi (cf. TD7 de ton cours, l'erreur de pré-traitement)

6. Optionnel — PCA comme preprocessing :
   - Tester avec et sans PCA, comparer plus tard
   - Si tu le fais : PCA fitted sur train uniquement

**Où chercher :**
- Doc sklearn : `StandardScaler`, `train_test_split`, `LabelEncoder`
- Ton poly de cours, section 17.1 (Standardisation) et TD7.1 (l'erreur classique)

---

## Phase 3 — Modèles de base (notebook 03)

**Objectif :** Avoir des premiers résultats avec des modèles que tu connais.

**Modèles à essayer :**

| Modèle | Classe sklearn | Ce que tu sais déjà |
|--------|---------------|---------------------|
| SVM linéaire | `sklearn.svm.SVC(kernel='linear')` | Vu en cours + TD |
| SVM RBF | `sklearn.svm.SVC(kernel='rbf')` | Vu en bonus SVM |
| k-NN | `sklearn.neighbors.KNeighborsClassifier` | Mentionné en TD6 |
| Naive Bayes Gaussien | `sklearn.naive_bayes.GaussianNB` | Vu en TD10 |
| Arbre de décision | `sklearn.tree.DecisionTreeClassifier` | Vu en CM9 |

**Étapes :**
1. Pour chaque modèle :
   - Entraîner avec les paramètres par défaut
   - Mesurer accuracy sur train ET validation
   - Afficher la matrice de confusion (`sklearn.metrics.confusion_matrix`)
   - Afficher le classification report (`sklearn.metrics.classification_report`)

2. Comparer les scores dans un petit tableau récapitulatif

3. Analyser :
   - Quel modèle est le meilleur en baseline ?
   - Y a-t-il de l'overfitting ? (écart train/val)
   - Quels genres sont les plus confondus ?

**Où chercher :**
- Doc sklearn de chaque modèle (lire les paramètres disponibles)
- `sklearn.metrics` : `confusion_matrix`, `classification_report`, `ConfusionMatrixDisplay`
- Ton poly, section 16 (Overfitting) et TD7.2 (analyse de courbes)

---

## Phase 4 — Optimisation des hyperparamètres (notebook 04)

**Objectif :** Trouver les meilleurs réglages pour tes modèles.

**Étapes :**
1. Choisir 2-3 modèles prometteurs de la Phase 3

2. Pour chacun, définir une grille d'hyperparamètres :
   - SVM : `C` (ex: [0.01, 0.1, 1, 10, 100]), `kernel`, `gamma`
   - k-NN : `n_neighbors` (ex: [1, 3, 5, 7, 11, 15, 21])
   - Arbre : `max_depth` (ex: [3, 5, 10, 20, None])

3. Deux approches possibles :
   - **À la main** (comme dans ton TD6) : boucle for, stocker les scores, tracer
   - **Avec GridSearchCV** : `sklearn.model_selection.GridSearchCV`
   - Suggestion : fais-le d'abord à la main pour 1 modèle, puis découvre GridSearchCV

4. Visualiser :
   - Score en fonction de l'hyperparamètre (comme tes figures du TD7)
   - Si 2 hyperparamètres : heatmap (comme ton TD6.2)

5. Cross-validation :
   - Chercher `sklearn.model_selection.cross_val_score`
   - Comprendre pourquoi c'est mieux qu'un simple train/val split

**Où chercher :**
- Doc sklearn : `GridSearchCV`, `cross_val_score`
- Ton TD6 (optimisation double nComp et C) — même logique ici
- Ton TD7 (analyse de courbes d'apprentissage)

---

## Phase 5 — Modèles avancés (notebook 05)

**Objectif :** Découvrir des algorithmes que tu n'as pas vus en cours.

**Nouveaux modèles :**

| Modèle | Classe sklearn | Idée clé |
|--------|---------------|----------|
| Random Forest | `sklearn.ensemble.RandomForestClassifier` | Plein d'arbres qui votent ensemble |
| Gradient Boosting | `sklearn.ensemble.GradientBoostingClassifier` | Des arbres qui corrigent les erreurs des précédents |
| XGBoost (optionnel) | `xgboost.XGBClassifier` | Version optimisée du Gradient Boosting |

**Étapes :**
1. Lire la doc sklearn de `RandomForestClassifier` — comprendre :
   - C'est un ensemble d'arbres de décision (tu connais les arbres, cf CM9)
   - Chaque arbre voit un sous-ensemble aléatoire des données ET des features
   - La prédiction = vote majoritaire des arbres
   - Hyperparamètres clés : `n_estimators`, `max_depth`, `max_features`

2. Entraîner un Random Forest, comparer avec tes baselines

3. Lire la doc de `GradientBoostingClassifier` — comprendre :
   - Les arbres sont entraînés séquentiellement
   - Chaque nouvel arbre essaie de corriger les erreurs du précédent
   - Hyperparamètres clés : `n_estimators`, `learning_rate`, `max_depth`

4. Feature importance :
   - `model.feature_importances_` (disponible pour forests et boosting)
   - Afficher un barplot des features les plus importantes
   - Quelles features audio comptent le plus ? Est-ce surprenant ?

5. Optimiser les hyperparamètres comme en Phase 4

**Où chercher :**
- Doc sklearn : sections "Ensemble methods"
- Livre d'Aurélien Géron (cité dans ta biblio) : chapitre sur les méthodes d'ensemble
- Pour comprendre l'intuition : chercher "random forest explained simply"

---

## Phase 6 — Comparaison finale et analyse (notebook 06)

**Objectif :** Conclure proprement, comme un vrai rapport de ML.

**Étapes :**
1. Tableau récapitulatif de TOUS les modèles testés :
   - Accuracy train / val / test
   - Meilleurs hyperparamètres
   - Temps d'entraînement (optionnel mais intéressant)

2. Prendre le meilleur modèle, l'évaluer sur le TEST SET (une seule fois !)
   - C'est la méthodologie propre : le test set ne sert qu'à la toute fin

3. Matrice de confusion finale détaillée :
   - Quels genres se confondent ? (rock/country ? classical/jazz ?)
   - Est-ce que ça fait sens musicalement ?

4. Learning curves :
   - `sklearn.model_selection.learning_curve`
   - Tracer score vs taille du training set (comme la Figure 3 de ton TD7)
   - Le modèle bénéficierait-il de plus de données ?

5. Rédiger une conclusion :
   - Quel modèle, quels hyperparamètres, quelle performance
   - Ce qui a bien marché, ce qui n'a pas marché
   - Ce que tu ferais avec plus de temps (deep learning, plus de données, etc.)

**Où chercher :**
- `sklearn.model_selection.learning_curve`
- Ton TD7 en entier — c'est exactement les compétences d'analyse que tu appliques ici

---

## Bonus — Extraction de features audio (notebook 07)

**Objectif :** Aller au-delà du CSV et toucher aux données brutes.

**Prérequis :** `pip install librosa`

**Étapes :**
1. Charger un fichier audio avec librosa :
   ```python
   import librosa
   y, sr = librosa.load("path/to/audio.wav", duration=30)
   ```

2. Extraire des features toi-même :
   - `librosa.feature.mfcc(y=y, sr=sr)` — les MFCCs
   - `librosa.feature.chroma_stft(y=y, sr=sr)` — les features chromatiques
   - `librosa.feature.spectral_centroid(y=y, sr=sr)`
   - Prendre la moyenne et l'écart-type de chaque feature sur le morceau

3. Visualiser un spectrogramme :
   ```python
   import librosa.display
   S = librosa.feature.melspectrogram(y=y, sr=sr)
   librosa.display.specshow(librosa.power_to_db(S), sr=sr)
   ```

4. Comparer tes features extraites à celles du CSV — sont-elles similaires ?

5. (Très ambitieux) Entraîner un CNN sur les spectrogrammes
   - Cela nécessite PyTorch ou TensorFlow
   - C'est un projet en soi — à garder pour plus tard

**Où chercher :**
- Documentation librosa : https://librosa.org/doc/latest/
- Chercher "audio feature extraction python librosa tutorial"

---

## Conseils pratiques

### Ordre de travail
- Fais les phases **dans l'ordre** — ne saute pas à la phase 5 sans avoir fait la 3
- Chaque notebook doit être **autonome** et **exécutable** de bout en bout
- Factorise ton code dans `src/` quand tu remarques que tu copies-colles

### Bonnes habitudes
- **Git** : fais un `git init` dès le début, commite régulièrement
- **Commentaires** : écris en français ou anglais, mais explique tes choix
- **Reproductibilité** : utilise `random_state=42` partout pour des résultats reproductibles
- **Ne triche pas** : ne regarde les notebooks Kaggle qu'APRÈS avoir essayé toi-même

### Durée estimée
| Phase | Durée estimée |
|-------|--------------|
| Phase 1 — Exploration | 2-3h |
| Phase 2 — Preprocessing | 2h |
| Phase 3 — Baselines | 3-4h |
| Phase 4 — Hyperparamètres | 3-4h |
| Phase 5 — Modèles avancés | 4-5h |
| Phase 6 — Analyse finale | 2-3h |
| Bonus — Audio | 4-6h |
| **Total (sans bonus)** | **~16-20h** |

### Checklist de compétences que tu vas acquérir
- [ ] Travailler sur un dataset réel de A à Z
- [ ] Feature importance et sélection
- [ ] Cross-validation
- [ ] GridSearchCV
- [ ] Random Forest et Gradient Boosting
- [ ] Analyse critique de résultats (confusion matrix, learning curves)
- [ ] (Bonus) Extraction de features depuis des données brutes

---

Bon courage et amuse-toi bien ! 🎶