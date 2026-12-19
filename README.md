# Assistant Regard 360 : un RAG d'analyse territoriale

Projet de session, cours d'IA générative (UQAC, automne 2026).

ÉCOBES – Recherche et transfert (Cégep de Jonquière) diffuse sur la plateforme
[Regard 360](https://regard360.shinyapps.io/plateforme/) des indicateurs
territoriaux et des documents vulgarisés. Les usagers ont pourtant du mal à
repérer l'information pertinente et à en faire la synthèse. Cet assistant
conversationnel répond à leurs questions sur un territoire en interrogeant,
dans l'ordre :

1. **la plateforme Regard 360 en ligne** elle-même (178 indicateurs dans
   12 thèmes), pilotée automatiquement pour lire les valeurs exactes ;
2. **les bases locales** : 4 bases tabulaires Regard 360 (CSV) et
   **18 rapports PDF** sur le logement, la pauvreté et la santé, retrouvés par
   recherche sémantique ;
3. **le web**, en dernier recours.

Les réponses sont rédigées par un modèle local **Ollama**, au choix de
l'usager, qui peut aussi **ajouter un nouveau modèle** directement depuis
l'interface. Chaque réponse cite ses sources : plateforme et thème, document et
page, ou adresse web.

---

## Sommaire

1. [Architecture](#1-architecture)
2. [Arborescence](#2-arborescence)
3. [Installation](#3-installation)
4. [Utilisation](#4-utilisation)
5. [Configuration (.env)](#5-configuration-env)
6. [Les données](#6-les-données)
7. [Référence du code](#7-référence-du-code)
8. [Tests](#8-tests)
9. [Choix techniques et limites](#9-choix-techniques-et-limites)

---

## 1. Architecture

```text
 INDEXATION (une fois) : python -m src.indexation
   data/pdf/*.pdf  ──► chargement_pdf ──► decoupage ──► embeddings ──► Chroma « documents »
   data/tabulaire  ──► fiches des 48 indicateurs locaux ──► embeddings ──► Chroma « indicateurs »
   plateforme Shiny ──► catalogue (thème, indicateur) ──► embeddings ──► Chroma « shiny »

 À CHAQUE QUESTION : une cascade
   Question ──► embeddings + analyse (territoires, années, sexe, question chiffrée ?)
      │
      ├─ 1. Plateforme Regard 360 en ligne (si question chiffrée)
      │      meilleur indicateur du catalogue ──► Chromium invisible règle Thème / Indicateur /
      │      Territoire ──► lit le tableau et la définition            ──► trouvé ? on garde
      ├─ 2. Bases locales
      │      CSV (seulement si la plateforme n'a rien donné) + extraits PDF (toujours)
      └─ 3. Recherche web DuckDuckGo (si ni données ni extrait PDF pertinent)
      │
      ▼
   prompts (consigne + contexte + historique) ──► Ollama (modèle choisi) ──► app.py (Streamlit)
```

Trois idées structurent le moteur :

1. **Les chiffres ne passent pas par la recherche vectorielle.** Les lignes
   des CSV se ressemblent presque toutes (« Région X, année Y… ») et la
   recherche sémantique ne sait pas distinguer 2016 de 2021 ou Laval de
   Lévis. On vectorise donc seulement la *fiche* de chaque indicateur (48
   fiches) pour savoir **quoi** chercher. On repère ensuite **où** et
   **quand** dans la question (territoires, années, sexe) et pandas lit les
   valeurs exactes. Le modèle reçoit un tableau propre et n'a rien à deviner.
2. **La plateforme d'abord.** La plateforme Regard 360 en ligne contient bien
   plus d'indicateurs que les CSV (12 thèmes, dont Logement, Diversité
   culturelle, parcours scolaires). Elle n'a pas d'API : le module
   `shiny_regard360.py` la pilote comme un usager, dans un navigateur
   invisible (voir la section 6).
3. **Tout passe par Ollama par défaut.** La vectorisation utilise le modèle
   local `bge-m3` (multilingue, très bon en français), sans quota. Une API
   gratuite en ligne (Gemini) ou Mistral reste possible en changeant une
   ligne du `.env`. La rédaction des réponses passe entièrement par
   **Ollama**, avec le modèle que l'usager choisit. L'indexation ne vectorise
   plus les lignes des CSV (environ 5 000 caractères chacune avec leurs
   en-têtes), seulement les PDF et 48 fiches courtes : c'est ce qui la rend
   rapide.

---

## 2. Arborescence

```text
projet-fin-individuel/
├── app.py                        # Interface de discussion Streamlit (point d'entrée)
├── .streamlit/config.toml        # Thème de l'interface (beige, vert, sarcelle)
├── assets/                       # logo.svg et style.css (bannière, messages, questions d'exemple)
├── moteur.py                     # Moteur RAG : récupération + génération via Ollama
│
├── src/                          # Code réutilisable (préparation, indexation, recherche)
│   ├── __init__.py
│   ├── config.py                 # Chemins et paramètres, lus depuis .env
│   ├── modeles.py                # Structures de données (Fragment, Extrait, Indicateur, Contexte…)
│   ├── chargement_pdf.py         # Extraction et nettoyage du texte des PDF
│   ├── decoupage.py              # Découpage récursif en fragments avec chevauchement
│   ├── chargement_tabulaire.py   # Lecture des CSV Regard 360 et des fiches d'indicateurs
│   ├── embeddings.py             # Fournisseurs d'embeddings (Ollama, Gemini, Mistral)
│   ├── base_vectorielle.py       # Accès à ChromaDB (création, ajout, recherche)
│   ├── recherche_tabulaire.py    # Détection territoire/année/sexe et extraction des valeurs
│   ├── prompts.py                # Consigne système et mise en forme du contexte
│   ├── ollama_client.py          # Client HTTP Ollama (liste, ajout de modèles, discussion)
│   ├── shiny_regard360.py        # Pilotage de la plateforme Shiny Regard 360 (Playwright)
│   ├── regard360.js              # Fonctions JavaScript injectées dans la page Shiny
│   ├── recherche_web.py          # Recherche web DuckDuckGo (dernier recours)
│   └── indexation.py             # Script d'indexation : python -m src.indexation
│
├── notebooks/
│   └── rag.ipynb                 # Exploration des données et démonstration du moteur
│
├── tests/                        # Tests automatisés (pytest, sans réseau)
│   ├── conftest.py               # Données factices et embedding factice
│   ├── test_decoupage.py
│   ├── test_chargement_tabulaire.py
│   ├── test_recherche_tabulaire.py
│   ├── test_moteur.py            # Bout en bout : indexation, question, cascade
│   ├── test_ollama_client.py     # Ajout d'un modèle (téléchargement Ollama simulé)
│   ├── test_shiny_client.py      # Client Playwright sur une fausse page Shiny
│   └── donnees/faux_shiny.html   # Fausse page Shiny pour ce test
│
├── data/
│   ├── pdf/                      # 18 rapports (INSPQ, OQI, FRAPRU, Goyer, Simard…)
│   └── tabulaire/                # Bases Regard 360 : Bd_demo, Bd_famille, Bd_revenu,
│                                 #   Bd_revenu_rang_ra (CSV + JSONL)
│
├── docs/
│   ├── definition_projet.txt     # Énoncé du projet
│   └── presentation/             # Présentation du concept (.pptx) et diagrammes d'architecture
│
├── stockage/                     # (généré, non versionné)
│   ├── chroma/                   # Index vectoriel persistant
│   └── catalogue_regard360.json  # Liste des indicateurs de la plateforme (cache)
│
├── lancer_app.bat                # Lancement en double-clic (Windows)
├── .env.example                  # Modèle de configuration à copier en .env
├── .env                          # (à créer, non versionné) clés d'API
├── .gitignore
├── pyproject.toml                # Métadonnées du projet et configuration de pytest
├── requirements.txt              # Dépendances Python
└── README.md
```

---

## 3. Installation

Prérequis : **Python 3.11 ou plus** et **[Ollama](https://ollama.com/download)**.

```powershell
# 1. Environnement virtuel (évite les conflits avec Anaconda)
cd C:\Users\fotsi\Documents\uqac\Automne-26\IA-generative\projet-fin-individuel
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m playwright install chromium   # navigateur invisible pour la plateforme (une fois, ~150 Mo)

# 2. Configuration
copy .env.example .env

# 3. Modèles Ollama : un pour les embeddings, au moins un pour discuter
ollama pull bge-m3             # embeddings (environ 1,2 Go)
ollama pull llama3.2:3b        # discussion, léger, fonctionne sur un portable
# autres choix de discussion : qwen2.5:7b, mistral:7b, gemma3:4b…
# (ils peuvent aussi être ajoutés plus tard depuis l'interface : « Ajouter un modèle »)
```

> **Chromium oublié ?** Sans l'étape `python -m playwright install chromium`, la
> plateforme Regard 360 est simplement ignorée : l'assistant répond avec les
> bases locales et le web, et le panneau des étapes affiche « Plateforme
> Regard 360 : indisponible (Chromium n'est pas installé…) ». Lancer la commande
> dans le `.venv` activé, puis relancer l'application. Pour se passer de la
> plateforme, mettre `SHINY_ACTIF=false` dans `.env`.

**Fournisseurs d'embeddings** (variable `EMBEDDING_FOURNISSEUR` dans `.env`)

| Valeur | Modèle | Coût / limites | Remarque |
|---|---|---|---|
| `ollama` (défaut) | `bge-m3` (1024 dim.) | Gratuit, local, sans quota | Très bon en français. Plus rapide mais un peu moins précis : `embeddinggemma`. |
| `gemini` | `gemini-embedding-001` (768 dim.) | Offre gratuite, quota quotidien limité | Clé : <https://aistudio.google.com/apikey> |
| `mistral` | `mistral-embed` (1024 dim.) | Nécessite d'activer un plan sur console.mistral.ai | Clé : <https://console.mistral.ai> |

---

## 4. Utilisation

```powershell
.venv\Scripts\activate

# 1. Construire l'index (une seule fois ; quelques minutes, plus long sans carte graphique)
#    Ollama doit tourner (application Ollama ouverte ou `ollama serve`)
python -m src.indexation
#    --reinitialiser     repart de zéro
#    --seulement pdf | tabulaire | shiny
#    --rafraichir-catalogue   relit la liste des indicateurs sur la plateforme
#    (le catalogue de la plateforme est lu une fois, environ 1 minute)

# 2. Lancer l'interface (ou double-cliquer sur lancer_app.bat)
streamlit run app.py

# 3. (facultatif) Tests
pytest
```

**Sous Windows, plus simple :** double-cliquer sur `lancer_app.bat` à la racine
du projet. Il active le `.venv`, démarre Ollama s'il ne répond pas, puis lance
Streamlit, qui ouvre le navigateur. Pour un raccourci sur le bureau : clic
droit sur `lancer_app.bat`, puis « Envoyer vers » et « Bureau (créer un raccourci) ».

Dans la barre latérale de l'interface, on choisit le **modèle Ollama**, la
**température** et le **nombre d'extraits** de documents.

**Ajouter un modèle.** Dans « Réglages avancés » (barre latérale), la partie
« Ajouter un modèle » permet d'en installer un nouveau sans ouvrir de terminal : on saisit
son nom tel qu'il figure sur <https://ollama.com/library> (par exemple
`llama3.1:8b`, `mistral`, `qwen2.5:7b`), puis « Télécharger et utiliser ».
L'application demande à Ollama de le télécharger (`POST /api/pull`,
l'équivalent de `ollama pull`), affiche l'avancement, puis sélectionne le
modèle ; il reste installé pour les prochains lancements. Un nom mal formé,
un modèle introuvable ou un modèle d'embedding (`bge-m3`, `*embed*`…) donnent
un message clair ; un modèle déjà installé est simplement sélectionné. Si
aucun modèle n'est installé, « Réglages avancés » s'ouvre de lui-même. Le téléchargement
pèse souvent plusieurs Go : garder la page ouverte jusqu'à la fin.

Sous chaque réponse, trois volets montrent la **démarche suivie** (quelle étape de la
cascade a fourni l'information), les **tableaux de données** et les
**extraits** (PDF ou web) utilisés.

**Conversations.** Elles sont enregistrées sur le poste, dans
`stockage/conversations/` (un fichier JSON par conversation). La barre
latérale permet d'en créer une nouvelle, d'en rouvrir une pour la continuer
et, via le menu ⋮ de chaque conversation, de la renommer, de l'archiver
(elle passe dans « Archives », d'où on peut la désarchiver) ou de la supprimer
(après confirmation).

**Ergonomie (heuristiques de Nielsen).** Pendant la recherche, chaque étape
s'affiche en direct (plateforme, CSV, PDF, web, Self-Refine). Le bouton
« Arrêter » interrompt la recherche ou la rédaction (le début de réponse est
gardé). « Modifier » sous la dernière question permet de la corriger et de la
renvoyer. Après un archivage ou une suppression, un bouton « Annuler » apparaît
dans la barre latérale (les conversations supprimées restent 7 jours dans
`stockage/conversations/corbeille/`). Si Ollama ne répond pas, la saisie est
bloquée et un message explique quoi faire ; les questions d'exemple déjà en
cache restent utilisables. Température, nombre d'extraits et ajout d'un modèle sont rangés dans
« Réglages avancés ». L'usager choisit son modèle ou en ajoute un nouveau sans quitter
l'application (flexibilité), et un nom mal saisi est refusé avant tout
téléchargement (prévention des erreurs).

**Cache des réponses.** Les questions d'exemple sont dans la bannière du haut,
qui reste visible au défilement. Au démarrage, leurs réponses sont préparées en arrière-plan ; un éclair ⚡ signale celles
qui sont prêtes. Une question identique (casse, accents et ponctuation
ignorés) ou très proche, **avec les mêmes territoires et années**, est alors
servie immédiatement depuis `stockage/cache_reponses.json`, sans nouvelle
recherche. Le bouton « Relancer la recherche » sous une réponse tirée du cache
force une recherche complète ; « Vider le cache » (barre latérale) repart de
zéro. Réglages : variables `CACHE_*` du `.env`.

Exemples de questions :

- « Quel est le taux de chômage au Saguenay–Lac-Saint-Jean en 2021, comparé au Québec ? »
- « Quelle région a la plus forte proportion de familles monoparentales ? »
- « Comment le logement inadéquat affecte-t-il la santé des enfants ? »
- « Âge moyen des femmes à Laval en 2016 et 2021 »
- « Quel est le revenu moyen après impôt d'une famille économique au Bas-Saint-Laurent en 2016 ? » (attendu : 68 700 $)
- « Valeur moyenne des logements dans la MRC de Rimouski-Neigette » (thème Logement, absent des CSV : seule la plateforme y répond)
- « Quels sont les principaux enjeux vécus par les populations aînées en matière de logement ? » (question qualitative : PDF)

L'indexation peut être **interrompue** (Ctrl+C, quota épuisé, coupure
réseau) et **relancée** avec la même commande : les fragments déjà indexés
sont reconnus à leur identifiant et ignorés, quel que soit le fournisseur.

Depuis Python ou le notebook :

```python
from moteur import MoteurRAG
moteur = MoteurRAG()
reponse, contexte = moteur.poser_question("Taux de faible revenu à Montréal ?", modele="llama3.2:3b")
print(contexte.etapes)   # démarche suivie par la cascade
```

---

## 5. Configuration (.env)

| Variable | Défaut | Rôle |
|---|---|---|
| `EMBEDDING_FOURNISSEUR` | `ollama` | `ollama`, `gemini` ou `mistral` |
| `OLLAMA_EMBED_MODELE` | `bge-m3` | Modèle d'embedding Ollama |
| `MISTRAL_API_KEY` | | Clé Mistral |
| `MISTRAL_EMBED_MODELE` | `mistral-embed` | Modèle d'embedding Mistral |
| `GEMINI_API_KEY` | | Clé Gemini |
| `GEMINI_EMBED_MODELE` | `gemini-embedding-001` | Modèle d'embedding Gemini |
| `GEMINI_EMBED_DIMENSION` | `768` | Taille des vecteurs Gemini |
| `EMBEDDING_PAUSE_S` | `1.1` | Pause minimale entre deux appels aux API en ligne (ignorée pour Ollama) |
| `OLLAMA_URL` | `http://localhost:11434` | Adresse du serveur Ollama (embeddings et discussion) |
| `OLLAMA_MODELE_DEFAUT` | | Modèle présélectionné dans l'interface |
| `OLLAMA_TEMPERATURE` | `0.2` | Température par défaut |
| `OLLAMA_DELAI_S` | `300` | Délai maximal d'une génération |
| `CHROMA_DOSSIER` | `stockage/chroma` | Emplacement de l'index |
| `K_DOCUMENTS` | `6` | Nombre d'extraits de PDF envoyés au modèle |
| `K_INDICATEURS` | `3` | Nombre d'indicateurs candidats |
| `SEUIL_INDICATEUR` | `0.30` | Distance cosinus maximale pour inclure un indicateur quand la question ne nomme aucun territoire |
| `SHINY_ACTIF` | `true` | Interroger la plateforme Regard 360 en premier |
| `SHINY_URL` | `https://regard360.shinyapps.io/plateforme/` | Adresse de la plateforme |
| `SHINY_VISIBLE` | `false` | `true` affiche la fenêtre du navigateur piloté |
| `SHINY_DELAI_S` | `45` | Délai maximal d'une réponse de la plateforme |
| `SHINY_SCORE_MIN` | `0.55` | Score minimal (similarité + 0,5 × mots communs) pour accepter un indicateur de la plateforme |
| `RECHERCHE_WEB` | `true` | Recherche web en dernier recours |
| `K_WEB` | `5` | Nombre de résultats web |
| `SEUIL_DOCUMENT` | `0.55` | Distance cosinus au-delà de laquelle un extrait PDF est jugé hors sujet |

Changer de fournisseur d'embeddings crée de **nouvelles collections**
(`documents_gemini`, etc.) : les vecteurs de modèles différents ne sont
jamais mélangés. Il faut alors relancer `python -m src.indexation`.

---

## 6. Les données

### Plateforme Regard 360 en ligne (rétro-ingénierie)

<https://regard360.shinyapps.io/plateforme/> est une application **Shiny** (R).
Elle n'a pas d'API : le navigateur et le serveur échangent par websocket. On
pilote donc la vraie page dans un Chromium invisible (Playwright), avec les
éléments de l'onglet « Bibliothèque » :

| Élément | Rôle |
|---|---|
| `#theme` (menu selectize) | 12 thèmes : Démographie, Familles et ménages, Diversité culturelle, Emploi, occupation et revenu, Logement, Culture, Vitalité du territoire, Petite enfance, Parcours primaire, secondaire et collégial, Scolarité des adultes |
| `#ind` | Indicateurs du thème (liste renvoyée par le serveur après le choix du thème) |
| `#ra` | Territoire : Ensemble du Québec ou une des 17 régions administratives |
| `#table_ra` (DataTable côté serveur) | Tableau Territoire × années : la région et ses MRC, ou toutes les régions pour « Ensemble du Québec » |
| `#definition` | Définition de l'indicateur |

`src/regard360.js` règle un menu (`selectize.setValue`) puis attend que le
serveur ait fini de répondre : au moins un événement `shiny:idle`, puis
0,5 s sans activité. Il lit ensuite toutes les lignes du tableau
(`DataTable().page.len(-1)`). Une MRC est interrogée par sa région
administrative, dont le tableau contient les MRC. Exemple vérifié : Emploi,
occupation et revenu › « Revenu moyen après impôt – Familles ($) » ›
Bas-Saint-Laurent donne 68 700 $ en 2016.

Si la plateforme change de structure, il faut adapter `regard360.js`. La
cascade passe alors automatiquement aux bases locales.

### PDF (`data/pdf/`)

18 rapports et articles (CLPP, CRV-CAMF, DSP Montréal, FRAPRU, Goyer, INSPQ,
Leloup, OQI, Simard, Swope & Hernández). Le texte est extrait page par page
avec PyMuPDF, puis nettoyé :

- recollage des mots coupés en fin de ligne ;
- retrait des **en-têtes et pieds de page** répétés sur plus de la moitié des pages ;
- retrait des pages quasi vides, des tables des matières et des bibliographies.

Il est ensuite découpé en fragments d'environ 1 000 caractères, avec 150
caractères de chevauchement. Les PDF composés uniquement d'images (scans)
ne donnent aucun texte, car l'OCR n'est pas géré.

### Bases tabulaires (`data/tabulaire/`)

| Fichier | Lignes | Indicateurs | Années | Sexe |
|---|---|---|---|---|
| `Bd_demo` | 1 104 | 12 (population par âge) | 2016, 2021 | total, féminin, masculin |
| `Bd_famille` | 368 | 11 (ménages, familles) | 2016, 2021 | total |
| `Bd_revenu` | 2 944 | 25 (revenu, emploi, assistance sociale) | 2010 à 2025 | total |
| `Bd_revenu_rang_ra` | identique octet pour octet à `Bd_revenu` | | | |

184 territoires sont couverts : ensemble du Québec, 17 régions
administratives, 104 MRC, 41 quartiers de Montréal et secteurs de Laval,
18 régions sociosanitaires (RSS). Le niveau est déduit du code géographique
(`niveau_geographique`).

**Pourquoi le CSV semble avoir deux séparateurs.** Chaque en-tête de colonne
contient la fiche complète de l'indicateur, entre guillemets :

```text
"pop [Nom de l'indicateur=Nombre de personnes dans la population; Unité=(nb); Définition de l'indicateur=…;
Découpage geographique=…; Années disponibles=2016 et 2021;Producteur des données=Statistique Canada; Source des données=…]"
```

Ces en-têtes contiennent des points-virgules et des retours à la ligne. Dans
un éditeur de texte, les premières lignes semblent donc séparées par des
`;` et les suivantes par des `,`. En réalité, **le séparateur est partout la
virgule**. Les `;` font partie du texte entre guillemets, ce que respecte
tout lecteur CSV conforme (pandas). `lire_csv` vérifie quand même que la
première colonne est bien `code_geo` et réessaie avec `;` sinon.
`parser_entete` transforme ensuite chaque en-tête en fiche `Indicateur`
(nom, unité, définition nettoyée du HTML, années, producteur, source, thème).

Les **JSONL** contiennent exactement les mêmes enregistrements que les CSV
(mêmes clés, mêmes valeurs). Ils ne sont pas lus, pour éviter les doublons.

---

## 7. Référence du code

### `app.py`

| Fonction | Rôle |
|---|---|
| `charger_moteur()` | Crée un `MoteurRAG` une seule fois (`st.cache_resource`). |
| `bandeau(moteur)` | Bannière fixe (CSS `position: sticky`) : titre, étapes de la cascade et questions d'exemple cliquables (⚡ = réponse prête dans le cache). |
| `barre_laterale(moteur, depot)` | Conversations, modèle Ollama (le dernier ajouté est sélectionné d'office), température, nombre d'extraits, bouton « Vider le cache ». Renvoie `(modele, temperature, k)`. |
| `ajouter_modele(moteur, installes)` | « Ajouter un modèle », dans « Réglages avancés » : vérifie le nom, télécharge le modèle avec une barre de progression (`ClientOllama.telecharger_modele`), puis le sélectionne. |
| `afficher_sources(contexte)` | Affiche l'origine de la réponse, la démarche suivie (étapes de la cascade), les tableaux de données et les extraits (PDF ou web) utilisés. |
| `panneau_conversations(depot)` / `ligne_conversation(...)` | Nouvelle conversation, liste des conversations et des archives, menu renommer / archiver / supprimer (confirmation dans `confirmer_suppression`). |
| `lancer_prechargement(moteur, modele)` | Lance une fois, dans un fil d'exécution, `MoteurRAG.precharger_cache` pour les questions d'exemple. |
| `main()` | Boucle de discussion : consulte d'abord le cache (`chercher_en_cache`), sinon historique, saisie, réponse diffusée en continu (`st.write_stream`), gestion des erreurs (index vide, Ollama arrêté, modèle d'embedding absent). |

### `moteur.py`

| Élément | Rôle |
|---|---|
| `MoteurRAG(config=None)` | Regroupe les ressources, chargées à la première utilisation : embeddings, collections Chroma, base tabulaire, analyseur, client Ollama, client de la plateforme. |
| `MoteurRAG.etat_index()` | Nombre d'éléments dans chaque collection. |
| `MoteurRAG.recuperer(question, historique, k)` | **Cascade** : plateforme (question chiffrée), puis CSV si besoin, extraits PDF, puis web si rien de pertinent. Renvoie un `Contexte` avec la trace `etapes`. |
| `._etape_shiny(...)` | Choisit l'indicateur de la plateforme (score hybride ≥ `SHINY_SCORE_MIN`), la région (`_region_shiny` : une MRC passe par sa région, une RSS par la région du même numéro) et lit le tableau. Échoue proprement si le territoire demandé n'y figure pas. |
| `._etape_csv(...)` | Indicateurs locaux par score hybride (voir ci-dessous) et tableaux pandas. |
| `._etape_web(...)` | Recherche DuckDuckGo. |
| `MoteurRAG.repondre_en_continu(question, modele, historique, temperature, k)` | `recuperer` puis génération Ollama en flux. Renvoie `(générateur de texte, Contexte)`. |
| `MoteurRAG.poser_question(question, modele, historique)` | Version bloquante. Renvoie `(texte complet, Contexte)`. |
| `IndexVide` | Exception levée si l'indexation n'a pas été faite. |

Une question est dite **chiffrée** (`est_question_chiffree`) si elle nomme un
territoire ou une année, demande un classement, ou contient un mot comme
taux, nombre, proportion, revenu, moyenne… Les questions qualitatives
(« Quels sont les impacts sur la santé d'un logement inadéquat ? ») vont
directement aux PDF.

Règle de sélection des indicateurs : les 48 indicateurs sont notés avec un
**score hybride**, soit la similarité cosinus plus 0,5 × la part des mots de
l'indicateur présents dans la question (`classer_indicateurs`). Les 3 meilleurs
sont retenus si leur distance cosinus est inférieure à `SEUIL_INDICATEUR`. Si
la question nomme un territoire ou demande un classement, il suffit que leur
score soit à moins de 0,10 du meilleur. Pour une question chiffrée (territoire
+ année + tableau trouvé), seuls 2 extraits de PDF sont envoyés, pour que leurs
chiffres ne détournent pas le modèle de la valeur exacte.

### `src/config.py`

| Élément | Rôle |
|---|---|
| `RACINE` | Dossier racine du projet (les chemins ne dépendent pas du dossier courant). |
| `Chemins` | `dossier_pdf`, `dossier_tabulaire`, `dossier_chroma`. |
| `ParametresEmbedding`, `ParametresDecoupage`, `ParametresRecherche`, `ParametresOllama` | Groupes de paramètres lus depuis `.env`. |
| `Configuration` | Regroupe tout. Propriétés `nom_collection_documents` et `nom_collection_indicateurs` (suffixées par le fournisseur). |
| `charger_configuration()` | Construit la configuration courante. |

### `src/modeles.py`

| Classe | Contenu |
|---|---|
| `Fragment` | `identifiant` déterministe, `texte`, `metadonnees` : unité stockée dans Chroma. |
| `Extrait` | Résultat de recherche : `texte`, `source`, `page`, `distance`, `type`, propriété `reference`. |
| `Indicateur` | Fiche d'un indicateur ; `description()` produit le texte vectorisé. |
| `TableauDonnees` | Tableau Markdown de valeurs pour un indicateur ; `source` vaut `shiny` (plateforme) ou `csv` (bases locales). |
| `Contexte` | Extraits (PDF ou web), tableaux, territoires et `etapes` (trace de la cascade) d'une question ; propriété `origine`. |

### `src/chargement_pdf.py`

| Fonction | Rôle |
|---|---|
| `titre_depuis_nom(nom_fichier)` | `INSPQ_2026_RoleDeterminantLogementSante.pdf` devient `INSPQ 2026 – Role Determinant Logement Sante`. |
| `_nettoyer(texte)` | Mots coupés, espaces, lignes vides multiples. |
| `_lignes_repetees(pages)` | Détecte en-têtes et pieds de page. |
| `extraire_pages(chemin)` | Texte nettoyé de chaque page utile : `[{"texte", "source", "page"}]`. |
| `fragments_pdf(chemin, taille, chevauchement)` | Pages découpées en `Fragment` (id `pdf::<fichier>::p<page>::c<rang>`). |
| `charger_tous_les_pdf(dossier, …)` | Applique `fragments_pdf` à tous les PDF du dossier. |

### `src/decoupage.py`

| Fonction | Rôle |
|---|---|
| `decouper_texte(texte, taille=1000, chevauchement=150, separateurs)` | Découpage récursif (paragraphe, ligne, phrase, mot, caractère) puis regroupement avec chevauchement. Remplace `langchain_text_splitters` sans dépendance. |
| `_couper`, `_regrouper` | Les deux étapes internes. |

### `src/chargement_tabulaire.py`

| Fonction / classe | Rôle |
|---|---|
| `parser_entete(entete, fichier)` | En-tête `code [clé=valeur; …]` transformé en `Indicateur`. |
| `lire_csv(chemin)` | Lecture pandas avec vérification du séparateur. |
| `niveau_geographique(code_geo, nom)` | Québec, région administrative, MRC, quartier/secteur, RSS. |
| `charger_bases_tabulaires(dossier)` | Lit tous les CSV, ignore les doublons exacts, passe au format long (`code_geo, nom, annee, sexe, indicateur, valeur, fichier`). Renvoie une `BaseTabulaire`. |
| `BaseTabulaire` | `valeurs` (DataFrame long), `indicateurs` (dict code → fiche), `territoires` (code, nom, niveau) ; méthode `annees(code)`. |

### `src/embeddings.py`

| Élément | Rôle |
|---|---|
| `FournisseurEmbedding` | Classe abstraite : `vectoriser_documents(textes)` (lots automatiques) et `vectoriser_question(question)`. Gère la pause entre appels et les nouveaux essais sur 429/5xx (délai croissant, 6 essais). Un quota quotidien épuisé arrête tout de suite avec un message clair. |
| `EmbeddingOllama(url, modele)` | API locale `POST /api/embed` d'Ollama, lots de 32 textes. |
| `EmbeddingMistral(cle, modele, pause_s)` | API `https://api.mistral.ai/v1/embeddings`. |
| `EmbeddingGemini(cle, modele, dimension, pause_s)` | API `batchEmbedContents`, types de tâche `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`. |
| `creer_fournisseur(parametres)` | Instancie le fournisseur choisi. |
| `ErreurEmbedding` | Erreur définitive (clé absente, quota épuisé…). |

### `src/base_vectorielle.py`

| Fonction | Rôle |
|---|---|
| `ouvrir_client(dossier)` | Client Chroma persistant. |
| `obtenir_collection(client, nom, fournisseur, reinitialiser)` | Collection en distance cosinus, avec le modèle d'embedding en métadonnée. |
| `ajouter_fragments(collection, fragments, fournisseur, taille_lot)` | Vectorise et ajoute seulement les fragments absents (reprise possible). |
| `rechercher(collection, vecteur, k)` | Les `k` `Extrait` les plus proches. |
| `rechercher_identifiants(collection, vecteur, k)` | Variante qui renvoie `(identifiant, distance)`. |

### `src/recherche_tabulaire.py`

| Élément | Rôle |
|---|---|
| `normaliser(texte)` | Minuscules, sans accents, tirets remplacés par des espaces, espaces multiples réduits, « St » devient « saint ». |
| `ALIAS` | Formulations usuelles : « Québec » désigne la province, « ville de Québec » l'agglomération, « Gaspésie », « Rimouski »… |
| `AnalyseurQuestion(base)` | Construit les variantes de noms (nom complet, nom sans « MRC de »/« RSS », alias). |
| `.territoires(question)` | Codes des territoires cités. Les plus longues correspondances passent en premier, et « Montréal » désigne la région plutôt que la RSS. |
| `._candidats_approximatifs(texte)` | Tolère les fautes de frappe et les espaces oubliés ou en trop : les mots de la question sont collés puis comparés aux noms collés par distance d'édition (1 faute jusqu'à 12 lettres, 2 jusqu'à 20, 3 au-delà ; noms d'au moins 6 lettres, même première lettre). « Bas-Saint-Laurant », « BasSaint-Laurent » et « Saguenay Lac Saint Jan » sont reconnus. Les noms corrigés sont notés dans `.corrections` et affichés dans la démarche (« Territoire corrigé : … »). |
| `.annees(question)`, `.sexe(question)`, `.classement(question)` | Années (1950 à 2049), sexe (`total`, `feminin`, `masculin`, `tous`), demande de classement (« le plus », « quelle région »…). |
| `.analyser(question)` | Renvoie un `Filtres`. |
| `score_lexical(question, indicateur)`, `classer_indicateurs(question, distances, base)` | Part des mots de l'indicateur (nom et code développé : `fam_eco` devient « famille économique ») présents dans la question, puis classement hybride vecteurs + mots. |
| `extraire_tableau(base, code, filtres, max_lignes)` | Tableau Markdown des valeurs, précédé d'une ligne « VALEUR DEMANDÉE » quand le territoire et l'année sont précisés, avec l'ensemble du Québec comme point de comparaison, ou classement des 5 premiers et 5 derniers territoires du même niveau. |

### `src/prompts.py`

| Élément | Rôle |
|---|---|
| `CONSIGNE_SYSTEME` | Rôle de l'assistant et règles : répondre uniquement à partir du contexte, recopier les chiffres exacts, citer les sources, avouer quand l'information manque. |
| `formater_contexte(contexte)` | Tableaux puis extraits numérotés. |
| `construire_messages(question, contexte, historique)` | Messages `system` + historique + question avec contexte. |

### `src/ollama_client.py`

| Élément | Rôle |
|---|---|
| `ClientOllama(url, delai_s)` | Client HTTP. |
| `.lister_modeles()` | `GET /api/tags`, sans les modèles d'embedding (`bge-m3`, `*embed*`…). |
| `.telecharger_modele(nom)` | `POST /api/pull` en flux : ajoute un modèle et renvoie des `ProgressionTelechargement(statut, fraction)` jusqu'à `success`. Erreurs traduites en messages clairs (modèle introuvable, Ollama arrêté). |
| `normaliser_nom_modele(nom)` / `nom_modele_valide(nom)` | Nettoie la saisie (retire un « ollama pull » collé) et vérifie la forme `nom[:étiquette]`. |
| `est_modele_embedding(nom)` | Repère les modèles d'embedding, qui ne savent pas discuter. |
| `.discuter(modele, messages, temperature)` | `POST /api/chat` en flux : générateur de morceaux de texte. |
| `.repondre(...)` | Version non diffusée. |
| `OllamaIndisponible` | Serveur arrêté, modèle absent, etc. |

### `src/shiny_regard360.py`

| Élément | Rôle |
|---|---|
| `ClientRegard360(url, delai_s, visible, chemin_navigateur)` | Pilote la plateforme. Toutes les opérations Playwright passent par un fil d'exécution unique (Streamlit appelle depuis plusieurs fils). La page est rouverte si la session Shiny a expiré. |
| `.catalogue()` | Liste de tous les `IndicateurShiny(theme, nom)` (environ 1 min). |
| `.interroger(indicateur, region)` | Règle les menus et renvoie un `ResultatShiny` (tableau pandas, définition, années). |
| `.fermer()` | Ferme le navigateur. |
| `IndicateurShiny` | `theme`, `nom`, propriétés `unite` (tirée du nom) et `identifiant`. |
| `enregistrer_catalogue`, `charger_catalogue` | Cache JSON du catalogue. |
| `lignes_pour_territoires(resultat, noms)` | Lignes du tableau pour des territoires (sans tenir compte des accents). |
| `formater_resultat(resultat, territoires, annees)` | Tableau Markdown avec lignes « VALEUR DEMANDÉE », définition et source. |
| `ErreurShiny` | Plateforme injoignable, Playwright ou Chromium absent, délai dépassé. Après un échec de lancement, le client se remet à zéro : l'appel suivant réessaie au lieu de planter. |

### `src/recherche_web.py`

| Élément | Rôle |
|---|---|
| `rechercher_web(question, k)` | DuckDuckGo (paquet `ddgs`, sans clé) ; renvoie des `Extrait` de type `web` (titre, adresse, résumé). |
| `ErreurWeb` | Échec réseau ou limite de requêtes. |

### `src/conversations.py`

| Élément | Rôle |
|---|---|
| `Conversation` | Identifiant, titre (tiré de la 1re question), dates, état archivé, messages ; `ajouter_echange`, `historique_llm`. |
| `DepotConversations(dossier)` | `creer`, `enregistrer` (écriture atomique), `charger`, `lister(archivees)`, `archiver`, `renommer`, `supprimer` (vers la corbeille), `restaurer`. |

### `src/cache_reponses.py`

| Élément | Rôle |
|---|---|
| `normaliser(question)` | Minuscules, sans accents ni ponctuation : clé de la recherche exacte. |
| `CacheReponses(chemin, seuil, duree_vie_h)` | `chercher_exacte`, `chercher_similaire(vecteur, signature)` (cosinus ≥ seuil **et** mêmes territoires, années, sexe, classement), `ajouter`, `vider`. Protégé par un verrou (préchargement en arrière-plan). |

Côté moteur : `MoteurRAG.chercher_en_cache`, `mettre_en_cache` (ni question de
suivi, ni réponse sans source) et `precharger_cache`.

### `src/indexation.py`

| Fonction | Rôle |
|---|---|
| `fragments_indicateurs(config)` | Une fiche `Fragment` par indicateur (id `indicateur::<code>`). |
| `fragments_shiny(config, rafraichir)` | Un `Fragment` par indicateur de la plateforme (catalogue lu en ligne si absent du cache). |
| `indexer(config, reinitialiser, seulement)` | Remplit les deux collections. |
| `main()` | Interface en ligne de commande (`--reinitialiser`, `--seulement`). |

---

## 8. Tests

```powershell
pytest
```

Les tests n'appellent aucun service : un embedding factice (sac de mots
haché) remplace le vrai modèle d'embedding, et Ollama, la plateforme et le
web sont simulés. Ils couvrent :

- le découpage, la lecture des en-têtes CSV et des doublons ;
- la détection des territoires, années, sexe et classements ;
- le choix d'indicateur par score hybride, dont le cas « revenu moyen après
  impôt d'une famille économique au Bas-Saint-Laurent en 2016 = 68 700 $ » ;
- un parcours complet : indexation, reprise sans doublon, question, contexte
  transmis au modèle ;
- la cascade : plateforme d'abord, MRC interrogée par sa région, question
  qualitative sans plateforme, web en dernier recours ;
- les conversations : création, reprise et suite, archivage, désarchivage,
  suppression, renommage, fichier corrompu ignoré ;
- le cache : question exacte ou similaire servie sans relancer la recherche,
  refus si le territoire ou l'année diffère, question de suivi exclue,
  expiration, préchargement tolérant aux erreurs ;
- le client Playwright sur une fausse page Shiny (`tests/donnees/faux_shiny.html`),
  appelé depuis un autre fil comme dans Streamlit. Ce test est ignoré si
  Chrome ou Chromium n'est pas dans le `PATH`.

---

## 9. Choix techniques et limites

- **ChromaDB** : base vectorielle locale, sans serveur, persistée sur disque.
- **Pas de LangChain** : le découpage est réimplémenté en 60 lignes, ce qui
  évite une dépendance lourde et le conflit `typing_extensions` rencontré
  avec Anaconda.
- **Embeddings et génération en local par défaut** : avec `bge-m3` dans
  Ollama, rien ne quitte le poste et il n'y a aucun quota. Les API en ligne
  (Gemini, Mistral) restent disponibles. Le quota gratuit de Gemini peut
  toutefois s'épuiser avant la fin du corpus : l'indexation reprend alors
  le lendemain là où elle s'est arrêtée.
- **Plateforme pilotée par navigateur** : environ 3 à 5 secondes par question
  chiffrée, dépend de la disponibilité de shinyapps.io et de la structure de
  la page.
- **Limites connues** : pas d'OCR, détection des territoires par
  correspondance de noms (une faute de frappe importante n'est pas reconnue),
  seuil de pertinence des indicateurs à ajuster selon le modèle d'embedding
  (`SEUIL_INDICATEUR`), qualité des réponses dépendante du modèle Ollama
  choisi (un modèle de 7–8 milliards de paramètres suit mieux les consignes
  de citation qu'un modèle de 1–3 milliards).
