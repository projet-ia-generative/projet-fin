"""Configuration centrale du projet.

Tous les chemins et paramètres réglables sont regroupés ici. Les valeurs
sensibles (clés d'API) et celles qui changent d'un poste à l'autre sont lues
dans les variables d'environnement, elles-mêmes chargées depuis le fichier
``.env`` à la racine du projet (voir ``.env.example``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Racine du projet = dossier parent de src/
RACINE = Path(__file__).resolve().parent.parent

load_dotenv(RACINE / ".env")


def _env(nom: str, defaut: str = "") -> str:
    """Lit une variable d'environnement en retirant les espaces superflus."""
    return os.getenv(nom, defaut).strip()


def _env_float(nom: str, defaut: float) -> float:
    valeur = _env(nom)
    return float(valeur) if valeur else defaut


def _env_int(nom: str, defaut: int) -> int:
    valeur = _env(nom)
    return int(valeur) if valeur else defaut


@dataclass(frozen=True)
class Chemins:
    """Emplacements des données sources et de l'index vectoriel."""

    racine: Path = RACINE
    dossier_pdf: Path = RACINE / "data" / "pdf"
    dossier_tabulaire: Path = RACINE / "data" / "tabulaire"
    dossier_chroma: Path = field(
        default_factory=lambda: RACINE / _env("CHROMA_DOSSIER", "stockage/chroma")
    )
    # Conversations de l'usager (un fichier JSON par conversation)
    dossier_conversations: Path = field(
        default_factory=lambda: RACINE / _env("CONVERSATIONS_DOSSIER", "stockage/conversations")
    )
    # Cache des réponses (questions d'exemple et questions déjà posées)
    fichier_cache: Path = field(
        default_factory=lambda: RACINE / _env("CACHE_FICHIER", "stockage/cache_reponses.json")
    )


@dataclass(frozen=True)
class ParametresEmbedding:
    """Choix du fournisseur d'embeddings (Ollama local, ou API gratuite en ligne)."""

    fournisseur: str = field(default_factory=lambda: _env("EMBEDDING_FOURNISSEUR", "ollama").lower())
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))
    ollama_modele: str = field(default_factory=lambda: _env("OLLAMA_EMBED_MODELE", "bge-m3"))
    mistral_cle: str = field(default_factory=lambda: _env("MISTRAL_API_KEY"))
    mistral_modele: str = field(default_factory=lambda: _env("MISTRAL_EMBED_MODELE", "mistral-embed"))
    gemini_cle: str = field(default_factory=lambda: _env("GEMINI_API_KEY"))
    gemini_modele: str = field(default_factory=lambda: _env("GEMINI_EMBED_MODELE", "gemini-embedding-001"))
    gemini_dimension: int = field(default_factory=lambda: _env_int("GEMINI_EMBED_DIMENSION", 768))
    # Pause minimale entre deux appels (les offres gratuites limitent le débit)
    pause_s: float = field(default_factory=lambda: _env_float("EMBEDDING_PAUSE_S", 1.1))


@dataclass(frozen=True)
class ParametresDecoupage:
    """Taille des fragments de texte extraits des PDF."""

    taille: int = 1000
    chevauchement: int = 150


@dataclass(frozen=True)
class ParametresRecherche:
    """Réglages de la récupération (retrieval)."""

    k_documents: int = field(default_factory=lambda: _env_int("K_DOCUMENTS", 6))
    k_indicateurs: int = field(default_factory=lambda: _env_int("K_INDICATEURS", 3))
    # Distance cosinus maximale (0 = identique, 2 = opposé) pour qu'un
    # indicateur soit jugé pertinent sans qu'un territoire soit nommé.
    seuil_indicateur: float = field(default_factory=lambda: _env_float("SEUIL_INDICATEUR", 0.30))
    # Distance cosinus au-delà de laquelle le meilleur extrait PDF est jugé hors
    # sujet : on passe alors à la recherche web.
    seuil_document: float = field(default_factory=lambda: _env_float("SEUIL_DOCUMENT", 0.55))
    max_lignes_tableau: int = 40


@dataclass(frozen=True)
class ParametresOllama:
    """Connexion au serveur Ollama local qui génère les réponses."""

    url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))
    modele_defaut: str = field(default_factory=lambda: _env("OLLAMA_MODELE_DEFAUT", ""))
    temperature: float = field(default_factory=lambda: _env_float("OLLAMA_TEMPERATURE", 0.2))
    delai_s: int = field(default_factory=lambda: _env_int("OLLAMA_DELAI_S", 300))


def _env_bool(nom: str, defaut: bool) -> bool:
    valeur = _env(nom).lower()
    return defaut if not valeur else valeur in ("1", "true", "oui", "vrai", "yes")


@dataclass(frozen=True)
class ParametresShiny:
    """Interrogation en direct de la plateforme Regard 360 (étape 1 de la cascade)."""

    actif: bool = field(default_factory=lambda: _env_bool("SHINY_ACTIF", True))
    url: str = field(default_factory=lambda: _env("SHINY_URL", "https://regard360.shinyapps.io/plateforme/"))
    delai_s: int = field(default_factory=lambda: _env_int("SHINY_DELAI_S", 45))
    # true = montre la fenêtre Chromium (pratique pour comprendre ce qui se passe)
    visible: bool = field(default_factory=lambda: _env_bool("SHINY_VISIBLE", False))
    # Score hybride minimal (similarité + mots) pour accepter un indicateur
    score_min: float = field(default_factory=lambda: _env_float("SHINY_SCORE_MIN", 0.55))


@dataclass(frozen=True)
class ParametresWeb:
    """Recherche web de dernier recours (étape 3 de la cascade)."""

    actif: bool = field(default_factory=lambda: _env_bool("RECHERCHE_WEB", True))
    k: int = field(default_factory=lambda: _env_int("K_WEB", 5))


@dataclass(frozen=True)
class ParametresSelfRefine:
    """Boucle Self-Refine (brouillon -> autocritique -> réponse corrigée).

    Appliquée aux questions qualitatives auxquelles les bases locales (CSV,
    PDF) répondent. Chaque itération coûte deux appels de plus au modèle
    (une critique, une correction) : 1 ou 2 itérations suffisent en pratique.
    """

    actif: bool = field(default_factory=lambda: _env_bool("SELF_REFINE", True))
    # Nombre maximal de cycles critique + correction (0 = désactivé)
    iterations: int = field(default_factory=lambda: _env_int("SELF_REFINE_ITERATIONS", 1))
    # Température de la critique : basse, pour une relecture rigoureuse
    temperature_critique: float = field(default_factory=lambda: _env_float("SELF_REFINE_TEMPERATURE_CRITIQUE", 0.0))


@dataclass(frozen=True)
class ParametresCache:
    """Cache des réponses : questions identiques ou similaires servies sans nouvelle recherche."""

    actif: bool = field(default_factory=lambda: _env_bool("CACHE_ACTIF", True))
    # Similarité cosinus minimale entre deux questions (en plus des mêmes territoires et années)
    seuil_similarite: float = field(default_factory=lambda: _env_float("CACHE_SEUIL_SIMILARITE", 0.90))
    # Durée de vie d'une réponse, en heures (0 = jamais périmée)
    duree_vie_h: float = field(default_factory=lambda: _env_float("CACHE_DUREE_VIE_H", 168))
    # true = mémoriser aussi les réponses aux questions des usagers, pas seulement les exemples
    toutes_questions: bool = field(default_factory=lambda: _env_bool("CACHE_TOUTES_QUESTIONS", True))
    # Préparer en arrière-plan les réponses aux questions d'exemple de la page d'accueil
    prechargement: bool = field(default_factory=lambda: _env_bool("CACHE_PRECHARGEMENT", True))


@dataclass(frozen=True)
class Configuration:
    """Point d'accès unique à toute la configuration."""

    chemins: Chemins = field(default_factory=Chemins)
    embedding: ParametresEmbedding = field(default_factory=ParametresEmbedding)
    decoupage: ParametresDecoupage = field(default_factory=ParametresDecoupage)
    recherche: ParametresRecherche = field(default_factory=ParametresRecherche)
    ollama: ParametresOllama = field(default_factory=ParametresOllama)
    shiny: ParametresShiny = field(default_factory=ParametresShiny)
    web: ParametresWeb = field(default_factory=ParametresWeb)
    self_refine: ParametresSelfRefine = field(default_factory=ParametresSelfRefine)
    cache: ParametresCache = field(default_factory=ParametresCache)

    @property
    def nom_collection_documents(self) -> str:
        # Le nom inclut le fournisseur : changer de modèle d'embedding crée un
        # nouvel index au lieu de mélanger des vecteurs incompatibles.
        return f"documents_{self.embedding.fournisseur}"

    @property
    def nom_collection_indicateurs(self) -> str:
        return f"indicateurs_{self.embedding.fournisseur}"

    @property
    def nom_collection_shiny(self) -> str:
        return f"shiny_{self.embedding.fournisseur}"

    @property
    def fichier_catalogue_shiny(self) -> Path:
        return self.chemins.dossier_chroma.parent / "catalogue_regard360.json"


def charger_configuration() -> Configuration:
    """Construit la configuration à partir de l'environnement courant."""
    return Configuration()
