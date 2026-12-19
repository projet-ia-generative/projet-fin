"""Vectorisation des textes avec un modèle d'embedding en ligne gratuit.

Trois fournisseurs sont pris en charge, au choix via ``EMBEDDING_FOURNISSEUR`` :

* ``ollama`` (par défaut) : modèle local servi par Ollama, ``bge-m3`` par
  défaut (multilingue, 1024 dimensions, très bon en français). Gratuit, sans
  quota, aucune donnée ne quitte le poste.
* ``gemini`` : ``gemini-embedding-001`` de Google AI Studio (offre gratuite,
  mais quota quotidien limité), réduit ici à 768 dimensions.
* ``mistral`` : ``mistral-embed`` (nécessite d'activer un plan sur La Plateforme).

Les appels se font en HTTP direct (``requests``) : aucune dépendance à un SDK.
Les lots sont limités en nombre de textes et en caractères, une pause est
respectée entre deux appels et les erreurs 429/5xx sont réessayées avec un
délai croissant, ce qui convient aux quotas des offres gratuites.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence

import requests

from .config import ParametresEmbedding

journal = logging.getLogger(__name__)

ESSAIS_MAX = 6
CODES_A_REESSAYER = {429, 500, 502, 503, 504}


class ErreurEmbedding(RuntimeError):
    """Erreur définitive lors de l'appel au service d'embeddings."""


class FournisseurEmbedding(ABC):
    """Interface commune : vectoriser des documents et des questions."""

    nom: str = ""
    modele: str = ""
    max_textes_par_lot: int = 64
    max_caracteres_par_lot: int = 30_000

    def __init__(self, pause_s: float = 1.0) -> None:
        self.pause_s = pause_s
        self._dernier_appel = 0.0
        self._session = requests.Session()

    # -- API publique -------------------------------------------------------

    def vectoriser_documents(self, textes: Sequence[str]) -> list[list[float]]:
        """Vectorise des fragments de documents (découpés en lots automatiquement)."""
        vecteurs: list[list[float]] = []
        for lot in self._lots(textes):
            vecteurs.extend(self._appeler_avec_reessais(lot, est_requete=False))
        return vecteurs

    def vectoriser_question(self, question: str) -> list[float]:
        """Vectorise une question de l'usager."""
        return self._appeler_avec_reessais([question], est_requete=True)[0]

    # -- À implémenter par chaque fournisseur ------------------------------

    @abstractmethod
    def _appeler(self, textes: list[str], est_requete: bool) -> list[list[float]]:
        """Effectue un appel HTTP et renvoie un vecteur par texte."""

    # -- Outils internes ----------------------------------------------------

    def _lots(self, textes: Sequence[str]) -> Iterator[list[str]]:
        """Regroupe les textes en lots respectant les deux limites."""
        lot: list[str] = []
        taille = 0
        for texte in textes:
            if lot and (len(lot) >= self.max_textes_par_lot or taille + len(texte) > self.max_caracteres_par_lot):
                yield lot
                lot, taille = [], 0
            lot.append(texte)
            taille += len(texte)
        if lot:
            yield lot

    def _respecter_pause(self) -> None:
        attente = self.pause_s - (time.monotonic() - self._dernier_appel)
        if attente > 0:
            time.sleep(attente)
        self._dernier_appel = time.monotonic()

    def _appeler_avec_reessais(self, textes: list[str], est_requete: bool) -> list[list[float]]:
        delai = 2.0
        for essai in range(1, ESSAIS_MAX + 1):
            self._respecter_pause()
            try:
                return self._appeler(textes, est_requete)
            except requests.HTTPError as erreur:
                code = erreur.response.status_code if erreur.response is not None else 0
                detail = erreur.response.text[:400] if erreur.response is not None else ""
                if code not in CODES_A_REESSAYER or essai == ESSAIS_MAX or "PerDay" in detail:
                    raise ErreurEmbedding(
                        f"{self.nom} a répondu {code} : {detail}\n"
                        "Les fragments déjà indexés sont conservés : relance la même commande plus tard "
                        "(ou change de fournisseur) pour reprendre."
                    ) from erreur
                journal.warning("%s : code %s, nouvel essai dans %.0f s (%d/%d)", self.nom, code, delai, essai, ESSAIS_MAX)
            except requests.ConnectionError as erreur:
                if essai == ESSAIS_MAX:
                    raise ErreurEmbedding(f"Impossible de joindre {self.nom} : {erreur}") from erreur
                journal.warning("%s injoignable, nouvel essai dans %.0f s", self.nom, delai)
            time.sleep(delai)
            delai = min(delai * 2, 60)
        raise ErreurEmbedding("Nombre d'essais dépassé.")  # pragma: no cover


class EmbeddingMistral(FournisseurEmbedding):
    """``mistral-embed`` via https://api.mistral.ai/v1/embeddings."""

    nom = "Mistral"
    URL = "https://api.mistral.ai/v1/embeddings"

    def __init__(self, cle: str, modele: str = "mistral-embed", pause_s: float = 1.1) -> None:
        if not cle:
            raise ErreurEmbedding(
                "MISTRAL_API_KEY est vide. Crée une clé gratuite sur https://console.mistral.ai "
                "et ajoute-la dans le fichier .env."
            )
        super().__init__(pause_s)
        self.modele = modele
        self._session.headers.update({"Authorization": f"Bearer {cle}"})

    def _appeler(self, textes: list[str], est_requete: bool) -> list[list[float]]:
        reponse = self._session.post(self.URL, json={"model": self.modele, "input": textes}, timeout=120)
        reponse.raise_for_status()
        donnees = sorted(reponse.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in donnees]


class EmbeddingGemini(FournisseurEmbedding):
    """``gemini-embedding-001`` via l'API Gemini (Google AI Studio)."""

    nom = "Gemini"
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{modele}:batchEmbedContents"
    max_textes_par_lot = 100

    def __init__(self, cle: str, modele: str = "gemini-embedding-001", dimension: int = 768, pause_s: float = 1.1) -> None:
        if not cle:
            raise ErreurEmbedding(
                "GEMINI_API_KEY est vide. Crée une clé gratuite sur https://aistudio.google.com/apikey "
                "et ajoute-la dans le fichier .env."
            )
        super().__init__(pause_s)
        self.modele = modele
        self.dimension = dimension
        self._session.headers.update({"x-goog-api-key": cle})

    def _appeler(self, textes: list[str], est_requete: bool) -> list[list[float]]:
        tache = "RETRIEVAL_QUERY" if est_requete else "RETRIEVAL_DOCUMENT"
        corps = {
            "requests": [
                {
                    "model": f"models/{self.modele}",
                    "content": {"parts": [{"text": t}]},
                    "taskType": tache,
                    "outputDimensionality": self.dimension,
                }
                for t in textes
            ]
        }
        reponse = self._session.post(self.URL.format(modele=self.modele), json=corps, timeout=120)
        reponse.raise_for_status()
        return [e["values"] for e in reponse.json()["embeddings"]]


class EmbeddingOllama(FournisseurEmbedding):
    """Modèle d'embedding local via ``POST /api/embed`` d'Ollama."""

    nom = "Ollama"
    max_textes_par_lot = 32
    max_caracteres_par_lot = 40_000
    CODES_INTROUVABLE = {404}

    def __init__(self, url: str = "http://localhost:11434", modele: str = "bge-m3") -> None:
        super().__init__(pause_s=0)   # local : aucun quota à respecter
        self.url = url.rstrip("/")
        self.modele = modele

    def _appeler(self, textes: list[str], est_requete: bool) -> list[list[float]]:
        try:
            reponse = self._session.post(
                f"{self.url}/api/embed", json={"model": self.modele, "input": textes}, timeout=600
            )
        except requests.ConnectionError as erreur:
            raise ErreurEmbedding(
                f"Ollama ne répond pas sur {self.url}. Lance l'application Ollama ou `ollama serve`."
            ) from erreur
        if reponse.status_code in self.CODES_INTROUVABLE:
            raise ErreurEmbedding(
                f"Le modèle {self.modele!r} n'est pas installé dans Ollama : lance `ollama pull {self.modele}`."
            )
        reponse.raise_for_status()
        return reponse.json()["embeddings"]


def creer_fournisseur(parametres: ParametresEmbedding) -> FournisseurEmbedding:
    """Instancie le fournisseur choisi dans la configuration."""
    if parametres.fournisseur == "ollama":
        return EmbeddingOllama(parametres.ollama_url, parametres.ollama_modele)
    if parametres.fournisseur == "mistral":
        return EmbeddingMistral(parametres.mistral_cle, parametres.mistral_modele, parametres.pause_s)
    if parametres.fournisseur == "gemini":
        return EmbeddingGemini(
            parametres.gemini_cle, parametres.gemini_modele, parametres.gemini_dimension, parametres.pause_s
        )
    raise ErreurEmbedding(
        f"Fournisseur d'embeddings inconnu : {parametres.fournisseur!r} (valeurs possibles : ollama, gemini, mistral)."
    )
