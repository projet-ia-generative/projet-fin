"""Cache des réponses : une question déjà traitée (ou très proche) est servie sans relancer la recherche.

Deux façons de trouver une réponse en cache :

1. **Même question** une fois normalisée (casse, accents, ponctuation et
   espaces ignorés) : « Quel est le taux de chômage ? » = « quel est le taux
   de chomage ».
2. **Question similaire** : similarité cosinus entre les embeddings des deux
   questions au-dessus d'un seuil (``CACHE_SEUIL_SIMILARITE``, 0,90 par
   défaut), **et** mêmes critères extraits de la question (territoires,
   années, sexe, classement). Ce second garde-fou évite de servir la réponse
   « chômage au Saguenay » à la question « chômage à Montréal », deux
   phrases presque identiques pour un modèle d'embedding.

Les entrées expirent après ``CACHE_DUREE_VIE_H`` heures (les données de la
plateforme en ligne peuvent changer). Le cache est un fichier JSON écrit de
façon atomique ; un verrou le protège, car le préchargement des questions
d'exemple tourne dans un fil d'exécution en arrière-plan.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .modeles import Contexte, contexte_depuis_dict, contexte_vers_dict

journal = logging.getLogger(__name__)


def normaliser(question: str) -> str:
    """Minuscules, sans accents, sans ponctuation, espaces simples."""
    texte = unicodedata.normalize("NFKD", question.lower())
    texte = "".join(c for c in texte if not unicodedata.combining(c))
    texte = re.sub(r"[^\w]+", " ", texte)
    return " ".join(texte.split())


def similarite_cosinus(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    produit = sum(x * y for x, y in zip(a, b, strict=True))
    normes = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return produit / normes if normes else 0.0


@dataclass
class EntreeCache:
    """Une réponse mémorisée."""

    question: str
    reponse: str
    contexte: Contexte
    modele: str
    cree_le: str
    similarite: float = 1.0   # 1 = même question ; < 1 = question similaire


class CacheReponses:
    """Réponses mémorisées sur disque, retrouvées par question exacte ou similaire."""

    def __init__(self, chemin: Path, seuil_similarite: float = 0.90, duree_vie_h: float = 168) -> None:
        self.chemin = Path(chemin)
        self.seuil_similarite = seuil_similarite
        self.duree_vie = timedelta(hours=duree_vie_h) if duree_vie_h > 0 else None
        self._verrou = threading.RLock()
        self._entrees: list[dict[str, Any]] = self._lire()

    # -- Fichier ----------------------------------------------------------------

    def _lire(self) -> list[dict[str, Any]]:
        if not self.chemin.exists():
            return []
        try:
            donnees = json.loads(self.chemin.read_text(encoding="utf-8"))
            return donnees if isinstance(donnees, list) else []
        except (json.JSONDecodeError, OSError) as erreur:
            journal.warning("Cache illisible (%s), il repart à vide.", erreur)
            return []

    def _ecrire(self) -> None:
        self.chemin.parent.mkdir(parents=True, exist_ok=True)
        temporaire = self.chemin.with_suffix(".tmp")
        temporaire.write_text(json.dumps(self._entrees, ensure_ascii=False), encoding="utf-8")
        os.replace(temporaire, self.chemin)

    # -- Consultation -----------------------------------------------------------

    def _valide(self, entree: dict[str, Any]) -> bool:
        if self.duree_vie is None:
            return True
        try:
            return datetime.now() - datetime.fromisoformat(entree["cree_le"]) <= self.duree_vie
        except (KeyError, ValueError):
            return False

    @staticmethod
    def _vers_entree(donnees: dict[str, Any], similarite: float) -> EntreeCache:
        return EntreeCache(
            question=donnees["question"], reponse=donnees["reponse"],
            contexte=contexte_depuis_dict(donnees.get("contexte", {})),
            modele=donnees.get("modele", ""), cree_le=donnees.get("cree_le", ""), similarite=similarite,
        )

    def contient(self, question: str) -> bool:
        """Vrai si la question exacte (normalisée) a une réponse encore valide."""
        return self.chercher_exacte(question) is not None

    def chercher_exacte(self, question: str) -> EntreeCache | None:
        cle = normaliser(question)
        with self._verrou:
            for donnees in self._entrees:
                if donnees.get("cle") == cle and self._valide(donnees):
                    return self._vers_entree(donnees, 1.0)
        return None

    def chercher_similaire(self, vecteur: list[float], signature: dict[str, Any]) -> EntreeCache | None:
        """Entrée de même signature la plus proche, si elle dépasse le seuil."""
        meilleure, score_max = None, self.seuil_similarite
        with self._verrou:
            for donnees in self._entrees:
                if donnees.get("signature") != signature or not self._valide(donnees):
                    continue
                score = similarite_cosinus(vecteur, donnees.get("vecteur", []))
                if score >= score_max:
                    meilleure, score_max = donnees, score
            return self._vers_entree(meilleure, score_max) if meilleure else None

    # -- Mise à jour --------------------------------------------------------------

    def ajouter(
        self,
        question: str,
        reponse: str,
        contexte: Contexte,
        modele: str,
        vecteur: list[float] | None = None,
        signature: dict[str, Any] | None = None,
    ) -> None:
        """Ajoute (ou remplace) la réponse à une question."""
        cle = normaliser(question)
        entree = {
            "cle": cle, "question": question, "reponse": reponse, "contexte": contexte_vers_dict(contexte),
            "modele": modele, "cree_le": datetime.now().isoformat(timespec="seconds"),
            "vecteur": list(vecteur or []), "signature": signature or {},
        }
        with self._verrou:
            self._entrees = [e for e in self._entrees if e.get("cle") != cle and self._valide(e)]
            self._entrees.append(entree)
            self._ecrire()

    def retirer(self, question: str) -> None:
        cle = normaliser(question)
        with self._verrou:
            self._entrees = [e for e in self._entrees if e.get("cle") != cle]
            self._ecrire()

    def vider(self) -> None:
        with self._verrou:
            self._entrees = []
            self._ecrire()

    def __len__(self) -> int:
        with self._verrou:
            return sum(1 for e in self._entrees if self._valide(e))
