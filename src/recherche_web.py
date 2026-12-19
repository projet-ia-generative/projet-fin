"""Recherche web de dernier recours (étape 3 de la cascade).

Utilise DuckDuckGo via le paquet ``ddgs`` : gratuit, sans clé d'API.
Seuls les titres, adresses et résumés des résultats sont transmis au modèle.
"""

from __future__ import annotations

import logging

from .modeles import Extrait

journal = logging.getLogger(__name__)


class ErreurWeb(RuntimeError):
    """La recherche web a échoué (réseau, limite de requêtes…)."""


def rechercher_web(question: str, k: int = 5) -> list[Extrait]:
    """Renvoie jusqu'à ``k`` résultats web sous forme d':class:`Extrait` (type ``"web"``)."""
    try:
        from ddgs import DDGS
    except ImportError as erreur:
        raise ErreurWeb("Le paquet `ddgs` n'est pas installé : `pip install ddgs`.") from erreur

    requete = f"{question} Québec"
    try:
        resultats = DDGS().text(requete, region="ca-fr", safesearch="moderate", max_results=k)
    except Exception as erreur:   # ddgs lève des exceptions variées (délai, limite…)
        raise ErreurWeb(f"Recherche web impossible : {erreur}") from erreur

    extraits = [
        Extrait(
            texte=r.get("body", ""),
            source=r.get("title", "Page web"),
            page=r.get("href", ""),
            distance=float(rang),      # pas de distance : on garde l'ordre du moteur
            type="web",
        )
        for rang, r in enumerate(resultats or [])
        if r.get("body")
    ]
    journal.info("Recherche web : %d résultats pour %r", len(extraits), requete)
    return extraits
