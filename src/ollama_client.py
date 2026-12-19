"""Client minimal pour l'API HTTP d'Ollama (génération des réponses).

Toute la génération de texte passe par Ollama : l'usager choisit parmi les
modèles installés localement, ou en ajoute un nouveau depuis l'interface
(téléchargement par ``POST /api/pull``, l'équivalent de ``ollama pull <modele>``).
Documentation de l'API : https://github.com/ollama/ollama/blob/main/docs/api.md
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass

import requests


MOTIFS_EMBEDDING = ("embed", "bge", "minilm", "e5-", "gte", "arctic")

# Nom de modèle Ollama : [espace/]nom[:étiquette], ex. « llama3.1:8b », « qwen2.5:7b »,
# « hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M ».
MOTIF_NOM_MODELE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/]*(:[A-Za-z0-9][A-Za-z0-9._\-]*)?$")


def normaliser_nom_modele(nom: str) -> str:
    """Nettoie le nom saisi par l'usager (espaces, « ollama pull » collé par erreur)."""
    nom = (nom or "").strip()
    nom = re.sub(r"^(ollama\s+(pull|run)\s+)", "", nom, flags=re.IGNORECASE).strip()
    return nom


def nom_modele_valide(nom: str) -> bool:
    """Vrai si ``nom`` a la forme d'un nom de modèle Ollama (aucun espace ni caractère spécial)."""
    return bool(nom) and len(nom) <= 200 and bool(MOTIF_NOM_MODELE.match(nom)) and ".." not in nom


def est_modele_embedding(nom: str) -> bool:
    """Les modèles d'embedding vectorisent du texte mais ne savent pas discuter."""
    return any(motif in nom.lower() for motif in MOTIFS_EMBEDDING)


@dataclass
class ProgressionTelechargement:
    """Un message d'avancement renvoyé par Ollama pendant le téléchargement d'un modèle."""

    statut: str                      # ex. « pulling manifest », « pulling 6a0746a1ec1a », « success »
    fraction: float | None = None    # 0 à 1 quand la taille est connue


class OllamaIndisponible(RuntimeError):
    """Le serveur Ollama ne répond pas ou a renvoyé une erreur."""


class ClientOllama:
    """Liste les modèles installés et dialogue avec l'un d'eux."""

    def __init__(self, url: str = "http://localhost:11434", delai_s: int = 300) -> None:
        self.url = url.rstrip("/")
        self.delai_s = delai_s

    def lister_modeles(self) -> list[str]:
        """Noms des modèles installés (``GET /api/tags``), triés par ordre alphabétique."""
        try:
            reponse = requests.get(f"{self.url}/api/tags", timeout=5)
            reponse.raise_for_status()
        except requests.RequestException as erreur:
            raise OllamaIndisponible(
                f"Ollama ne répond pas sur {self.url}. Lance l'application Ollama ou `ollama serve`."
            ) from erreur
        modeles = [m["name"] for m in reponse.json().get("models", [])]
        # Les modèles d'embedding ne savent pas discuter : on les écarte.
        return sorted(m for m in modeles if not est_modele_embedding(m))

    def telecharger_modele(self, nom: str) -> Iterator[ProgressionTelechargement]:
        """Ajoute un modèle à Ollama (``POST /api/pull``) et renvoie l'avancement au fil de l'eau.

        Le modèle est cherché dans la bibliothèque d'Ollama (https://ollama.com/library) ;
        un modèle déjà présent est simplement vérifié, sans nouveau téléchargement.

        Args:
            nom: nom du modèle, ex. ``llama3.1:8b`` ou ``mistral``.

        Yields:
            Des :class:`ProgressionTelechargement` ; le dernier a le statut ``success``.

        Raises:
            ValueError: le nom n'a pas la forme d'un nom de modèle.
            OllamaIndisponible: Ollama est arrêté, le modèle n'existe pas, disque plein, etc.
        """
        nom = normaliser_nom_modele(nom)
        if not nom_modele_valide(nom):
            raise ValueError(
                f"« {nom} » n'est pas un nom de modèle valide. Exemples : llama3.1:8b, mistral, qwen2.5:7b."
            )
        try:
            with requests.post(
                f"{self.url}/api/pull", json={"model": nom, "stream": True}, stream=True, timeout=self.delai_s
            ) as reponse:
                if reponse.status_code != 200:
                    raise OllamaIndisponible(self._message_erreur_pull(nom, reponse.text))
                termine = False
                for ligne in reponse.iter_lines():
                    if not ligne:
                        continue
                    morceau = json.loads(ligne)
                    if "error" in morceau:
                        raise OllamaIndisponible(self._message_erreur_pull(nom, morceau["error"]))
                    total, fait = morceau.get("total"), morceau.get("completed")
                    fraction = min(fait / total, 1.0) if total and fait is not None else None
                    statut = morceau.get("status", "")
                    yield ProgressionTelechargement(statut, fraction)
                    if statut == "success":
                        termine = True
                if not termine:
                    raise OllamaIndisponible(f"Le téléchargement de « {nom} » s'est interrompu avant la fin.")
        except requests.RequestException as erreur:
            raise OllamaIndisponible(
                f"Ollama ne répond pas sur {self.url}. Lance l'application Ollama ou `ollama serve`."
            ) from erreur

    @staticmethod
    def _message_erreur_pull(nom: str, detail: str) -> str:
        """Message compréhensible pour les erreurs de téléchargement les plus courantes."""
        texte = (detail or "").strip()
        if "file does not exist" in texte or "not found" in texte.lower():
            return (
                f"Le modèle « {nom} » est introuvable dans la bibliothèque d'Ollama. Vérifie l'orthographe "
                "et l'étiquette sur https://ollama.com/library (ex. llama3.1:8b)."
            )
        return f"Ollama n'a pas pu télécharger « {nom} » : {texte[:300]}"

    def discuter(
        self,
        modele: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
    ) -> Iterator[str]:
        """Envoie la conversation à ``POST /api/chat`` et renvoie la réponse morceau par morceau.

        Args:
            modele: nom d'un modèle installé (ex. ``llama3.2:3b``).
            messages: liste ``{"role": "system"|"user"|"assistant", "content": ...}``.
            temperature: 0 = réponses plus déterministes.

        Yields:
            Les morceaux de texte au fur et à mesure de la génération.
        """
        corps = {
            "model": modele,
            "messages": messages,
            "stream": True,
            "options": {"temperature": temperature},
        }
        try:
            with requests.post(f"{self.url}/api/chat", json=corps, stream=True, timeout=self.delai_s) as reponse:
                if reponse.status_code != 200:
                    raise OllamaIndisponible(f"Ollama a répondu {reponse.status_code} : {reponse.text[:300]}")
                for ligne in reponse.iter_lines():
                    if not ligne:
                        continue
                    morceau = json.loads(ligne)
                    if "error" in morceau:
                        raise OllamaIndisponible(morceau["error"])
                    texte = morceau.get("message", {}).get("content", "")
                    if texte:
                        yield texte
                    if morceau.get("done"):
                        break
        except requests.RequestException as erreur:
            raise OllamaIndisponible(f"Échec de la communication avec Ollama : {erreur}") from erreur

    def repondre(self, modele: str, messages: list[dict[str, str]], temperature: float = 0.2) -> str:
        """Version non diffusée de :meth:`discuter` (pratique dans un notebook)."""
        return "".join(self.discuter(modele, messages, temperature))
