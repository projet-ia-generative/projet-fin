"""Conversations sauvegardées sur le disque de l'usager.

Chaque conversation est un fichier JSON dans ``stockage/conversations/``
(un fichier par conversation : une écriture ratée n'abîme jamais les autres).
L'usager peut en créer, les reprendre, les archiver (elles quittent la liste
principale sans être perdues), les désarchiver et les supprimer.

Utilisation ::

    depot = DepotConversations(Path("stockage/conversations"))
    conv = depot.creer()
    conv.ajouter_echange("Taux de chômage ?", "6,1 %", contexte)
    depot.enregistrer(conv)
    depot.lister()                 # conversations actives, la plus récente d'abord
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .modeles import Contexte, contexte_depuis_dict, contexte_vers_dict

journal = logging.getLogger(__name__)

TITRE_PAR_DEFAUT = "Nouvelle conversation"
LONGUEUR_TITRE = 60
DUREE_CORBEILLE_S = 7 * 24 * 3600   # une conversation supprimée reste récupérable 7 jours


def _maintenant() -> str:
    return datetime.now().isoformat(timespec="seconds")


def titre_depuis_question(question: str) -> str:
    """Titre court tiré de la première question (coupé au mot près)."""
    texte = " ".join(question.split())
    if len(texte) <= LONGUEUR_TITRE:
        return texte or TITRE_PAR_DEFAUT
    coupe = texte[:LONGUEUR_TITRE].rsplit(" ", 1)[0]
    return f"{coupe}…"


@dataclass
class Conversation:
    """Une conversation : métadonnées et messages (``role``, ``content``, ``contexte`` facultatif)."""

    identifiant: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    titre: str = TITRE_PAR_DEFAUT
    creee_le: str = field(default_factory=_maintenant)
    modifiee_le: str = field(default_factory=_maintenant)
    archivee: bool = False
    messages: list[dict[str, Any]] = field(default_factory=list)

    @property
    def est_vide(self) -> bool:
        return not self.messages

    def ajouter_echange(self, question: str, reponse: str, contexte: Contexte | None = None, **extra: Any) -> None:
        """Ajoute une question et sa réponse ; la première question donne le titre."""
        if self.est_vide and self.titre == TITRE_PAR_DEFAUT:
            self.titre = titre_depuis_question(question)
        self.messages.append({"role": "user", "content": question})
        message = {"role": "assistant", "content": reponse, "contexte": contexte, **extra}
        self.messages.append(message)
        self.modifiee_le = _maintenant()

    def historique_llm(self) -> list[dict[str, str]]:
        """Messages sans contexte, au format attendu par le modèle."""
        return [{"role": m["role"], "content": m["content"]} for m in self.messages]

    # -- JSON -----------------------------------------------------------------

    def vers_dict(self) -> dict[str, Any]:
        messages = []
        for message in self.messages:
            copie = dict(message)
            if isinstance(copie.get("contexte"), Contexte):
                copie["contexte"] = contexte_vers_dict(copie["contexte"])
            messages.append(copie)
        return {
            "identifiant": self.identifiant, "titre": self.titre, "creee_le": self.creee_le,
            "modifiee_le": self.modifiee_le, "archivee": self.archivee, "messages": messages,
        }

    @classmethod
    def depuis_dict(cls, donnees: dict[str, Any]) -> Conversation:
        messages = []
        for message in donnees.get("messages", []):
            copie = dict(message)
            if isinstance(copie.get("contexte"), dict):
                copie["contexte"] = contexte_depuis_dict(copie["contexte"])
            messages.append(copie)
        return cls(
            identifiant=donnees["identifiant"],
            titre=donnees.get("titre", TITRE_PAR_DEFAUT),
            creee_le=donnees.get("creee_le", _maintenant()),
            modifiee_le=donnees.get("modifiee_le", _maintenant()),
            archivee=bool(donnees.get("archivee", False)),
            messages=messages,
        )


class DepotConversations:
    """Lecture et écriture des conversations dans un dossier."""

    def __init__(self, dossier: Path) -> None:
        self.dossier = Path(dossier)

    def _chemin(self, identifiant: str) -> Path:
        if not re.fullmatch(r"[0-9a-zA-Z_-]+", identifiant):   # pas de « ../ » dans un nom de fichier
            raise ValueError(f"Identifiant de conversation invalide : {identifiant!r}")
        return self.dossier / f"{identifiant}.json"

    def creer(self) -> Conversation:
        """Nouvelle conversation, en mémoire : elle n'est écrite qu'au premier échange."""
        return Conversation()

    def enregistrer(self, conversation: Conversation) -> None:
        """Écriture atomique : fichier temporaire puis remplacement."""
        self.dossier.mkdir(parents=True, exist_ok=True)
        chemin = self._chemin(conversation.identifiant)
        temporaire = chemin.with_suffix(".tmp")
        temporaire.write_text(json.dumps(conversation.vers_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(temporaire, chemin)

    def charger(self, identifiant: str) -> Conversation | None:
        chemin = self._chemin(identifiant)
        if not chemin.exists():
            return None
        try:
            return Conversation.depuis_dict(json.loads(chemin.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, KeyError, TypeError) as erreur:
            journal.warning("Conversation illisible %s : %s", chemin.name, erreur)
            return None

    def lister(self, archivees: bool = False) -> list[Conversation]:
        """Conversations actives (ou archivées), la plus récemment modifiée d'abord."""
        if not self.dossier.exists():
            return []
        conversations = [self.charger(chemin.stem) for chemin in self.dossier.glob("*.json")]
        retenues = [c for c in conversations if c is not None and c.archivee == archivees]
        return sorted(retenues, key=lambda c: c.modifiee_le, reverse=True)

    def archiver(self, identifiant: str, archivee: bool = True) -> None:
        conversation = self.charger(identifiant)
        if conversation is not None:
            conversation.archivee = archivee
            self.enregistrer(conversation)

    def renommer(self, identifiant: str, titre: str) -> None:
        conversation = self.charger(identifiant)
        if conversation is not None and titre.strip():
            conversation.titre = titre.strip()[:120]
            self.enregistrer(conversation)

    @property
    def corbeille(self) -> Path:
        return self.dossier / "corbeille"

    def supprimer(self, identifiant: str) -> None:
        """Place la conversation dans la corbeille (récupérable avec :meth:`restaurer`).

        Les conversations restées plus de 7 jours dans la corbeille sont
        effacées pour de bon à cette occasion.
        """
        chemin = self._chemin(identifiant)
        if chemin.exists():
            self.corbeille.mkdir(parents=True, exist_ok=True)
            destination = self.corbeille / chemin.name
            os.replace(chemin, destination)
            os.utime(destination)   # date de mise à la corbeille
        self._vider_corbeille(DUREE_CORBEILLE_S)

    def restaurer(self, identifiant: str) -> bool:
        """Annule une suppression ; renvoie vrai si la conversation a été retrouvée."""
        source = self.corbeille / self._chemin(identifiant).name
        if not source.exists():
            return False
        os.replace(source, self._chemin(identifiant))
        return True

    def _vider_corbeille(self, age_max_s: float) -> None:
        if not self.corbeille.exists():
            return
        limite = time.time() - age_max_s
        for chemin in self.corbeille.glob("*.json"):
            if chemin.stat().st_mtime < limite:
                chemin.unlink(missing_ok=True)
