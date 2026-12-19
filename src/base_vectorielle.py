"""Accès à la base vectorielle ChromaDB (création, ajout, recherche)."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from pathlib import Path

import chromadb
import chromadb.errors
from chromadb.api.models.Collection import Collection
from tqdm import tqdm

from .embeddings import FournisseurEmbedding
from .modeles import Extrait, Fragment

journal = logging.getLogger(__name__)

TAILLE_LOT_INDEXATION = 64


def interroger(collection: Collection, essais: int = 3, **parametres):
    """``collection.query`` avec quelques nouvelles tentatives.

    Juste après une indexation, Chroma (1.x) peut ne pas avoir encore écrit
    l'index HNSW sur le disque et lever « Error creating hnsw segment reader:
    Nothing found on disk ». L'erreur disparaît à la tentative suivante.
    """
    for essai in range(1, essais + 1):
        try:
            return collection.query(**parametres)
        except chromadb.errors.InternalError as erreur:
            if essai == essais or "hnsw segment reader" not in str(erreur):
                raise
            journal.debug("Chroma pas encore prêt (%s), nouvel essai.", erreur)
            time.sleep(0.2 * essai)


def ouvrir_client(dossier: Path) -> chromadb.ClientAPI:
    """Ouvre (ou crée) la base Chroma persistante dans ``dossier``."""
    dossier.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(dossier))


def obtenir_collection(
    client: chromadb.ClientAPI,
    nom: str,
    fournisseur: FournisseurEmbedding | None = None,
    reinitialiser: bool = False,
) -> Collection:
    """Renvoie la collection ``nom`` (distance cosinus), en la recréant si demandé.

    Les vecteurs sont toujours fournis par notre code : Chroma n'utilise pas
    sa propre fonction d'embedding.
    """
    if reinitialiser:
        try:
            client.delete_collection(nom)
            journal.info("Collection %s supprimée.", nom)
        except Exception:  # la collection n'existait pas
            pass
    metadonnees = {"hnsw:space": "cosine"}
    if fournisseur is not None:
        metadonnees.update({"embedding_fournisseur": fournisseur.nom, "embedding_modele": fournisseur.modele})
    return client.get_or_create_collection(nom, metadata=metadonnees, embedding_function=None)


def _identifiants_existants(collection: Collection, identifiants: Sequence[str]) -> set[str]:
    existants: set[str] = set()
    for i in range(0, len(identifiants), 500):
        existants.update(collection.get(ids=list(identifiants[i : i + 500]), include=[])["ids"])
    return existants


def ajouter_fragments(
    collection: Collection,
    fragments: Sequence[Fragment],
    fournisseur: FournisseurEmbedding,
    taille_lot: int = TAILLE_LOT_INDEXATION,
) -> int:
    """Vectorise et ajoute les fragments absents de la collection.

    Les fragments déjà indexés (même identifiant) sont ignorés : si
    l'indexation est interrompue, il suffit de la relancer pour reprendre.

    Returns:
        Le nombre de fragments ajoutés.
    """
    existants = _identifiants_existants(collection, [f.identifiant for f in fragments])
    a_faire = [f for f in fragments if f.identifiant not in existants]
    if existants:
        journal.info("%d fragments déjà indexés, %d à ajouter.", len(existants), len(a_faire))

    for i in tqdm(range(0, len(a_faire), taille_lot), desc=collection.name, unit="lot"):
        lot = a_faire[i : i + taille_lot]
        collection.add(
            ids=[f.identifiant for f in lot],
            documents=[f.texte for f in lot],
            embeddings=fournisseur.vectoriser_documents([f.texte for f in lot]),
            metadatas=[f.metadonnees for f in lot],
        )
    return len(a_faire)


def rechercher(collection: Collection, vecteur: list[float], k: int) -> list[Extrait]:
    """Renvoie les ``k`` fragments les plus proches du vecteur de la question."""
    if collection.count() == 0:
        return []
    resultat = interroger(collection,
        query_embeddings=[vecteur],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    extraits = []
    for texte, meta, distance in zip(
        resultat["documents"][0], resultat["metadatas"][0], resultat["distances"][0], strict=True
    ):
        extraits.append(
            Extrait(
                texte=texte,
                source=str(meta.get("titre") or meta.get("source", "")),
                page=str(meta.get("page", "")),
                distance=float(distance),
                type=str(meta.get("type", "")),
            )
        )
    return extraits


def rechercher_identifiants(collection: Collection, vecteur: list[float], k: int) -> list[tuple[str, float]]:
    """Variante de :func:`rechercher` qui renvoie (identifiant, distance)."""
    if collection.count() == 0:
        return []
    resultat = interroger(collection,
        query_embeddings=[vecteur], n_results=min(k, collection.count()), include=["distances"]
    )
    return list(zip(resultat["ids"][0], resultat["distances"][0], strict=True))
