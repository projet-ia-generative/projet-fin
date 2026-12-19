"""Construction de l'index vectoriel (à lancer une fois, puis à chaque ajout de données).

Usage, depuis la racine du projet :

    python -m src.indexation                  # indexe PDF + fiches d'indicateurs
    python -m src.indexation --reinitialiser  # repart de zéro
    python -m src.indexation --seulement pdf  # PDF uniquement
    python -m src.indexation --seulement shiny --rafraichir-catalogue  # relit la plateforme

Trois collections Chroma sont créées :

* ``documents_<fournisseur>`` : fragments de texte des PDF ;
* ``indicateurs_<fournisseur>`` : une fiche par indicateur des bases
  tabulaires (nom, définition, unité…). Les valeurs, elles, ne sont pas
  vectorisées : elles sont lues directement dans les CSV au moment de la
  question (voir ``recherche_tabulaire.py``) ;
* ``shiny_<fournisseur>`` : un élément par (thème, indicateur) de la
  plateforme Regard 360 en ligne. Le catalogue est lu une fois sur la
  plateforme (environ 1 min) et gardé dans ``stockage/catalogue_regard360.json``.

L'indexation peut être interrompue (Ctrl+C) et relancée : les fragments
déjà présents sont ignorés.
"""

from __future__ import annotations

import argparse
import logging
import time

from .base_vectorielle import ajouter_fragments, obtenir_collection, ouvrir_client
from .chargement_pdf import charger_tous_les_pdf
from .chargement_tabulaire import charger_bases_tabulaires
from .config import Configuration, charger_configuration
from .embeddings import creer_fournisseur
from .modeles import Fragment
from .shiny_regard360 import ClientRegard360, ErreurShiny, charger_catalogue, enregistrer_catalogue

journal = logging.getLogger("indexation")


def fragments_indicateurs(config: Configuration) -> list[Fragment]:
    """Une fiche vectorisable par indicateur des bases tabulaires."""
    base = charger_bases_tabulaires(config.chemins.dossier_tabulaire)
    return [
        Fragment(
            identifiant=f"indicateur::{code}",
            texte=fiche.description(),
            metadonnees={"type": "indicateur", "code": code, "source": fiche.fichier, "titre": fiche.nom},
        )
        for code, fiche in base.indicateurs.items()
    ]


def fragments_shiny(config: Configuration, rafraichir: bool = False) -> list[Fragment]:
    """Un fragment par indicateur de la plateforme (catalogue lu en ligne au besoin)."""
    chemin = config.fichier_catalogue_shiny
    catalogue = [] if rafraichir else charger_catalogue(chemin)
    if not catalogue:
        client = ClientRegard360(config.shiny.url, config.shiny.delai_s, config.shiny.visible)
        try:
            catalogue = client.catalogue()
        finally:
            client.fermer()
        enregistrer_catalogue(catalogue, chemin)
        journal.info("Catalogue de la plateforme : %d indicateurs -> %s", len(catalogue), chemin)
    return [
        Fragment(
            identifiant=i.identifiant,
            texte=i.description(),
            metadonnees={"type": "shiny", "theme": i.theme, "nom": i.nom, "source": "Plateforme Regard 360"},
        )
        for i in catalogue
    ]


def indexer(
    config: Configuration,
    reinitialiser: bool = False,
    seulement: str | None = None,
    rafraichir_catalogue: bool = False,
) -> None:
    """Construit ou complète les deux collections."""
    fournisseur = creer_fournisseur(config.embedding)
    client = ouvrir_client(config.chemins.dossier_chroma)
    journal.info("Embeddings : %s (%s) – index : %s", fournisseur.nom, fournisseur.modele, config.chemins.dossier_chroma)

    if seulement in (None, "tabulaire"):
        fiches = fragments_indicateurs(config)
        collection = obtenir_collection(client, config.nom_collection_indicateurs, fournisseur, reinitialiser)
        ajoutes = ajouter_fragments(collection, fiches, fournisseur)
        journal.info("Indicateurs : %d ajoutés, %d au total.", ajoutes, collection.count())

    if seulement in (None, "shiny") and config.shiny.actif:
        try:
            fiches = fragments_shiny(config, rafraichir_catalogue)
            collection = obtenir_collection(client, config.nom_collection_shiny, fournisseur, reinitialiser)
            ajoutes = ajouter_fragments(collection, fiches, fournisseur)
            journal.info("Plateforme Regard 360 : %d ajoutés, %d au total.", ajoutes, collection.count())
        except ErreurShiny as erreur:
            journal.warning("Plateforme Regard 360 ignorée : %s", erreur)

    if seulement in (None, "pdf"):
        debut = time.perf_counter()
        fragments = charger_tous_les_pdf(
            config.chemins.dossier_pdf, config.decoupage.taille, config.decoupage.chevauchement
        )
        journal.info("%d fragments PDF extraits en %.0f s.", len(fragments), time.perf_counter() - debut)
        collection = obtenir_collection(client, config.nom_collection_documents, fournisseur, reinitialiser)
        ajoutes = ajouter_fragments(collection, fragments, fournisseur)
        journal.info("Documents : %d ajoutés, %d au total.", ajoutes, collection.count())


def main() -> None:
    parser = argparse.ArgumentParser(description="Construit l'index vectoriel du RAG Regard 360.")
    parser.add_argument("--reinitialiser", action="store_true", help="supprime et recrée les collections")
    parser.add_argument("--seulement", choices=["pdf", "tabulaire", "shiny"], help="n'indexe qu'un type de source")
    parser.add_argument(
        "--rafraichir-catalogue", action="store_true", help="relit la liste des indicateurs sur la plateforme"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")
    indexer(charger_configuration(), args.reinitialiser, args.seulement, args.rafraichir_catalogue)


if __name__ == "__main__":
    main()
