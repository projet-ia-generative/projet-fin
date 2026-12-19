"""Extraction et nettoyage du texte des PDF, puis découpage en fragments."""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path

import pymupdf

from .decoupage import decouper_texte
from .modeles import Fragment

journal = logging.getLogger(__name__)

LONGUEUR_MIN_PAGE = 50          # pages plus courtes = pages vides ou de garde
PART_PAGES_ENTETE = 0.5         # une ligne présente sur >50 % des pages = en-tête/pied
LONGUEUR_MAX_ENTETE = 120

_RE_PAGES_A_IGNORER = re.compile(
    r"^\s*(table des mati[eè]res|bibliographie|r[ée]f[ée]rences bibliographiques|liste des r[ée]f[ée]rences)\b",
    re.IGNORECASE | re.MULTILINE,
)


def titre_depuis_nom(nom_fichier: str) -> str:
    """Transforme ``INSPQ_2026_RoleDeterminant.pdf`` en ``INSPQ 2026 – Role Determinant``."""
    base = Path(nom_fichier).stem
    morceaux = base.split("_")
    titre = re.sub(r"(?<=[a-zàâçéèêëîïôûù])(?=[A-ZÀÂÇÉÈÊËÎÏÔÛÙ])", " ", morceaux[-1])
    prefixe = " ".join(morceaux[:-1])
    return f"{prefixe} – {titre}" if prefixe else titre


def _nettoyer(texte: str) -> str:
    """Recolle les mots coupés en fin de ligne et normalise les espaces."""
    texte = texte.replace("­", "")                  # trait d'union conditionnel
    texte = re.sub(r"(\w)-\n(\w)", r"\1\2", texte)        # mot-\ncoupé -> motcoupé
    texte = re.sub(r"[ \t ]+", " ", texte)
    texte = re.sub(r" *\n *", "\n", texte)
    texte = re.sub(r"\n{3,}", "\n\n", texte)
    return texte.strip()


def _lignes_repetees(pages: list[str]) -> set[str]:
    """Repère les en-têtes et pieds de page répétés sur la majorité des pages."""
    if len(pages) < 4:
        return set()
    compte: Counter[str] = Counter()
    for texte in pages:
        lignes = {ligne.strip() for ligne in texte.splitlines()}
        compte.update(l for l in lignes if 0 < len(l) <= LONGUEUR_MAX_ENTETE)
    seuil = PART_PAGES_ENTETE * len(pages)
    return {ligne for ligne, n in compte.items() if n >= seuil}


def extraire_pages(chemin: Path) -> list[dict]:
    """Extrait le texte nettoyé de chaque page utile d'un PDF.

    Returns:
        Une liste de dictionnaires ``{"texte", "source", "page"}`` (page numérotée à partir de 1).
    """
    with pymupdf.open(chemin) as doc:
        bruts = [page.get_text() for page in doc]

    repetees = _lignes_repetees(bruts)
    pages = []
    for numero, brut in enumerate(bruts, start=1):
        lignes = [l for l in brut.splitlines() if l.strip() not in repetees]
        texte = _nettoyer("\n".join(lignes))
        if len(texte) < LONGUEUR_MIN_PAGE:
            continue
        if _RE_PAGES_A_IGNORER.search(texte[:300]):
            continue
        pages.append({"texte": texte, "source": chemin.name, "page": numero})

    if not pages:
        journal.warning("Aucun texte extrait de %s (PDF scanné ? l'OCR n'est pas géré).", chemin.name)
    return pages


def fragments_pdf(chemin: Path, taille: int = 1000, chevauchement: int = 150) -> list[Fragment]:
    """Extrait un PDF et le découpe en fragments prêts à indexer."""
    titre = titre_depuis_nom(chemin.name)
    fragments: list[Fragment] = []
    for page in extraire_pages(chemin):
        for rang, morceau in enumerate(decouper_texte(page["texte"], taille, chevauchement)):
            fragments.append(
                Fragment(
                    identifiant=f"pdf::{chemin.name}::p{page['page']}::c{rang}",
                    texte=morceau,
                    metadonnees={
                        "type": "pdf",
                        "source": chemin.name,
                        "titre": titre,
                        "page": page["page"],
                    },
                )
            )
    return fragments


def charger_tous_les_pdf(dossier: Path, taille: int = 1000, chevauchement: int = 150) -> list[Fragment]:
    """Découpe tous les PDF d'un dossier (ordre alphabétique)."""
    fragments: list[Fragment] = []
    for chemin in sorted(dossier.glob("*.pdf")):
        morceaux = fragments_pdf(chemin, taille, chevauchement)
        journal.info("%s : %d fragments", chemin.name, len(morceaux))
        fragments.extend(morceaux)
    return fragments
