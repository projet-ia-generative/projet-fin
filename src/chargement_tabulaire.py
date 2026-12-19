"""Lecture des bases tabulaires Regard 360 (CSV).

Particularité de ces fichiers : chaque en-tête de colonne contient, entre
crochets, toute la fiche de l'indicateur :

    "pop [Nom de l'indicateur=Nombre de personnes; Unité=(nb); Définition ...;
    Découpage geographique=...; Années disponibles=...; Producteur des données=...;
    Source des données=...]"

Ces en-têtes sont entre guillemets, contiennent des points-virgules et
s'étalent sur plusieurs lignes. Ouvert dans un éditeur, le fichier semble
donc utiliser « des points-virgules en haut et des virgules en bas » : en
réalité, le séparateur est partout la virgule, et les points-virgules font
partie du texte des en-têtes. Un lecteur CSV standard (pandas) le lit
correctement ; :func:`lire_csv` vérifie tout de même le résultat et essaie
le point-virgule si la virgule échoue.

Les fichiers JSONL du dossier contiennent exactement les mêmes lignes (une
ligne JSON par enregistrement, avec les mêmes clés) : seuls les CSV sont lus.
"""

from __future__ import annotations

import hashlib
import html
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .modeles import Indicateur

journal = logging.getLogger(__name__)

COLONNES_CLES = ("code_geo", "nom", "annee", "sexe")

_CLES_META = {
    "Nom de l'indicateur": "nom",
    "Unité": "unite",
    "Définition de l'indicateur": "definition",
    "Découpage geographique": "decoupage",
    "Années disponibles": "annees",
    "Producteur des données": "producteur",
    "Source des données": "source",
}
_RE_ENTETE = re.compile(r"^\s*(?P<code>[^\[\]]+?)\s*\[(?P<meta>.*)\]\s*$", re.DOTALL)
_RE_DECOUPE_META = re.compile(
    r";\s*(?=(?:" + "|".join(re.escape(c) for c in _CLES_META) + r")=)"
)
_RE_THEME = re.compile(r"thème\s+(.+?)\s*,\s*\(", re.IGNORECASE)


# --------------------------------------------------------------------------
# En-têtes
# --------------------------------------------------------------------------

def _nettoyer_html(texte: str) -> str:
    """Retire le HTML léger (``<br>``, ``&bull;``) des définitions."""
    texte = re.sub(r"<br\s*/?>", "\n", texte, flags=re.IGNORECASE)
    texte = re.sub(r"</?[a-z][^>]*>", "", texte, flags=re.IGNORECASE)
    texte = html.unescape(texte).replace("\r", "")
    texte = re.sub(r"[ \t]+", " ", texte)
    texte = re.sub(r"\n\s*\n+", "\n", texte)
    return texte.strip().rstrip(";").strip()


def parser_entete(entete: str, fichier: str = "") -> Indicateur:
    """Transforme un en-tête « code [clé=valeur; ...] » en :class:`Indicateur`.

    Un en-tête sans crochets donne un indicateur dont seul le code est connu.
    """
    correspondance = _RE_ENTETE.match(entete)
    if not correspondance:
        code = entete.strip()
        return Indicateur(code, code, "", "", "", "", "", "", fichier, "")

    code = correspondance["code"].strip()
    champs = {v: "" for v in _CLES_META.values()}
    for morceau in _RE_DECOUPE_META.split(correspondance["meta"]):
        cle, _, valeur = morceau.partition("=")
        attribut = _CLES_META.get(cle.strip())
        if attribut:
            champs[attribut] = _nettoyer_html(valeur)

    theme = _RE_THEME.search(champs["source"])
    return Indicateur(
        code=code,
        fichier=fichier,
        theme=theme.group(1).strip() if theme else "",
        **champs,
    )


# --------------------------------------------------------------------------
# Lecture des fichiers
# --------------------------------------------------------------------------

def lire_csv(chemin: Path) -> pd.DataFrame:
    """Lit un CSV Regard 360 en détectant le séparateur.

    Raises:
        ValueError: si aucun séparateur ne donne les colonnes attendues.
    """
    for separateur in (",", ";"):
        try:
            df = pd.read_csv(chemin, sep=separateur, encoding="utf-8-sig", dtype={0: str})
        except pd.errors.ParserError:
            continue
        codes = [str(c).split("[")[0].strip() for c in df.columns]
        if len(codes) > len(COLONNES_CLES) and codes[0] == "code_geo":
            return df
    raise ValueError(f"Format de CSV non reconnu : {chemin.name}")


def _empreinte(chemin: Path) -> str:
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


def niveau_geographique(code_geo: str, nom: str) -> str:
    """Déduit le niveau géographique à partir du code (ex. 2402 = région)."""
    code = str(code_geo)
    if code in ("24", "924"):
        return "Québec"
    if code.startswith("924"):
        return "Région sociosanitaire (RSS)"
    if "(ancienne)" in nom:
        return "Ancienne région"
    if len(code) == 4:
        return "Région administrative"
    if (code.startswith("2406") and code[4] == "9") or (code.startswith("2413") and code[4] == "8"):
        return "Secteur / quartier"   # quartiers de Montréal (24069xx), secteurs de Laval (24138xx)
    if len(code) == 7:
        return "MRC"
    return "Autre"


@dataclass
class BaseTabulaire:
    """Ensemble des données tabulaires, en format long.

    Attributes:
        valeurs: une ligne par (territoire, année, sexe, indicateur) avec la valeur.
        indicateurs: fiche de chaque indicateur, par code.
        territoires: une ligne par territoire (code, nom, niveau).
    """

    valeurs: pd.DataFrame
    indicateurs: dict[str, Indicateur] = field(default_factory=dict)
    territoires: pd.DataFrame = field(default_factory=pd.DataFrame)

    def annees(self, code: str) -> list[int]:
        sel = self.valeurs[self.valeurs["indicateur"] == code]
        return sorted(sel["annee"].unique().tolist())


def charger_bases_tabulaires(dossier: Path) -> BaseTabulaire:
    """Lit tous les CSV d'un dossier et les assemble en format long.

    Les fichiers identiques octet pour octet (ex. ``Bd_revenu`` et
    ``Bd_revenu_rang_ra``) ne sont lus qu'une fois.
    """
    morceaux: list[pd.DataFrame] = []
    indicateurs: dict[str, Indicateur] = {}
    deja_vus: dict[str, str] = {}

    for chemin in sorted(dossier.glob("*.csv")):
        empreinte = _empreinte(chemin)
        if empreinte in deja_vus:
            journal.warning("%s est identique à %s : ignoré.", chemin.name, deja_vus[empreinte])
            continue
        deja_vus[empreinte] = chemin.name

        brut = lire_csv(chemin)
        fiches = [parser_entete(c, chemin.name) for c in brut.columns]
        brut.columns = [f.code for f in fiches]
        for fiche in fiches:
            if fiche.code not in COLONNES_CLES:
                indicateurs.setdefault(fiche.code, fiche)

        long = brut.melt(id_vars=list(COLONNES_CLES), var_name="indicateur", value_name="valeur")
        long = long.dropna(subset=["valeur"])
        long["fichier"] = chemin.name
        morceaux.append(long)
        journal.info("%s : %d lignes, %d indicateurs", chemin.name, len(brut), len(fiches) - 4)

    if not morceaux:
        raise FileNotFoundError(f"Aucun CSV trouvé dans {dossier}")

    valeurs = pd.concat(morceaux, ignore_index=True)
    valeurs["code_geo"] = valeurs["code_geo"].astype(str)
    valeurs["annee"] = valeurs["annee"].astype(int)
    valeurs["valeur"] = pd.to_numeric(valeurs["valeur"], errors="coerce")
    valeurs = valeurs.dropna(subset=["valeur"])

    territoires = valeurs[["code_geo", "nom"]].drop_duplicates("code_geo").reset_index(drop=True)
    territoires["niveau"] = [niveau_geographique(c, n) for c, n in territoires.itertuples(index=False)]

    return BaseTabulaire(valeurs=valeurs, indicateurs=indicateurs, territoires=territoires)
