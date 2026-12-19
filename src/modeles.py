"""Structures de données partagées par tous les modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Fragment:
    """Morceau de texte prêt à être vectorisé puis stocké dans Chroma.

    ``identifiant`` est déterministe (source + page + rang) : relancer
    l'indexation permet donc de reprendre là où elle s'est arrêtée.
    """

    identifiant: str
    texte: str
    metadonnees: dict[str, str | int | float] = field(default_factory=dict)


@dataclass(frozen=True)
class Extrait:
    """Résultat d'une recherche dans la base vectorielle."""

    texte: str
    source: str
    page: str
    distance: float
    type: str = "pdf"

    @property
    def reference(self) -> str:
        if self.type == "web":
            return f"{self.source} – {self.page}"
        return f"{self.source}, p. {self.page}" if self.page else self.source


@dataclass(frozen=True)
class Indicateur:
    """Métadonnées d'une colonne d'une base tabulaire Regard 360."""

    code: str
    nom: str
    unite: str
    definition: str
    decoupage: str
    annees: str
    producteur: str
    source: str
    fichier: str
    theme: str

    def description(self) -> str:
        """Texte vectorisé pour retrouver l'indicateur à partir d'une question."""
        return (
            f"Indicateur : {self.nom} (code {self.code}).\n"
            f"Thème : {self.theme}. Unité : {self.unite}.\n"
            f"Définition : {self.definition}\n"
            f"Années disponibles : {self.annees}. Découpage : {self.decoupage}.\n"
            f"Producteur : {self.producteur}."
        )


@dataclass
class TableauDonnees:
    """Valeurs chiffrées transmises au modèle.

    ``source`` vaut ``"shiny"`` (plateforme Regard 360 en ligne) ou ``"csv"``
    (bases tabulaires locales) ; ``indicateur`` est alors un
    ``IndicateurShiny`` ou un :class:`Indicateur`.
    """

    indicateur: Any
    markdown: str
    nb_lignes: int
    titre: str = ""
    source: str = "csv"


@dataclass
class EtapeRaffinement:
    """Une itération Self-Refine : la version relue et la critique qu'elle a reçue."""

    iteration: int
    brouillon: str
    critique: str
    valide: bool   # vrai si la critique n'a demandé aucune correction


@dataclass
class Contexte:
    """Tout ce que la recherche a trouvé pour une question donnée."""

    question: str
    extraits: list[Extrait] = field(default_factory=list)
    tableaux: list[TableauDonnees] = field(default_factory=list)
    territoires: list[str] = field(default_factory=list)
    etapes: list[str] = field(default_factory=list)   # trace de la cascade, pour l'interface
    question_chiffree: bool = False
    raffinement: list[EtapeRaffinement] = field(default_factory=list)   # trace Self-Refine

    @property
    def utilise_web(self) -> bool:
        return any(e.type == "web" for e in self.extraits)

    @property
    def origine(self) -> str:
        """Résumé lisible de la provenance des informations."""
        parties = []
        sources = {t.source for t in self.tableaux}
        if "shiny" in sources:
            parties.append("plateforme Regard 360 (en ligne)")
        if "csv" in sources:
            parties.append("bases de données locales")
        types = {e.type for e in self.extraits}
        if "pdf" in types:
            parties.append("documents PDF")
        if "web" in types:
            parties.append("recherche web")
        return " + ".join(parties) if parties else "aucune source trouvée"


# -- Sérialisation JSON (conversations sauvegardées, cache de réponses) --------


def _indicateur_vers_dict(indicateur: Any) -> dict[str, Any]:
    if indicateur is None:
        return {}
    from dataclasses import asdict, is_dataclass

    champs = asdict(indicateur) if is_dataclass(indicateur) else {"nom": str(indicateur)}
    return {"classe": type(indicateur).__name__, **champs}


def _indicateur_depuis_dict(donnees: dict[str, Any]) -> Any:
    donnees = dict(donnees or {})
    classe = donnees.pop("classe", "")
    try:
        if classe == "Indicateur":
            return Indicateur(**donnees)
        if classe == "IndicateurShiny":
            from .shiny_regard360 import IndicateurShiny   # import local : évite une dépendance circulaire

            return IndicateurShiny(**donnees)
    except TypeError:   # champs modifiés depuis la sauvegarde : on garde le dictionnaire
        pass
    return donnees or None


def contexte_vers_dict(contexte: Contexte) -> dict[str, Any]:
    """Contexte -> dictionnaire JSON (pour l'écrire sur disque)."""
    return {
        "question": contexte.question,
        "extraits": [vars(e).copy() for e in contexte.extraits],
        "tableaux": [
            {"indicateur": _indicateur_vers_dict(t.indicateur), "markdown": t.markdown,
             "nb_lignes": t.nb_lignes, "titre": t.titre, "source": t.source}
            for t in contexte.tableaux
        ],
        "territoires": list(contexte.territoires),
        "etapes": list(contexte.etapes),
        "question_chiffree": contexte.question_chiffree,
        "raffinement": [vars(r).copy() for r in contexte.raffinement],
    }


def contexte_depuis_dict(donnees: dict[str, Any]) -> Contexte:
    """Inverse de :func:`contexte_vers_dict`."""
    return Contexte(
        question=donnees.get("question", ""),
        extraits=[Extrait(**e) for e in donnees.get("extraits", [])],
        tableaux=[
            TableauDonnees(indicateur=_indicateur_depuis_dict(t.get("indicateur")), markdown=t["markdown"],
                           nb_lignes=t.get("nb_lignes", 0), titre=t.get("titre", ""), source=t.get("source", "csv"))
            for t in donnees.get("tableaux", [])
        ],
        territoires=list(donnees.get("territoires", [])),
        etapes=list(donnees.get("etapes", [])),
        question_chiffree=bool(donnees.get("question_chiffree", False)),
        raffinement=[EtapeRaffinement(**r) for r in donnees.get("raffinement", [])],
    )
