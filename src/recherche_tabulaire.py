"""Interrogation exacte des bases tabulaires à partir d'une question.

La recherche vectorielle est mauvaise pour retrouver un chiffre précis dans
des milliers de lignes presque identiques. On procède donc en deux temps :

1. la recherche vectorielle choisit les **indicateurs** pertinents (sur leur
   fiche : nom, définition, unité) ;
2. ce module repère dans la question les **territoires**, les **années** et le
   **sexe** demandés, puis lit les valeurs exactes avec pandas et les met en
   forme dans un tableau Markdown transmis au modèle de langage.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import pandas as pd

from .chargement_tabulaire import BaseTabulaire
from .modeles import Indicateur, TableauDonnees

QUEBEC = "Ensemble du Québec"

_PREFIXES_TERRITOIRE = re.compile(
    r"^(mrc|rss)\s+(\((ville|agglomeration|administration regionale|comm\. maritime)\)\s+)?(de la |de l'|de |du |des |d')?"
)
# Noms courts trop proches de mots courants pour être détectés seuls
# (« MRC des Sources » ne doit pas être reconnue dans « quelles sources ? »).
_MOTS_COURANTS = {"sources", "moulins", "basques"}

# Formulations usuelles qui ne correspondent à aucun nom officiel.
ALIAS = {
    "quebec": "24",                     # « au Québec » = la province, pas la ville
    "province": "24",
    "ville de quebec": "2403023",
    "agglomeration de quebec": "2403023",
    "lac saint jean": "2402",
    "gaspesie": "2411",
    "chaudiere": "2412",
    "rimouski": "2401010",
    "rouyn": "2408086",
    "vaudreuil": "2416071",
    "beauharnois": "2416070",
    "nicolet": "2417050",
    "hochelaga": "2406908",
    "plateau mont royal": "2406911",
    "outremont": "2406918",
    "ville mont royal": "2406918",
}
_RE_TERRITORIAL = re.compile(r"\b(regions?|mrc|territoires?|quartiers?|secteurs?|rss|villes?)\b")
_RE_ANNEE = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")
_MOTS_CLASSEMENT = (
    "le plus", "la plus", "les plus", "le moins", "la moins", "les moins", "classement",
    "classer", "rang", "palmares", "maximum", "minimum", "plus eleve", "plus faible",
    "plus haut", "plus bas", "compare", "comparaison", "quelle region", "quelles regions",
    "quelle mrc", "quelles mrc",
)


def _minuscules_sans_accents(texte: str) -> str:
    texte = unicodedata.normalize("NFKD", texte)
    texte = "".join(c for c in texte if not unicodedata.combining(c))
    return texte.lower().replace("’", "'").replace("–", "-").replace("—", "-")


def normaliser(texte: str) -> str:
    """Minuscules, sans accents ; tirets remplacés par des espaces, « St » -> « saint ».

    « Saguenay–Lac-Saint-Jean », « saguenay lac st-jean » et
    « Saguenay-Lac-St-Jean » donnent tous « saguenay lac saint jean ».
    """
    texte = _minuscules_sans_accents(texte)
    texte = re.sub(r"[-/]", " ", texte)
    texte = re.sub(r"\b(st|ste)\b\.?", lambda m: "saint" if m.group(1) == "st" else "sainte", texte)
    return re.sub(r"\s+", " ", texte).strip()


# Recherche approximative des territoires (fautes de frappe, espaces)
_LONGUEUR_MIN_APPROX = 6
_MOTS_MAX_TERRITOIRE = 7
_PETITS_MOTS = {
    "a", "au", "aux", "d", "de", "des", "du", "en", "et", "l", "la", "le", "les", "ou", "sur",
    "dans", "pour", "par", "avec", "est", "y", "qu", "que", "quel", "quelle", "quels", "quelles",
}


def _tolerance(longueur: int) -> int:
    """Nombre de fautes acceptées pour un nom collé de cette longueur."""
    return 1 if longueur <= 12 else 2 if longueur <= 20 else 3


def _distance_edition(a: str, b: str, maximum: int) -> int:
    """Distance de Levenshtein, arrêtée dès qu'elle dépasse ``maximum``."""
    precedente = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        courante = [i]
        for j, cb in enumerate(b, 1):
            courante.append(min(precedente[j] + 1, courante[j - 1] + 1, precedente[j - 1] + (ca != cb)))
        if min(courante) > maximum:
            return maximum + 1
        precedente = courante
    return precedente[-1]


@dataclass(frozen=True)
class Filtres:
    """Critères extraits de la question."""

    territoires: tuple[str, ...]   # codes géographiques
    annees: tuple[int, ...]
    sexe: str                      # "total", "feminin", "masculin" ou "tous"
    classement: bool
    corrections: tuple[tuple[str, str], ...] = ()   # (texte saisi, code) des noms corrigés


class AnalyseurQuestion:
    """Repère territoires, années, sexe et demande de classement dans une question."""

    def __init__(self, base: BaseTabulaire) -> None:
        self.base = base
        self._variantes = self._construire_variantes(base.territoires)
        self._variantes_collees = [
            (v.replace(" ", "").replace("'", ""), v, code, prio)
            for v, code, prio in self._variantes
            if len(v.replace(" ", "").replace("'", "")) >= _LONGUEUR_MIN_APPROX
        ]
        # Noms de territoires corrigés lors de la dernière analyse : (texte saisi, code)
        self.corrections: list[tuple[str, str]] = []

    @staticmethod
    def _construire_variantes(territoires: pd.DataFrame) -> list[tuple[str, str, int]]:
        """Liste (variante normalisée, code_geo, priorité), plus longues d'abord.

        Pour chaque territoire : son nom complet et son nom sans préfixe
        (« MRC de », « RSS »…), plus les alias de :data:`ALIAS`. À longueur égale, la priorité départage les homonymes : « Montréal »
        désigne la région administrative plutôt que la RSS ou l'agglomération.
        """
        priorite_niveau = {
            "Région administrative": 0, "Québec": 0, "MRC": 1, "Secteur / quartier": 2,
            "Région sociosanitaire (RSS)": 3, "Ancienne région": 4,
        }
        variantes: list[tuple[str, str, int]] = [(alias, code, -1) for alias, code in ALIAS.items()]
        for code, nom, niveau in territoires.itertuples(index=False):
            prio = priorite_niveau.get(niveau, 5)
            avec_tirets = _PREFIXES_TERRITOIRE.sub("", _minuscules_sans_accents(nom)).strip()
            complet, court = normaliser(nom), normaliser(avec_tirets)
            variantes.append((complet, code, -1))          # nom complet : toujours prioritaire
            if court != complet and len(court) >= 4 and court not in _MOTS_COURANTS:
                variantes.append((court, code, prio))
        return sorted(variantes, key=lambda v: (-len(v[0]), v[2]))

    def territoires(self, question: str) -> list[str]:
        """Codes géographiques mentionnés dans la question (ordre d'apparition).

        Les noms sont d'abord cherchés tels quels (après :func:`normaliser`),
        puis de façon approximative pour tolérer les fautes de frappe et les
        espaces oubliés ou en trop (voir :meth:`_candidats_approximatifs`). Les
        noms corrigés sont notés dans :attr:`corrections`.
        """
        texte = f" {normaliser(question)} "
        candidats: list[tuple[int, int, int, int, str, str]] = []   # (début, fin, distance, priorité, code, variante)
        for variante, code, prio in self._variantes:
            motif = re.compile(rf"(?<!\w){re.escape(variante)}(?!\w)")
            for m in motif.finditer(texte):
                candidats.append((m.start(), m.end(), 0, prio, code, variante))
        candidats += self._candidats_approximatifs(texte)

        # On retient d'abord les passages les plus longs, puis les plus exacts :
        # « saguenay lac saint jan » (approximatif) l'emporte sur « saguenay »
        # (exact mais plus court), sans qu'aucun passage soit utilisé deux fois.
        candidats.sort(key=lambda c: (-(c[1] - c[0]), c[2], c[3]))
        occupe = [False] * len(texte)
        trouves: dict[str, int] = {}   # code -> position dans la question
        self.corrections = []
        for debut, fin, distance, _, code, variante in candidats:
            if any(occupe[debut:fin]):
                continue
            occupe[debut:fin] = [True] * (fin - debut)
            if code not in trouves:
                trouves[code] = debut
                saisi = texte[debut:fin].strip()
                if distance or saisi != variante:
                    self.corrections.append((saisi, code))
        self.corrections.sort(key=lambda c: trouves[c[1]])
        return sorted(trouves, key=trouves.get)

    def _candidats_approximatifs(self, texte: str) -> list[tuple[int, int, int, int, str, str]]:
        """Passages de la question proches d'un nom de territoire.

        Les mots consécutifs de la question sont collés (« bas saint laurant »
        devient « bassaintlaurant ») et comparés aux noms collés, ce qui rend
        les espaces sans importance. La distance d'édition tolérée dépend de la
        longueur du nom : 1 faute jusqu'à 12 lettres, 2 jusqu'à 20, 3 au-delà.
        Garde-fous : noms d'au moins 6 lettres, même première lettre, pas de
        chiffre, et un passage ne commence ni ne finit par un petit mot (« de »,
        « en »…), pour ne pas déborder sur les mots voisins.
        """
        mots = [m for m in re.finditer(r"[a-z0-9']+", texte)]
        candidats = []
        for i in range(len(mots)):
            for j in range(i, min(i + _MOTS_MAX_TERRITOIRE, len(mots))):
                fenetre = mots[i : j + 1]
                if fenetre[0].group() in _PETITS_MOTS or fenetre[-1].group() in _PETITS_MOTS:
                    continue
                colle = "".join(m.group() for m in fenetre).replace("'", "")
                if len(colle) < _LONGUEUR_MIN_APPROX or any(c.isdigit() for c in colle):
                    continue
                for variante_collee, variante, code, prio in self._variantes_collees:
                    tolerance = _tolerance(len(variante_collee))
                    if variante_collee[0] != colle[0] or abs(len(variante_collee) - len(colle)) > tolerance:
                        continue
                    distance = _distance_edition(colle, variante_collee, tolerance)
                    if distance <= tolerance:
                        candidats.append((fenetre[0].start(), fenetre[-1].end(), distance, prio, code, variante))
        return candidats

    @staticmethod
    def annees(question: str) -> list[int]:
        return sorted({int(a) for a in _RE_ANNEE.findall(question)})

    @staticmethod
    def sexe(question: str) -> str:
        texte = normaliser(question)
        femmes = re.search(r"\b(femmes?|feminin|filles?)\b", texte)
        hommes = re.search(r"\b(hommes?|masculin|garcons?)\b", texte)
        if (femmes and hommes) or re.search(r"\b(selon|par) (le )?(sexe|genre)\b", texte):
            return "tous"
        if femmes:
            return "feminin"
        if hommes:
            return "masculin"
        return "total"

    @staticmethod
    def classement(question: str) -> bool:
        """Demande de classement de territoires (« quelle région a le plus… »).

        « les plus » seul ne suffit pas : « les populations les plus à risque »
        est une question qualitative. Il faut aussi un mot de territoire.
        """
        texte = normaliser(question)
        return any(mot in texte for mot in _MOTS_CLASSEMENT) and bool(_RE_TERRITORIAL.search(texte))

    def analyser(self, question: str) -> Filtres:
        territoires = tuple(self.territoires(question))
        return Filtres(
            territoires=territoires,
            annees=tuple(self.annees(question)),
            sexe=self.sexe(question),
            classement=self.classement(question),
            corrections=tuple(self.corrections),
        )


# --------------------------------------------------------------------------
# Extraction et mise en forme
# --------------------------------------------------------------------------

def _formater_nombre(valeur: float, unite: str) -> str:
    if unite in ("(%)",):
        return f"{valeur:.1f} %".replace(".", ",")
    if unite == "($)":
        return f"{valeur:,.0f} $".replace(",", " ")
    if float(valeur).is_integer():
        return f"{valeur:,.0f}".replace(",", " ")
    return f"{valeur:.2f}".replace(".", ",")


def _filtrer_sexe(df: pd.DataFrame, sexe: str) -> pd.DataFrame:
    if sexe == "tous" or df.empty:
        return df
    disponibles = set(df["sexe"])
    voulu = sexe if sexe in disponibles else "total"
    return df[df["sexe"] == voulu]


def _citation(indicateur: Indicateur) -> str:
    return f"Regard 360 – thème {indicateur.theme} ({indicateur.producteur}), fichier {indicateur.fichier}"


def _tableau_markdown(df: pd.DataFrame, indicateur: Indicateur, avec_sexe: bool) -> str:
    colonnes = ["Territoire", "Année"] + (["Sexe"] if avec_sexe else []) + [f"Valeur {indicateur.unite}".strip()]
    lignes = ["| " + " | ".join(colonnes) + " |", "|" + "---|" * len(colonnes)]
    for ligne in df.itertuples(index=False):
        cellules = [ligne.nom, str(ligne.annee)] + ([ligne.sexe] if avec_sexe else [])
        cellules.append(_formater_nombre(ligne.valeur, indicateur.unite))
        lignes.append("| " + " | ".join(cellules) + " |")
    return "\n".join(lignes)


def extraire_tableau(
    base: BaseTabulaire,
    code_indicateur: str,
    filtres: Filtres,
    max_lignes: int = 40,
) -> TableauDonnees | None:
    """Valeurs d'un indicateur pour les territoires/années/sexe demandés.

    Sans territoire nommé, l'ensemble du Québec sert de référence. Avec une
    demande de classement, on renvoie les 5 premiers et 5 derniers
    territoires du même niveau (régions par défaut, MRC si la question en
    parle) pour l'année la plus récente demandée.
    """
    indicateur = base.indicateurs[code_indicateur]
    donnees = base.valeurs[base.valeurs["indicateur"] == code_indicateur]
    donnees = _filtrer_sexe(donnees, filtres.sexe)
    if filtres.annees:
        par_annee = donnees[donnees["annee"].isin(filtres.annees)]
        donnees = par_annee if not par_annee.empty else donnees   # année absente : on montre ce qui existe

    if filtres.classement:
        return _classement(base, indicateur, donnees, filtres)

    codes = list(filtres.territoires) or [base.territoires.loc[base.territoires["nom"] == QUEBEC, "code_geo"].iloc[0]]
    if filtres.territoires and QUEBEC not in base.territoires.set_index("code_geo").loc[codes, "nom"].tolist():
        codes.append(base.territoires.loc[base.territoires["nom"] == QUEBEC, "code_geo"].iloc[0])  # point de comparaison
    selection = donnees[donnees["code_geo"].isin(codes)].copy()
    if selection.empty:
        return None
    selection["ordre"] = selection["code_geo"].map({c: i for i, c in enumerate(codes)})
    selection = selection.sort_values(["ordre", "annee", "sexe"]).tail(max_lignes)

    titre = f"{indicateur.nom} {indicateur.unite}"
    markdown = (
        f"**{titre}**\n\n"
        f"{_valeurs_demandees(selection, filtres, indicateur)}"
        f"{_tableau_markdown(selection, indicateur, filtres.sexe == 'tous')}\n\n"
        f"Définition : {indicateur.definition.splitlines()[0]}\n"
        f"Source : {_citation(indicateur)}"
    )
    return TableauDonnees(indicateur=indicateur, markdown=markdown, nb_lignes=len(selection), titre=titre)


def _valeurs_demandees(selection: pd.DataFrame, filtres: Filtres, indicateur: Indicateur) -> str:
    """Phrase explicite pour chaque territoire et année demandés.

    Les petits modèles recopient mieux une phrase toute faite qu'une cellule
    de tableau : « Bas-Saint-Laurent, 2016 : 68 700 $ ».
    """
    if not filtres.territoires or not filtres.annees:
        return ""
    lignes = selection[selection["code_geo"].isin(filtres.territoires) & selection["annee"].isin(filtres.annees)]
    if lignes.empty:
        return ""
    phrases = [
        f"- VALEUR DEMANDÉE – {indicateur.nom}, {l.nom}, {l.annee}"
        + (f", {l.sexe}" if filtres.sexe == "tous" else "")
        + f" : **{_formater_nombre(l.valeur, indicateur.unite)}**"
        for l in lignes.itertuples(index=False)
    ]
    return "\n".join(phrases) + "\n\n"


def _classement(
    base: BaseTabulaire, indicateur: Indicateur, donnees: pd.DataFrame, filtres: Filtres, n: int = 5
) -> TableauDonnees | None:
    if donnees.empty:
        return None
    niveaux = base.territoires.set_index("code_geo")["niveau"]
    niveaux_cites = {niveaux[c] for c in filtres.territoires}
    niveau = "MRC" if "MRC" in niveaux_cites else next(iter(niveaux_cites), "Région administrative")
    annee = donnees["annee"].max()
    sel = donnees[(donnees["annee"] == annee) & (donnees["code_geo"].map(niveaux) == niveau)]
    sel = sel[sel["sexe"] == sel["sexe"].iloc[0]] if not sel.empty else sel
    if sel.empty:
        return None
    sel = sel.sort_values("valeur", ascending=False)
    extrait = pd.concat([sel.head(n), sel.tail(n)]).drop_duplicates()

    titre = f"Classement ({niveau}, {annee}) – {indicateur.nom} {indicateur.unite}"
    markdown = (
        f"**{titre}** : {n} plus élevés puis {n} plus faibles sur {len(sel)} territoires\n\n"
        f"{_tableau_markdown(extrait, indicateur, False)}\n\n"
        f"Source : {_citation(indicateur)}"
    )
    return TableauDonnees(indicateur=indicateur, markdown=markdown, nb_lignes=len(extrait), titre=titre)


# --------------------------------------------------------------------------
# Choix des indicateurs : sens (vecteurs) + mots exacts (lexical)
# --------------------------------------------------------------------------

# Abréviations des codes d'indicateurs (ex. revtot_apres_moy_fam_eco)
_ABREVIATIONS = {
    "rev": "revenu", "revtot": "revenu total", "apres": "apres impot", "moy": "moyen",
    "fam": "famille", "eco": "economique", "mono": "monoparentale", "enf": "enfant",
    "pop": "population", "tx": "proportion", "txe": "taux", "emp": "emploi", "trans": "transfert",
    "gouv": "gouvernemental", "logmen": "menage", "recens": "recensement", "pers": "personne",
}
_MOTS_VIDES = {
    "le", "la", "les", "de", "des", "du", "d", "l", "un", "une", "et", "en", "au", "aux", "a", "par",
    "pour", "dans", "sur", "est", "quel", "quelle", "quels", "quelles", "ce", "cette", "qui", "que",
    "partir", "base", "donnees", "donnee", "selon", "avec", "sans", "plus", "ou", "son", "sa", "ses",
    "tous", "toutes", "type", "total",
}
POIDS_LEXICAL = 0.5


def _jetons(texte: str) -> set[str]:
    """Mots significatifs, normalisés et ramenés au singulier (s/x final retiré)."""
    mots = re.findall(r"[a-z0-9]+", normaliser(texte).replace("'", " "))
    singuliers = {m[:-1] if len(m) > 4 and m[-1] in "sx" else m for m in mots}
    return {m for m in singuliers if m not in _MOTS_VIDES and len(m) > 1}


def texte_lexical(indicateur: Indicateur) -> set[str]:
    """Jetons du nom de l'indicateur et de son code (abréviations développées)."""
    code = " ".join(_ABREVIATIONS.get(p, p) for p in re.sub(r"(\d+)(plus|a)", r"\1 ", indicateur.code).split("_"))
    return _jetons(f"{indicateur.nom} {code}")


def part_mots(question: str, texte: str) -> float:
    """Part des mots significatifs de ``texte`` présents dans la question (0 à 1)."""
    mots = _jetons(texte)
    return len(mots & _jetons(question)) / len(mots) if mots else 0.0


def score_lexical(question: str, indicateur: Indicateur) -> float:
    """Part des mots de l'indicateur présents dans la question (0 à 1)."""
    mots_indicateur = texte_lexical(indicateur)
    if not mots_indicateur:
        return 0.0
    return len(mots_indicateur & _jetons(question)) / len(mots_indicateur)


def classer_indicateurs(
    question: str, distances: dict[str, float], base: BaseTabulaire
) -> list[tuple[str, float]]:
    """Classe les indicateurs par score hybride décroissant.

    score = similarité cosinus (1 - distance) + POIDS_LEXICAL × score lexical.
    La recherche vectorielle seule confond facilement des indicateurs voisins
    (revenu des familles / revenu des personnes / montant des transferts) ;
    les mots exacts de la question (« famille », « après impôt », « moyen »)
    départagent.
    """
    scores = {
        code: (1 - distance) + POIDS_LEXICAL * score_lexical(question, base.indicateurs[code])
        for code, distance in distances.items()
        if code in base.indicateurs
    }
    return sorted(scores.items(), key=lambda t: t[1], reverse=True)


_RE_QUANTITATIF = re.compile(
    r"\b(combien|nombre|nb|taux|proportion|pourcentage|part|moyenne?|median|revenu|valeur|population|"
    r"chiffre|statistique|indicateur|evolution|variation|ratio|indice|coefficient)\b"
)


def est_question_chiffree(question: str, filtres: Filtres) -> bool:
    """Vrai si la question attend probablement une valeur (étape « plateforme Shiny »)."""
    return bool(
        filtres.territoires or filtres.annees or filtres.classement or "%" in question
        or _RE_QUANTITATIF.search(normaliser(question))
    )
