"""Client de la plateforme Shiny Regard 360 (https://regard360.shinyapps.io/plateforme/).

Une application Shiny n'expose pas d'API REST : la page dialogue avec le
serveur R par une connexion websocket propre à shinyapps.io. Plutôt que de
réimplémenter ce protocole (fragile), on pilote la vraie page avec un
navigateur Chromium **invisible** (Playwright), exactement comme le ferait un
usager, mais par programme.

Rétro-ingénierie de l'onglet « Bibliothèque » :

========================  ===============================================
Élément de la page        Rôle
========================  ===============================================
``#theme`` (selectize)    12 thèmes (Démographie, Logement, Emploi…)
``#ind`` (selectize)      indicateurs du thème choisi (mis à jour par le serveur)
``#ra`` (selectize)       territoire : Ensemble du Québec ou une des 17 régions
``#range`` (selectize)    année (sans effet sur le tableau, qui montre toutes les années)
``#table_ra`` (DataTable) tableau « Territoire × années » : la région et ses MRC
                          (ou toutes les régions si « Ensemble du Québec »)
``#definition``           définition de l'indicateur
========================  ===============================================

Les fonctions JavaScript injectées sont dans ``src/regard360.js``.

Playwright (mode synchrone) exige que tous les appels viennent du même fil
d'exécution ; Streamlit, lui, exécute chaque interaction dans un fil
différent. Toutes les opérations passent donc par un exécuteur à un seul fil.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

journal = logging.getLogger(__name__)

URL_PLATEFORME = "https://regard360.shinyapps.io/plateforme/"
FICHIER_JS = Path(__file__).with_name("regard360.js")
QUEBEC = "Ensemble du Québec"


def _demarrer_playwright():
    from playwright.sync_api import sync_playwright

    if sys.platform != "win32":
        return sync_playwright().start()

    obtenir_politique = getattr(asyncio, "get_event_loop_policy", None)
    definir_politique = getattr(asyncio, "set_event_loop_policy", None)
    politique_proactor = getattr(asyncio, "WindowsProactorEventLoopPolicy", None)
    if obtenir_politique is None or definir_politique is None or politique_proactor is None:
        return sync_playwright().start()

    politique = obtenir_politique()
    if isinstance(politique, politique_proactor):
        return sync_playwright().start()

    # Playwright launches its driver as a subprocess; Windows Selector loops
    # (often used by Jupyter) do not support subprocess transports.
    definir_politique(politique_proactor())
    try:
        return sync_playwright().start()
    finally:
        definir_politique(politique)


class ErreurShiny(RuntimeError):
    """La plateforme est injoignable, a changé de structure ou n'a pas répondu à temps."""


@dataclass(frozen=True)
class IndicateurShiny:
    """Un indicateur tel que listé dans les menus de la plateforme."""

    theme: str
    nom: str

    @property
    def identifiant(self) -> str:
        return f"shiny::{self.theme}::{self.nom}"

    @property
    def unite(self) -> str:
        """Unité entre parenthèses à la fin du nom : « Taux de chômage (%) » -> « % »."""
        correspondance = re.search(r"\(([^()]*)\)\s*$", self.nom)
        return correspondance.group(1) if correspondance else ""

    def description(self) -> str:
        return f"Thème : {self.theme}. Indicateur : {self.nom}."


@dataclass
class ResultatShiny:
    """Tableau renvoyé par la plateforme pour un indicateur et une région."""

    indicateur: IndicateurShiny
    region: str
    tableau: pd.DataFrame            # colonnes : Territoire, puis une par année
    definition: str = ""
    annees: list[str] = field(default_factory=list)


def _sans_accents(texte: str) -> str:
    texte = unicodedata.normalize("NFKD", texte)
    return "".join(c for c in texte if not unicodedata.combining(c)).lower()


class ClientRegard360:
    """Pilote la plateforme dans un Chromium invisible.

    Exemple ::

        client = ClientRegard360()
        resultat = client.interroger("Emploi, occupation et revenu",
                                     "Revenu moyen après impôt  –  Familles ($)",
                                     "Bas-Saint-Laurent")
        resultat.tableau
    """

    def __init__(
        self, url: str = URL_PLATEFORME, delai_s: int = 45, visible: bool = False, chemin_navigateur: str | None = None
    ) -> None:
        self.url = url
        self.chemin_navigateur = chemin_navigateur   # None = Chromium installé par Playwright
        self.delai_ms = delai_s * 1000
        self.visible = visible
        self._executeur = ThreadPoolExecutor(max_workers=1, thread_name_prefix="regard360")
        self._playwright: Any = None
        self._navigateur: Any = None
        self._page: Any = None

    # -- Exécution dans le fil dédié ------------------------------------------

    def _executer(self, fonction, *args):
        """Exécute ``fonction`` dans le fil Playwright et renvoie son résultat."""
        return self._executeur.submit(fonction, *args).result()

    def _demarrer(self) -> None:
        """Lance Chromium et ouvre la plateforme (si ce n'est pas déjà fait)."""
        if self._page is not None:
            try:
                if self._js("!!(window.__r360 && window.__r360.connecte())"):
                    return
            except Exception:  # page fermée ou plantée : on en rouvre une
                pass
            journal.info("Session Shiny expirée : réouverture de la page.")
        if self._navigateur is None:
            self._lancer_navigateur()
        if self._page is not None:
            try:
                self._page.close()
            except Exception:
                pass
        journal.info("Ouverture de %s", self.url)
        self._page = self._navigateur.new_page(locale="fr-CA")
        try:
            self._page.goto(self.url, timeout=self.delai_ms)
            # La session Shiny est prête quand le menu des thèmes est rempli.
            self._page.wait_for_function(
                "() => window.Shiny && Shiny.shinyapp && Shiny.shinyapp.isConnected()"
                " && $('#theme')[0] && $('#theme')[0].selectize"
                " && Object.keys($('#theme')[0].selectize.options).length > 0",
                timeout=self.delai_ms,
            )
            self._page.evaluate(FICHIER_JS.read_text(encoding="utf-8"))
            # Attendre la fin du calcul initial des sorties
            self._page.wait_for_timeout(1500)
        except Exception as erreur:
            self._page = None
            raise ErreurShiny(f"La plateforme Regard 360 ne répond pas : {erreur}") from erreur

    def _lancer_navigateur(self) -> None:
        """Démarre Playwright puis Chromium ; en cas d'échec, tout est remis à zéro.

        Sans cette remise à zéro, un premier échec (Chromium absent) laissait
        ``_playwright`` rempli et ``_navigateur`` vide : l'appel suivant
        plantait sur ``None.new_page`` au lieu de donner une erreur claire.
        """
        try:
            if self._playwright is None:
                self._playwright = _demarrer_playwright()
        except ImportError as erreur:
            raise ErreurShiny(
                "Playwright n'est pas installé : lance `pip install -r requirements.txt` "
                "puis `python -m playwright install chromium`."
            ) from erreur
        except Exception as erreur:
            self._playwright = None
            raise ErreurShiny(f"Impossible de démarrer Playwright : {erreur}") from erreur
        try:
            self._navigateur = self._playwright.chromium.launch(
                headless=not self.visible, executable_path=self.chemin_navigateur
            )
        except Exception as erreur:
            self._navigateur = None
            try:
                self._playwright.stop()
            except Exception:
                pass
            self._playwright = None
            message = str(erreur)
            if "Executable doesn't exist" in message or "playwright install" in message:
                raise ErreurShiny(
                    "Chromium n'est pas installé pour Playwright : lance "
                    "`python -m playwright install chromium` dans le .venv, puis relance l'application."
                ) from erreur
            raise ErreurShiny(f"Chromium n'a pas pu démarrer : {message.splitlines()[0] if message else erreur!r}") from erreur

    def _js(self, expression: str, *args):
        return self._page.evaluate(expression, *args) if args else self._page.evaluate(expression)

    def _choisir(self, champ: str, valeur: str) -> None:
        ok = self._js(
            "([c, v, d]) => window.__r360.choisir(c, v, d)", [champ, valeur, self.delai_ms]
        )
        if not ok:
            if not self._js("window.__r360.connecte()"):
                raise ErreurShiny(f"Connexion Shiny perdue pendant la mise à jour de {champ} = {valeur}.")
            journal.warning("Délai dépassé en attendant la mise à jour de %s = %s", champ, valeur)

    # -- Opérations (fil Playwright) --------------------------------------------

    def _catalogue(self) -> list[IndicateurShiny]:
        self._demarrer()
        indicateurs: list[IndicateurShiny] = []
        for theme in self._js("window.__r360.options('theme')"):
            self._choisir("theme", theme)
            noms = self._js("window.__r360.options('ind')")
            indicateurs.extend(IndicateurShiny(theme, nom) for nom in noms)
            journal.info("Thème %s : %d indicateurs", theme, len(noms))
        return indicateurs

    def _interroger(self, indicateur: IndicateurShiny, region: str) -> ResultatShiny:
        self._demarrer()
        try:
            self._choisir("theme", indicateur.theme)
            self._choisir("ind", indicateur.nom)
            regions = self._js("window.__r360.options('ra')")
            territoire = region if region in regions else QUEBEC
            if territoire not in regions:
                raise ErreurShiny(
                    f"Aucun territoire correspondant à {region!r} n'est disponible. "
                    f"Options reçues : {regions!r}"
                )
            self._choisir("ra", territoire)
            brut = self._js("(d) => window.__r360.tableau(d)", self.delai_ms)
            definition = self._js("window.__r360.definition()")
        except Exception as erreur:
            self._page = None   # on repartira d'une page neuve au prochain appel
            raise ErreurShiny(f"Échec de la lecture de la plateforme : {erreur}") from erreur

        entetes = [e or "rang" for e in brut["entetes"]]
        tableau = pd.DataFrame(brut["lignes"], columns=entetes).drop(columns=["rang"], errors="ignore")
        annees = [c for c in tableau.columns if c != "Territoire"]
        return ResultatShiny(indicateur, region, tableau, definition, annees)

    def _fermer(self) -> None:
        if self._navigateur is not None:
            self._navigateur.close()
        if self._playwright is not None:
            self._playwright.stop()
        self._page = self._navigateur = self._playwright = None

    # -- API publique -------------------------------------------------------------

    def catalogue(self) -> list[IndicateurShiny]:
        """Liste de tous les (thème, indicateur) de la Bibliothèque (environ 1 min)."""
        return self._executer(self._catalogue)

    def interroger(self, indicateur: IndicateurShiny, region: str = QUEBEC) -> ResultatShiny:
        """Tableau de l'indicateur pour une région administrative (ou tout le Québec)."""
        return self._executer(self._interroger, indicateur, region)

    def fermer(self) -> None:
        self._executer(self._fermer)
        self._executeur.shutdown(wait=False)


# --------------------------------------------------------------------------
# Catalogue en cache et mise en forme
# --------------------------------------------------------------------------

def enregistrer_catalogue(indicateurs: list[IndicateurShiny], chemin: Path) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    donnees = [{"theme": i.theme, "nom": i.nom} for i in indicateurs]
    chemin.write_text(json.dumps(donnees, ensure_ascii=False, indent=1), encoding="utf-8")


def charger_catalogue(chemin: Path) -> list[IndicateurShiny]:
    if not chemin.exists():
        return []
    return [IndicateurShiny(d["theme"], d["nom"]) for d in json.loads(chemin.read_text(encoding="utf-8"))]


def _formater(valeur: Any, unite: str) -> str:
    if valeur is None or (isinstance(valeur, float) and pd.isna(valeur)) or valeur == "":
        return "–"
    if not isinstance(valeur, (int, float)):
        return str(valeur)
    if unite == "$":
        return f"{valeur:,.0f} $".replace(",", " ")
    if unite == "%":
        return f"{valeur:.1f} %".replace(".", ",")
    if float(valeur).is_integer():
        return f"{valeur:,.0f}".replace(",", " ")
    return f"{valeur:.2f}".replace(".", ",")


def lignes_pour_territoires(resultat: ResultatShiny, territoires: list[str]) -> pd.DataFrame:
    """Lignes du tableau dont le territoire correspond à l'un des noms donnés."""
    cibles = {_sans_accents(t) for t in territoires}
    masque = resultat.tableau["Territoire"].map(lambda t: _sans_accents(str(t)) in cibles)
    return resultat.tableau[masque]


def formater_resultat(resultat: ResultatShiny, territoires: list[str], annees: list[int]) -> str:
    """Tableau Markdown + ligne « VALEUR DEMANDÉE » pour le modèle de langage."""
    unite = resultat.indicateur.unite
    colonnes_annees = [a for a in resultat.annees if not annees or int(re.sub(r"\D", "", a) or 0) in annees]
    colonnes_annees = colonnes_annees or resultat.annees

    noms = list(dict.fromkeys(territoires + [QUEBEC]))
    selection = lignes_pour_territoires(resultat, noms)
    if selection.empty:
        selection = resultat.tableau.head(25)

    phrases = []
    for ligne in lignes_pour_territoires(resultat, territoires).itertuples(index=False):
        valeurs = dict(zip(resultat.tableau.columns, ligne))
        for annee in colonnes_annees:
            phrases.append(
                f"- VALEUR DEMANDÉE – {resultat.indicateur.nom}, {valeurs['Territoire']}, {annee} : "
                f"**{_formater(valeurs[annee], unite)}**"
            )

    entete = "| Territoire | " + " | ".join(colonnes_annees) + " |"
    separateur = "|---|" + "---|" * len(colonnes_annees)
    corps = [
        "| " + " | ".join([str(l["Territoire"])] + [_formater(l[a], unite) for a in colonnes_annees]) + " |"
        for _, l in selection.iterrows()
    ]
    definition = resultat.definition.splitlines()[0] if resultat.definition else ""
    return (
        f"**{resultat.indicateur.nom}** (plateforme Regard 360, thème {resultat.indicateur.theme})\n\n"
        + ("\n".join(phrases) + "\n\n" if phrases else "")
        + "\n".join([entete, separateur, *corps])
        + (f"\n\nDéfinition : {definition}" if definition else "")
        + f"\nSource : ÉCOBES – Plateforme Regard 360, Bibliothèque, thème {resultat.indicateur.theme} ({URL_PLATEFORME})"
    )
