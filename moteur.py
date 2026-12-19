"""Moteur RAG : de la question de l'usager à la réponse sourcée.

Pour chaque question, la récupération suit une **cascade** :

1. **Plateforme Regard 360 en ligne** (``src/shiny_regard360.py``), si la
   question attend un chiffre : on choisit le thème et l'indicateur les plus
   proches, on règle les menus de l'application Shiny et on lit le tableau.
2. **Bases locales** : si la plateforme n'a pas répondu, valeurs exactes des
   CSV (``src/recherche_tabulaire.py``) ; dans tous les cas, extraits des PDF
   les plus proches (littérature, interprétation).
3. **Recherche web** (``src/recherche_web.py``) : seulement si ni données ni
   extraits pertinents n'ont été trouvés.

Puis **génération** : la question, l'historique et le contexte sont envoyés
au modèle Ollama choisi par l'usager. Pour une question **qualitative** à
laquelle les bases locales répondent, la génération suit la boucle
**Self-Refine** : brouillon, autocritique du modèle, puis réponse corrigée
(nombre d'itérations : ``SELF_REFINE_ITERATIONS`` dans ``.env``).

**Cache** (``src/cache_reponses.py``) : avant toute recherche, l'interface
demande :meth:`MoteurRAG.chercher_en_cache` ; une question d'exemple de la page
d'accueil, ou une question similaire (mêmes territoires et années), est alors
servie immédiatement. :meth:`MoteurRAG.precharger_cache` prépare ces réponses
en arrière-plan au démarrage.

Utilisation rapide (notebook ou console) ::

    from moteur import MoteurRAG
    moteur = MoteurRAG()
    texte, contexte = moteur.poser_question("Taux de chômage au Saguenay en 2021 ?", modele="llama3.2")
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator
from functools import cached_property

from src.cache_reponses import CacheReponses, EntreeCache
from src.base_vectorielle import interroger, obtenir_collection, ouvrir_client, rechercher, rechercher_identifiants
from src.chargement_tabulaire import BaseTabulaire, charger_bases_tabulaires
from src.config import Configuration, charger_configuration
from src.embeddings import FournisseurEmbedding, creer_fournisseur
from src.modeles import Contexte, EtapeRaffinement, Extrait, TableauDonnees
from src.ollama_client import ClientOllama
from src.prompts import (
    construire_messages,
    construire_messages_correction,
    construire_messages_critique,
    critique_valide,
)
from src.recherche_tabulaire import (
    QUEBEC,
    AnalyseurQuestion,
    Filtres,
    classer_indicateurs,
    est_question_chiffree,
    extraire_tableau,
    part_mots,
)
from src.recherche_web import ErreurWeb, rechercher_web
from src.shiny_regard360 import (
    ClientRegard360,
    ErreurShiny,
    IndicateurShiny,
    formater_resultat,
    lignes_pour_territoires,
)

journal = logging.getLogger(__name__)

NB_MESSAGES_HISTORIQUE = 6   # 3 échanges question/réponse
MOTS_QUESTION_COURTE = 8     # en dessous, on considère une question de suivi
MARGE_INDICATEURS = 0.10     # écart de score toléré par rapport au meilleur indicateur
K_DOCUMENTS_QUESTION_CHIFFREE = 2
POIDS_LEXICAL_SHINY = 0.5

# Phrase imposée par la consigne 5 quand le web a servi ; les petits modèles la
# recopient parfois à tort. Retirée des réponses mémorisées sans recherche web.
MENTION_WEB = re.compile(r"^\s*«?\s*Cette information ne figure pas dans les bases de données d.ÉCOBES[^\n]*\n*")

# Questions proposées sur la page d'accueil ; leurs réponses sont préparées en
# arrière-plan et servies depuis le cache.
QUESTIONS_EXEMPLES = [
    "Quel est le revenu moyen après impôt des familles au Bas-Saint-Laurent en 2016 ?",
    "Quelles régions ont le revenu moyen le plus élevé ?",
    "Quels sont les principaux enjeux de logement vécus par les aînés ?",
    "Quel est le taux de chômage au Saguenay–Lac-Saint-Jean en 2021 ?",
]


Suivi = Callable[[str], None]   # reçoit un message d'avancement (affiché en direct par l'interface)


def _annoncer(suivi: Suivi | None, message: str) -> None:
    if suivi is not None:
        suivi(message)


class IndexVide(RuntimeError):
    """L'index vectoriel n'a pas encore été construit."""


class MoteurRAG:
    """Regroupe les ressources (index, données, clients) chargées une seule fois."""

    def __init__(self, config: Configuration | None = None) -> None:
        self.config = config or charger_configuration()
        self.ollama = ClientOllama(self.config.ollama.url, self.config.ollama.delai_s)

    # -- Ressources chargées à la première utilisation -----------------------

    @cached_property
    def fournisseur(self) -> FournisseurEmbedding:
        return creer_fournisseur(self.config.embedding)

    @cached_property
    def _client_chroma(self):
        return ouvrir_client(self.config.chemins.dossier_chroma)

    @cached_property
    def collection_documents(self):
        return obtenir_collection(self._client_chroma, self.config.nom_collection_documents)

    @cached_property
    def collection_indicateurs(self):
        return obtenir_collection(self._client_chroma, self.config.nom_collection_indicateurs)

    @cached_property
    def collection_shiny(self):
        return obtenir_collection(self._client_chroma, self.config.nom_collection_shiny)

    @cached_property
    def client_shiny(self) -> ClientRegard360:
        parametres = self.config.shiny
        return ClientRegard360(parametres.url, parametres.delai_s, parametres.visible)

    @cached_property
    def base(self) -> BaseTabulaire:
        return charger_bases_tabulaires(self.config.chemins.dossier_tabulaire)

    @cached_property
    def analyseur(self) -> AnalyseurQuestion:
        return AnalyseurQuestion(self.base)

    @cached_property
    def cache(self) -> CacheReponses:
        parametres = self.config.cache
        return CacheReponses(self.config.chemins.fichier_cache, parametres.seuil_similarite, parametres.duree_vie_h)

    def etat_index(self) -> dict[str, int]:
        """Nombre d'éléments indexés dans chaque collection."""
        return {
            "documents": self.collection_documents.count(),
            "indicateurs": self.collection_indicateurs.count(),
            "plateforme": self.collection_shiny.count(),
        }

    # -- Récupération -----------------------------------------------------------

    @staticmethod
    def _requete_de_recherche(question: str, historique: list[dict[str, str]]) -> str:
        """Pour une question de suivi courte (« et en 2016 ? »), on y ajoute la question précédente."""
        if len(question.split()) >= MOTS_QUESTION_COURTE:
            return question
        precedentes = [m["content"] for m in historique if m["role"] == "user"]
        return f"{precedentes[-1]} {question}" if precedentes else question

    def recuperer(
        self,
        question: str,
        historique: list[dict[str, str]] | None = None,
        k: int | None = None,
        suivi: Suivi | None = None,
    ) -> Contexte:
        """Cascade plateforme Shiny -> bases locales -> web ; renvoie un :class:`Contexte`.

        ``suivi`` reçoit au fil de l'eau l'étape en cours puis son résultat.
        """
        historique = historique or []
        if self.collection_documents.count() + self.collection_indicateurs.count() == 0:
            raise IndexVide("L'index est vide : lance d'abord `python -m src.indexation`.")

        requete = self._requete_de_recherche(question, historique)
        _annoncer(suivi, "Analyse de la question (territoires, années, indicateur)…")
        vecteur = self.fournisseur.vectoriser_question(requete)
        filtres = self.analyseur.analyser(requete)
        noms = self.base.territoires.set_index("code_geo")["nom"]
        contexte = Contexte(question=question, territoires=[noms[c] for c in filtres.territoires])
        for saisi, code in filtres.corrections:
            contexte.etapes.append(f"Territoire corrigé : « {saisi} » compris comme {noms[code]}")
            _annoncer(suivi, contexte.etapes[-1])
        chiffree = est_question_chiffree(requete, filtres)
        contexte.question_chiffree = chiffree

        # 1. Plateforme Regard 360 en ligne
        if chiffree and self.config.shiny.actif:
            _annoncer(suivi, "Interrogation de la plateforme Regard 360 en ligne…")
            tableau = self._etape_shiny(requete, vecteur, filtres, contexte)
            if tableau:
                contexte.tableaux.append(tableau)
            _annoncer(suivi, contexte.etapes[-1])

        # 2. Bases locales : CSV (si la plateforme n'a rien donné) puis PDF
        if chiffree and not contexte.tableaux:
            _annoncer(suivi, "Lecture des bases de données locales d'ÉCOBES (CSV)…")
            contexte.tableaux.extend(self._etape_csv(requete, vecteur, filtres))
            contexte.etapes.append(
                f"Bases locales (CSV) : {len(contexte.tableaux)} tableau(x)"
                if contexte.tableaux else "Bases locales (CSV) : rien de pertinent"
            )
            _annoncer(suivi, contexte.etapes[-1])

        k_documents = k or self.config.recherche.k_documents
        if contexte.tableaux and filtres.territoires and filtres.annees:
            k_documents = min(k_documents, K_DOCUMENTS_QUESTION_CHIFFREE)
        _annoncer(suivi, "Recherche dans les rapports et documents PDF…")
        extraits = rechercher(self.collection_documents, vecteur, k_documents)
        pertinents = [e for e in extraits if e.distance <= self.config.recherche.seuil_document]
        contexte.extraits = extraits
        contexte.etapes.append(
            f"Documents PDF : {len(pertinents)} extrait(s) sous le seuil de pertinence "
            f"(meilleure distance {extraits[0].distance:.2f})" if extraits else "Documents PDF : index vide"
        )
        _annoncer(suivi, contexte.etapes[-1])

        # 3. Recherche web, en dernier recours : ni données ni extrait pertinent
        if not contexte.tableaux and not pertinents and self.config.web.actif:
            _annoncer(suivi, "Rien de pertinent dans les bases d'ÉCOBES : recherche sur le web…")
            contexte.extraits += self._etape_web(requete, contexte)
            _annoncer(suivi, contexte.etapes[-1])
        return contexte

    # -- Étapes de la cascade -------------------------------------------------

    def _meilleur_indicateur_shiny(self, requete: str, vecteur: list[float]) -> tuple[IndicateurShiny, float] | None:
        """Indicateur de la plateforme le plus proche : similarité + mots exacts."""
        if self.collection_shiny.count() == 0:
            return None
        resultat = interroger(
            self.collection_shiny,
            query_embeddings=[vecteur], n_results=min(20, self.collection_shiny.count()),
            include=["metadatas", "distances"],
        )
        candidats = []
        for meta, distance in zip(resultat["metadatas"][0], resultat["distances"][0], strict=True):
            indicateur = IndicateurShiny(meta["theme"], meta["nom"])
            score = (1 - distance) + POIDS_LEXICAL_SHINY * part_mots(requete, indicateur.nom)
            candidats.append((score, indicateur))
        score, indicateur = max(candidats, key=lambda c: c[0])
        return indicateur, score

    def _region_shiny(self, filtres: Filtres) -> str:
        """Région administrative à choisir dans le menu « Territoire » de la plateforme."""
        territoires = self.base.territoires.set_index("code_geo")
        for code in filtres.territoires:
            niveau = territoires.loc[code, "niveau"]
            if niveau == "Région administrative":
                return territoires.loc[code, "nom"]
            if niveau in ("MRC", "Secteur / quartier") and code[:4] in territoires.index:
                return territoires.loc[code[:4], "nom"]        # région parente (2401007 -> 2401)
            if niveau == "Région sociosanitaire (RSS)" and "24" + code[3:] in territoires.index:
                return territoires.loc["24" + code[3:], "nom"]  # 92402 -> 2402
        return QUEBEC   # le tableau « Ensemble du Québec » liste toutes les régions

    def _etape_shiny(self, requete: str, vecteur: list[float], filtres: Filtres, contexte: Contexte) -> TableauDonnees | None:
        choix = self._meilleur_indicateur_shiny(requete, vecteur)
        if choix is None:
            contexte.etapes.append("Plateforme Regard 360 : catalogue non indexé (python -m src.indexation --seulement shiny)")
            return None
        indicateur, score = choix
        if score < self.config.shiny.score_min:
            contexte.etapes.append(f"Plateforme Regard 360 : aucun indicateur assez proche (meilleur : {indicateur.nom}, score {score:.2f})")
            return None
        region = self._region_shiny(filtres)
        try:
            resultat = self.client_shiny.interroger(indicateur, region)
        except ErreurShiny as erreur:
            contexte.etapes.append(f"Plateforme Regard 360 : indisponible ({erreur})")
            return None
        if contexte.territoires and lignes_pour_territoires(resultat, contexte.territoires).empty:
            contexte.etapes.append(f"Plateforme Regard 360 : {indicateur.nom} – territoire absent du tableau")
            return None
        contexte.etapes.append(f"Plateforme Regard 360 : {indicateur.theme} › {indicateur.nom} › {region} (score {score:.2f})")
        markdown = formater_resultat(resultat, contexte.territoires, list(filtres.annees))
        return TableauDonnees(indicateur=indicateur, markdown=markdown, nb_lignes=len(resultat.tableau),
                              titre=indicateur.nom, source="shiny")

    def _etape_csv(self, requete: str, vecteur: list[float], filtres: Filtres) -> list[TableauDonnees]:
        parametres = self.config.recherche
        demande_explicite = bool(filtres.territoires or filtres.classement)
        # Tous les indicateurs (48) sont notés : distance vectorielle + mots exacts.
        distances = {
            identifiant.removeprefix("indicateur::"): distance
            for identifiant, distance in rechercher_identifiants(
                self.collection_indicateurs, vecteur, self.collection_indicateurs.count()
            )
        }
        classes = classer_indicateurs(requete, distances, self.base)
        meilleur = classes[0][1] if classes else 0.0
        tableaux = []
        for code, score in classes[: parametres.k_indicateurs]:
            # Retenu s'il est très proche de la question, ou, quand la question
            # nomme un territoire ou demande un classement, s'il est presque
            # aussi bien noté que le meilleur indicateur.
            proche = distances[code] <= parametres.seuil_indicateur
            presque_meilleur = demande_explicite and score >= meilleur - MARGE_INDICATEURS
            if not (proche or presque_meilleur):
                continue
            tableau = extraire_tableau(self.base, code, filtres, parametres.max_lignes_tableau)
            if tableau:
                tableaux.append(tableau)
        return tableaux

    def _etape_web(self, requete: str, contexte: Contexte) -> list[Extrait]:
        try:
            resultats = rechercher_web(requete, self.config.web.k)
        except ErreurWeb as erreur:
            contexte.etapes.append(f"Recherche web : échec ({erreur})")
            return []
        contexte.etapes.append(f"Recherche web : {len(resultats)} résultat(s)")
        return resultats

    # -- Génération ---------------------------------------------------------------

    def repondre_en_continu(
        self,
        question: str,
        modele: str,
        historique: list[dict[str, str]] | None = None,
        temperature: float | None = None,
        k: int | None = None,
        suivi: Suivi | None = None,
    ) -> tuple[Iterator[str], Contexte]:
        """Récupère le contexte puis renvoie un générateur de texte (pour Streamlit)."""
        historique = (historique or [])[-NB_MESSAGES_HISTORIQUE:]
        contexte = self.recuperer(question, historique, k, suivi)
        messages = construire_messages(question, contexte, historique)
        temperature = self.config.ollama.temperature if temperature is None else temperature
        if self._doit_raffiner(contexte):
            flux = self._self_refine(question, modele, messages, contexte, temperature, suivi)
        else:
            _annoncer(suivi, "Rédaction de la réponse…")
            flux = self.ollama.discuter(modele, messages, temperature)
        return flux, contexte

    def _doit_raffiner(self, contexte: Contexte) -> bool:
        """Self-Refine seulement pour une question qualitative répondue par les bases locales.

        Les questions chiffrées sont exclues (la valeur est recopiée telle
        quelle, une relecture n'apporte rien et triple le temps de réponse),
        de même que les réponses tirées du web.
        """
        parametres = self.config.self_refine
        if not parametres.actif or parametres.iterations <= 0:
            return False
        if contexte.question_chiffree or contexte.utilise_web:
            return False
        seuil = self.config.recherche.seuil_document
        return bool(contexte.tableaux) or any(
            e.type == "pdf" and e.distance <= seuil for e in contexte.extraits
        )

    def _self_refine(
        self,
        question: str,
        modele: str,
        messages: list[dict[str, str]],
        contexte: Contexte,
        temperature: float,
        suivi: Suivi | None = None,
    ) -> Iterator[str]:
        """Boucle Self-Refine : brouillon -> critique -> correction, répétée au plus N fois.

        Le brouillon et les critiques sont générés d'un bloc (l'interface
        affiche un indicateur d'attente) ; seule la version finale est
        diffusée morceau par morceau. La boucle s'arrête dès qu'une critique
        conclut « VERDICT : OK ». Chaque itération est notée dans
        ``contexte.raffinement`` et ``contexte.etapes``.
        """
        parametres = self.config.self_refine
        _annoncer(suivi, "Self-Refine : rédaction d'un brouillon…")
        brouillon = self.ollama.repondre(modele, messages, temperature)
        for iteration in range(1, parametres.iterations + 1):
            _annoncer(suivi, f"Self-Refine : relecture critique du brouillon (itération {iteration})…")
            critique = self.ollama.repondre(
                modele, construire_messages_critique(question, contexte, brouillon), parametres.temperature_critique
            )
            valide = critique_valide(critique)
            contexte.raffinement.append(EtapeRaffinement(iteration, brouillon, critique, valide))
            if valide:
                contexte.etapes.append(f"Self-Refine : itération {iteration}, aucune correction nécessaire")
                _annoncer(suivi, contexte.etapes[-1])
                return iter([brouillon])
            contexte.etapes.append(f"Self-Refine : itération {iteration}, réponse critiquée puis corrigée")
            _annoncer(suivi, "Self-Refine : correction de la réponse selon la critique…")
            correction = construire_messages_correction(question, contexte, brouillon, critique)
            if iteration == parametres.iterations:
                return self.ollama.discuter(modele, correction, temperature)   # version finale diffusée
            brouillon = self.ollama.repondre(modele, correction, temperature)
        return iter([brouillon])   # inatteignable : iterations >= 1 (voir _doit_raffiner)

    # -- Cache ------------------------------------------------------------------

    def _signature(self, question: str) -> dict:
        """Critères qui doivent coïncider pour réutiliser une réponse (territoires, années…)."""
        filtres = self.analyseur.analyser(question)
        return {
            "territoires": sorted(filtres.territoires),
            "annees": sorted(filtres.annees),
            "sexe": filtres.sexe,
            "classement": filtres.classement,
        }

    def chercher_en_cache(self, question: str, historique: list[dict[str, str]] | None = None) -> EntreeCache | None:
        """Réponse mémorisée pour cette question (ou une question similaire), sinon ``None``.

        Une question de suivi courte (« et en 2016 ? ») dépend de la
        conversation : elle n'est jamais servie depuis le cache.
        """
        if not self.config.cache.actif:
            return None
        if self._requete_de_recherche(question, historique or []) != question:
            return None
        entree = self.cache.chercher_exacte(question)
        if entree is not None:
            return entree
        if len(self.cache) == 0:
            return None
        try:
            vecteur = self.fournisseur.vectoriser_question(question)
        except Exception as erreur:   # embeddings indisponibles : on fera la recherche complète
            journal.warning("Cache : question non vectorisée (%s)", erreur)
            return None
        return self.cache.chercher_similaire(vecteur, self._signature(question))

    def mettre_en_cache(
        self,
        question: str,
        reponse: str,
        contexte: Contexte,
        modele: str,
        historique: list[dict[str, str]] | None = None,
        force: bool = False,
    ) -> bool:
        """Mémorise une réponse ; renvoie vrai si elle a été retenue.

        Ne sont pas mémorisées : les questions de suivi, les réponses vides et
        celles pour lesquelles aucune source n'a été trouvée.
        ``force`` ignore ``CACHE_TOUTES_QUESTIONS`` (questions d'exemple).
        """
        parametres = self.config.cache
        if not parametres.actif or not (force or parametres.toutes_questions):
            return False
        if not reponse.strip() or not (contexte.tableaux or contexte.extraits):
            return False
        if self._requete_de_recherche(question, historique or []) != question:
            return False
        try:
            vecteur = self.fournisseur.vectoriser_question(question)
        except Exception as erreur:
            journal.warning("Cache : question non vectorisée (%s)", erreur)
            vecteur = []
        if not contexte.utilise_web:
            reponse = MENTION_WEB.sub("", reponse, count=1) or reponse
        self.cache.ajouter(question, reponse, contexte, modele, vecteur, self._signature(question))
        return True

    def precharger_cache(
        self,
        modele: str,
        questions: list[str] | None = None,
        rappel: Callable[[str, str], None] | None = None,
    ) -> int:
        """Prépare les réponses aux questions d'exemple absentes du cache ; renvoie leur nombre.

        Conçu pour tourner dans un fil d'exécution en arrière-plan : une
        erreur sur une question n'arrête pas les suivantes. ``rappel(question,
        etat)`` est appelé avec ``etat`` = ``"en cours"``, ``"pret"``,
        ``"deja en cache"`` ou ``"erreur : ..."``.
        """
        prepares = 0
        for question in questions if questions is not None else QUESTIONS_EXEMPLES:
            if self.cache.contient(question):
                if rappel:
                    rappel(question, "deja en cache")
                continue
            if rappel:
                rappel(question, "en cours")
            try:
                texte, contexte = self.poser_question(question, modele)
                if self.mettre_en_cache(question, texte, contexte, modele, force=True):
                    prepares += 1
                if rappel:
                    rappel(question, "pret")
            except Exception as erreur:   # Ollama arrêté, index vide… : on passe à la suivante
                journal.warning("Préchargement de « %s » impossible : %s", question, erreur)
                if rappel:
                    rappel(question, f"erreur : {erreur}")
        return prepares

    def poser_question(
        self,
        question: str,
        modele: str,
        historique: list[dict[str, str]] | None = None,
    ) -> tuple[str, Contexte]:
        """Version bloquante : renvoie la réponse complète et le contexte utilisé."""
        flux, contexte = self.repondre_en_continu(question, modele, historique)
        return "".join(flux), contexte
