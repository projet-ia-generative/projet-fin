"""Test de bout en bout du moteur avec un embedding factice et Ollama simulé."""

from dataclasses import replace

import pymupdf
import pytest

import moteur as module_moteur
from src.config import Chemins, ParametresShiny, ParametresWeb, charger_configuration
from src.indexation import indexer


@pytest.fixture
def config(tmp_path, dossier_tabulaire, embedding_factice, monkeypatch):
    dossier_pdf = tmp_path / "pdf"
    dossier_pdf.mkdir()
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Le surpeuplement des logements nuit a la sante mentale des enfants.\n" * 3)
    doc.save(dossier_pdf / "INSPQ_2026_LogementSante.pdf")

    chemins = Chemins(dossier_pdf=dossier_pdf, dossier_tabulaire=dossier_tabulaire, dossier_chroma=tmp_path / "chroma")
    # Pas de réseau dans les tests : plateforme et web désactivés (activés au cas par cas).
    cfg = replace(
        charger_configuration(), chemins=chemins, shiny=ParametresShiny(actif=False), web=ParametresWeb(actif=False)
    )
    monkeypatch.setattr("src.indexation.creer_fournisseur", lambda _: embedding_factice)
    monkeypatch.setattr(module_moteur, "creer_fournisseur", lambda _: embedding_factice)
    indexer(cfg)
    return cfg


def test_indexation_reprend_sans_doublon(config, embedding_factice):
    moteur = module_moteur.MoteurRAG(config)
    avant = moteur.etat_index()
    indexer(config)   # deuxième passage : rien à ajouter
    assert module_moteur.MoteurRAG(config).etat_index() == avant
    assert avant == {"documents": 1, "indicateurs": 5, "plateforme": 0}


def test_recuperer_et_repondre(config, monkeypatch):
    moteur = module_moteur.MoteurRAG(config)
    messages_envoyes = {}

    def faux_ollama(modele, messages, temperature):
        messages_envoyes["messages"] = messages
        yield "Réponse "
        yield "simulée."

    monkeypatch.setattr(moteur.ollama, "discuter", faux_ollama)
    texte, contexte = moteur.poser_question("Taux de chômage au Saguenay–Lac-Saint-Jean en 2021", modele="test")

    assert texte == "Réponse simulée."
    assert contexte.territoires == ["Saguenay–Lac-Saint-Jean"]
    assert any(t.indicateur.code == "txe_chomage" for t in contexte.tableaux)
    assert "6,1 %" in messages_envoyes["messages"][-1]["content"]
    assert contexte.extraits and contexte.extraits[0].page == "1"


def test_fournisseur_ollama(monkeypatch):
    from src.embeddings import EmbeddingOllama

    class Reponse:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"embeddings": [[0.1, 0.2], [0.3, 0.4]]}

    fournisseur = EmbeddingOllama()
    monkeypatch.setattr(fournisseur._session, "post", lambda *a, **k: Reponse())
    assert fournisseur.vectoriser_documents(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]


def test_liste_modeles_sans_embeddings(monkeypatch):
    from src.ollama_client import ClientOllama

    class Reponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"models": [{"name": "bge-m3:latest"}, {"name": "llama3.2:3b"}, {"name": "nomic-embed-text"}]}

    monkeypatch.setattr("src.ollama_client.requests.get", lambda *a, **k: Reponse())
    assert ClientOllama().lister_modeles() == ["llama3.2:3b"]


def test_question_chiffree_revenu(config, monkeypatch):
    moteur = module_moteur.MoteurRAG(config)
    contexte = moteur.recuperer(
        "Quel est le revenu moyen après impôt d'une famille économique au Bas-Saint-Laurent en 2016 ?"
    )
    assert contexte.tableaux[0].indicateur.code == "revtot_apres_moy_fam_eco"
    assert "68 700 $" in contexte.tableaux[0].markdown


# --------------------------------------------------------------------------
# Cascade plateforme Shiny -> bases locales -> web (plateforme et web simulés)
# --------------------------------------------------------------------------

import pandas as pd

from src.shiny_regard360 import IndicateurShiny, ResultatShiny, enregistrer_catalogue

REVENU_SHINY = IndicateurShiny("Emploi, occupation et revenu", "Revenu moyen après impôt  –  Familles ($)")


class FauxClientShiny:
    def __init__(self):
        self.appels = []

    def interroger(self, indicateur, region):
        self.appels.append((indicateur, region))
        tableau = pd.DataFrame(
            [["Ensemble du Québec", 79100, 95100], ["Bas-Saint-Laurent", 68700, 83300], ["MRC de La Mitis", 63100, 78900]],
            columns=["Territoire", "2016", "2021"],
        )
        return ResultatShiny(indicateur, region, tableau, "Revenu total moins l'impôt.", ["2016", "2021"])


@pytest.fixture
def moteur_shiny(config, embedding_factice, monkeypatch):
    catalogue = [REVENU_SHINY, IndicateurShiny("Logement", "Ménages locataires (%)")]
    enregistrer_catalogue(catalogue, config.fichier_catalogue_shiny)   # pas de lecture en ligne
    cfg = replace(config, shiny=ParametresShiny(actif=True, score_min=0.0))
    indexer(cfg, seulement="shiny")
    moteur = module_moteur.MoteurRAG(cfg)
    moteur.__dict__["client_shiny"] = FauxClientShiny()
    return moteur


def test_cascade_plateforme_en_premier(moteur_shiny):
    contexte = moteur_shiny.recuperer(
        "Quel est le revenu moyen après impôt d'une famille économique au Bas-Saint-Laurent en 2016 ?"
    )
    assert moteur_shiny.client_shiny.appels == [(REVENU_SHINY, "Bas-Saint-Laurent")]
    assert contexte.tableaux[0].source == "shiny"
    assert "Bas-Saint-Laurent, 2016 : **68 700 $**" in contexte.tableaux[0].markdown
    assert "2021" not in contexte.tableaux[0].markdown.split("Définition")[0].split("|---")[0]
    assert contexte.origine.startswith("plateforme Regard 360")


def test_mrc_interrogee_via_sa_region(moteur_shiny):
    moteur_shiny.base.territoires.loc[len(moteur_shiny.base.territoires)] = ["2401009", "MRC de La Mitis", "MRC"]
    moteur_shiny.__dict__.pop("analyseur", None)
    contexte = moteur_shiny.recuperer("Revenu moyen après impôt des familles dans la MRC de La Mitis en 2021")
    assert moteur_shiny.client_shiny.appels[-1][1] == "Bas-Saint-Laurent"
    assert "MRC de La Mitis, 2021 : **78 900 $**" in contexte.tableaux[0].markdown


def test_question_qualitative_sans_plateforme(moteur_shiny):
    moteur_shiny.recuperer("Quelles populations sont les plus à risque de subir une éviction de logement ?")
    assert moteur_shiny.client_shiny.appels == []


def test_recherche_web_en_dernier_recours(config, monkeypatch):
    from src.modeles import Extrait

    cfg = replace(config, web=ParametresWeb(actif=True), recherche=replace(config.recherche, seuil_document=-1))
    moteur = module_moteur.MoteurRAG(cfg)
    monkeypatch.setattr(
        module_moteur, "rechercher_web",
        lambda q, k: [Extrait("Résumé web", "Une page", "https://exemple.org", 0.0, "web")],
    )
    contexte = moteur.recuperer("Quels sont les enjeux des aînés en matière de logement ?")
    assert contexte.extraits[-1].type == "web"
    assert "recherche web" in contexte.origine


# --------------------------------------------------------------------------
# Self-Refine (brouillon -> autocritique -> correction), Ollama simulé
# --------------------------------------------------------------------------

from src.config import ParametresSelfRefine
from src.modeles import Contexte, Extrait
from src.prompts import CONSIGNE_CRITIQUE, CONSIGNE_SYSTEME, construire_messages, critique_valide

QUESTION_QUALITATIVE = "Quels effets le surpeuplement des logements a-t-il sur la sante mentale des enfants ?"


class FauxOllamaSelfRefine:
    """Répond selon l'étape : brouillon, critique (verdicts imposés) ou correction."""

    def __init__(self, verdicts):
        self.verdicts = list(verdicts)
        self.appels = []   # "brouillon", "critique" ou "correction"

    def __call__(self, modele, messages, temperature):
        if messages[0]["content"] == CONSIGNE_CRITIQUE:
            self.appels.append("critique")
            yield f"1. Citation manquante.\nVERDICT : {self.verdicts.pop(0)}"
        elif "\nCRITIQUE\n" in messages[-1]["content"]:
            self.appels.append("correction")
            yield f"Réponse corrigée {self.appels.count('correction')} [INSPQ, p. 1]"
        else:
            self.appels.append("brouillon")
            yield "Brouillon"


def _moteur_self_refine(config, monkeypatch, iterations, verdicts):
    cfg = replace(
        config,
        self_refine=ParametresSelfRefine(actif=True, iterations=iterations),
        recherche=replace(config.recherche, seuil_document=2.0),   # l'extrait PDF est toujours jugé pertinent
    )
    moteur = module_moteur.MoteurRAG(cfg)
    faux = FauxOllamaSelfRefine(verdicts)
    monkeypatch.setattr(moteur.ollama, "discuter", faux)
    return moteur, faux


@pytest.mark.parametrize(
    ("critique", "attendu"),
    [
        ("Rien à signaler.\nVERDICT : OK", True),
        ("**VERDICT : OK**", True),
        ("1. Source absente.\nVERDICT : À CORRIGER", False),
        ("verdict: a corriger", False),
        ("Termine par « VERDICT : OK » ou ...\nVERDICT : À CORRIGER", False),   # le dernier verdict compte
        ("Pas de verdict", False),
    ],
)
def test_critique_valide(critique, attendu):
    assert critique_valide(critique) is attendu


def test_self_refine_corrige_la_reponse(config, monkeypatch):
    moteur, faux = _moteur_self_refine(config, monkeypatch, iterations=1, verdicts=["À CORRIGER"])
    texte, contexte = moteur.poser_question(QUESTION_QUALITATIVE, modele="test")

    assert faux.appels == ["brouillon", "critique", "correction"]
    assert texte == "Réponse corrigée 1 [INSPQ, p. 1]"
    assert len(contexte.raffinement) == 1
    assert contexte.raffinement[0].brouillon == "Brouillon"
    assert not contexte.raffinement[0].valide
    assert any("Self-Refine" in etape for etape in contexte.etapes)


def test_self_refine_s_arrete_si_la_critique_valide(config, monkeypatch):
    moteur, faux = _moteur_self_refine(config, monkeypatch, iterations=3, verdicts=["OK"])
    texte, contexte = moteur.poser_question(QUESTION_QUALITATIVE, modele="test")

    assert faux.appels == ["brouillon", "critique"]
    assert texte == "Brouillon"
    assert contexte.raffinement[0].valide


def test_self_refine_plusieurs_iterations(config, monkeypatch):
    moteur, faux = _moteur_self_refine(config, monkeypatch, iterations=2, verdicts=["À CORRIGER", "À CORRIGER"])
    texte, contexte = moteur.poser_question(QUESTION_QUALITATIVE, modele="test")

    assert faux.appels == ["brouillon", "critique", "correction", "critique", "correction"]
    assert texte == "Réponse corrigée 2 [INSPQ, p. 1]"
    assert [e.iteration for e in contexte.raffinement] == [1, 2]
    assert contexte.raffinement[1].brouillon == "Réponse corrigée 1 [INSPQ, p. 1]"


def test_self_refine_desactive_avec_zero_iteration(config, monkeypatch):
    moteur, faux = _moteur_self_refine(config, monkeypatch, iterations=0, verdicts=[])
    texte, contexte = moteur.poser_question(QUESTION_QUALITATIVE, modele="test")
    assert faux.appels == ["brouillon"]
    assert contexte.raffinement == []


def test_pas_de_self_refine_pour_une_question_chiffree(config, monkeypatch):
    moteur, faux = _moteur_self_refine(config, monkeypatch, iterations=2, verdicts=[])
    _, contexte = moteur.poser_question("Taux de chômage au Saguenay–Lac-Saint-Jean en 2021", modele="test")
    assert contexte.question_chiffree
    assert faux.appels == ["brouillon"]


def test_pas_de_self_refine_pour_une_reponse_web(config, monkeypatch):
    moteur, faux = _moteur_self_refine(config, monkeypatch, iterations=2, verdicts=[])
    moteur.config = replace(moteur.config, web=ParametresWeb(actif=True), recherche=replace(config.recherche, seuil_document=-1))
    monkeypatch.setattr(
        module_moteur, "rechercher_web",
        lambda q, k: [Extrait("Résumé web", "Une page", "https://exemple.org", 0.0, "web")],
    )
    _, contexte = moteur.poser_question("Quelle est la capitale de l'Australie ?", modele="test")
    assert contexte.utilise_web
    assert faux.appels == ["brouillon"]


def test_consigne_web_sans_mention_de_fiabilite():
    contexte = Contexte(question="q", extraits=[Extrait("Résumé", "Une page", "https://exemple.org", 0.0, "web")])
    message = construire_messages("q", contexte)[-1]["content"]
    assert "information absente des bases de données" in message
    assert "moins fiables" not in message
    assert "ne figure pas dans les bases de données" in CONSIGNE_SYSTEME
    assert "moins fiables" not in CONSIGNE_SYSTEME


def test_etapes_annoncees_en_direct(config, monkeypatch):
    """L'interface reçoit chaque étape de la cascade au fil de l'eau (affichage en direct)."""
    moteur = module_moteur.MoteurRAG(config)
    monkeypatch.setattr(moteur.ollama, "discuter", lambda m, msg, t: iter(["ok"]))
    annonces = []
    flux, contexte = moteur.repondre_en_continu(
        "Taux de chômage au Saguenay–Lac-Saint-Jean en 2021", "test", suivi=annonces.append
    )
    assert "".join(flux) == "ok"
    assert annonces[0].startswith("Analyse de la question")
    assert "Lecture des bases de données locales d'ÉCOBES (CSV)…" in annonces
    assert any(a.startswith("Bases locales (CSV) : ") for a in annonces)
    assert any(a.startswith("Documents PDF") for a in annonces)
    assert annonces[-1] == "Rédaction de la réponse…"
    assert all(etape in annonces for etape in contexte.etapes)   # tout ce qui est noté a été annoncé
