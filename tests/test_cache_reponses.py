"""Cache des réponses : questions identiques ou similaires servies sans nouvelle recherche."""

from dataclasses import replace

import pytest

import moteur as module_moteur
from src.cache_reponses import CacheReponses, normaliser
from src.config import ParametresCache
from src.modeles import Contexte, Extrait

from tests.test_moteur import config  # noqa: F401  (fixture : index factice construit dans tmp_path)


def _contexte(question="q"):
    return Contexte(question=question, extraits=[Extrait("texte", "Doc.pdf", "1", 0.3)])


def test_normalisation():
    assert normaliser("  Quel est le TAUX de chômage ?? ") == normaliser("quel est le taux de chomage")


def test_cache_exact_et_persistance(tmp_path):
    chemin = tmp_path / "cache.json"
    cache = CacheReponses(chemin)
    cache.ajouter("Quel est le taux de chômage ?", "6,1 %", _contexte(), "llama")
    relu = CacheReponses(chemin)   # nouveau démarrage de l'application
    entree = relu.chercher_exacte("quel est le taux de chomage")
    assert entree.reponse == "6,1 %" and entree.similarite == 1.0
    assert entree.contexte.extraits[0].source == "Doc.pdf"


def test_cache_similaire_exige_meme_signature(tmp_path):
    cache = CacheReponses(tmp_path / "cache.json", seuil_similarite=0.9)
    cache.ajouter("q1", "réponse Saguenay", _contexte(), "m", vecteur=[1.0, 0.0], signature={"territoires": ["2402"]})
    assert cache.chercher_similaire([0.99, 0.05], {"territoires": ["2402"]}).reponse == "réponse Saguenay"
    assert cache.chercher_similaire([0.99, 0.05], {"territoires": ["2406"]}) is None   # autre territoire
    assert cache.chercher_similaire([0.0, 1.0], {"territoires": ["2402"]}) is None     # trop éloignée


def test_entree_perimee(tmp_path):
    cache = CacheReponses(tmp_path / "cache.json", duree_vie_h=1)
    cache.ajouter("q", "r", _contexte(), "m")
    cache._entrees[0]["cree_le"] = "2000-01-01T00:00:00"
    assert cache.chercher_exacte("q") is None and len(cache) == 0


def test_fichier_cache_corrompu(tmp_path):
    chemin = tmp_path / "cache.json"
    chemin.write_text("{oups", encoding="utf-8")
    assert len(CacheReponses(chemin)) == 0


# -- Intégration avec le moteur ------------------------------------------------


@pytest.fixture
def moteur(config, tmp_path, monkeypatch):  # noqa: F811
    cfg = replace(config, chemins=replace(config.chemins, fichier_cache=tmp_path / "cache.json"),
                  cache=ParametresCache(actif=True, seuil_similarite=0.85, toutes_questions=True))
    instance = module_moteur.MoteurRAG(cfg)
    instance.appels_ollama = 0

    def faux_ollama(modele, messages, temperature):
        instance.appels_ollama += 1
        yield "Réponse simulée."

    monkeypatch.setattr(instance.ollama, "discuter", faux_ollama)
    monkeypatch.setattr(instance.ollama, "repondre", lambda m, msg, t: "".join(faux_ollama(m, msg, t)))
    return instance


QUESTION = "Quel est le taux de chômage au Saguenay–Lac-Saint-Jean en 2021 ?"


def test_prechargement_puis_reponse_depuis_le_cache(moteur):
    etats = []
    assert moteur.precharger_cache("test", [QUESTION], rappel=lambda q, e: etats.append(e)) == 1
    assert etats == ["en cours", "pret"]
    appels = moteur.appels_ollama

    moteur.recuperer = lambda *a, **k: pytest.fail("la recherche ne doit pas être relancée")
    entree = moteur.chercher_en_cache(QUESTION)
    assert entree.reponse == "Réponse simulée."
    assert entree.contexte.tableaux and entree.contexte.territoires == ["Saguenay–Lac-Saint-Jean"]
    assert moteur.appels_ollama == appels

    # Deuxième préchargement : rien à refaire
    assert moteur.precharger_cache("test", [QUESTION], rappel=lambda q, e: etats.append(e)) == 0
    assert etats[-1] == "deja en cache"


def test_question_similaire_servie_mais_pas_autre_territoire(moteur):
    moteur.precharger_cache("test", [QUESTION])
    similaire = moteur.chercher_en_cache("Quel était le taux de chômage au Saguenay–Lac-Saint-Jean en 2021 ?")
    assert similaire is not None and similaire.similarite < 1
    assert moteur.chercher_en_cache("Quel est le taux de chômage à Montréal en 2021 ?") is None
    assert moteur.chercher_en_cache("Quel est le taux de chômage au Saguenay–Lac-Saint-Jean en 2016 ?") is None


def test_question_de_suivi_jamais_servie_depuis_le_cache(moteur):
    moteur.precharger_cache("test", ["Et en 2016 ?"])
    historique = [{"role": "user", "content": QUESTION}, {"role": "assistant", "content": "6,1 %"}]
    assert moteur.chercher_en_cache("Et en 2016 ?", historique) is None


def test_cache_desactive(moteur):
    moteur.precharger_cache("test", [QUESTION])
    moteur.config = replace(moteur.config, cache=ParametresCache(actif=False))
    assert moteur.chercher_en_cache(QUESTION) is None


def test_erreur_de_prechargement_ne_bloque_pas_les_suivantes(moteur, monkeypatch):
    original = moteur.poser_question

    def poser(question, modele, historique=None):
        if "aînés" in question:
            raise RuntimeError("Ollama arrêté")
        return original(question, modele, historique)

    monkeypatch.setattr(moteur, "poser_question", poser)
    etats = []
    prepares = moteur.precharger_cache(
        "test", ["Quels sont les enjeux des aînés ?", QUESTION], rappel=lambda q, e: etats.append(e)
    )
    assert prepares == 1 and etats[1].startswith("erreur") and etats[-1] == "pret"


def test_mention_web_injustifiee_retiree_du_cache(moteur):
    contexte = _contexte(QUESTION)
    reponse = ("Cette information ne figure pas dans les bases de données d'ÉCOBES (plateforme Regard 360, "
               "tableaux et rapports) ; j'ai complété ma réponse à l'aide des sources internet citées ci-dessous.\n\n"
               "Le taux est de 6,1 %.")
    moteur.mettre_en_cache(QUESTION, reponse, contexte, "m")
    assert moteur.cache.chercher_exacte(QUESTION).reponse == "Le taux est de 6,1 %."
