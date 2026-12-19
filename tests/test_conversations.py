"""Conversations sauvegardées : création, reprise, archivage, suppression."""

import pytest

from src.conversations import TITRE_PAR_DEFAUT, Conversation, DepotConversations, titre_depuis_question
from src.modeles import Contexte, EtapeRaffinement, Extrait, Indicateur, TableauDonnees
from src.shiny_regard360 import IndicateurShiny


def _contexte():
    indicateur = Indicateur("txe_chomage", "Taux de chômage", "(%)", "déf", "Région", "2021", "StatCan", "src",
                            "Bd.csv", "Emploi")
    return Contexte(
        question="Taux de chômage ?",
        extraits=[Extrait("texte", "Rapport.pdf", "3", 0.42)],
        tableaux=[TableauDonnees(indicateur, "| a |", 1, "Taux", "csv"),
                  TableauDonnees(IndicateurShiny("Emploi", "Taux (%)"), "| b |", 2, "Taux", "shiny")],
        territoires=["Saguenay–Lac-Saint-Jean"],
        etapes=["Bases locales (CSV) : 1 tableau(x)"],
        question_chiffree=True,
        raffinement=[EtapeRaffinement(1, "brouillon", "VERDICT : OK", True)],
    )


@pytest.fixture
def depot(tmp_path):
    return DepotConversations(tmp_path / "conversations")


def test_nouvelle_conversation_non_ecrite_avant_premier_echange(depot):
    conversation = depot.creer()
    assert conversation.est_vide and conversation.titre == TITRE_PAR_DEFAUT
    assert depot.lister() == []


def test_reprendre_et_continuer(depot):
    conversation = depot.creer()
    conversation.ajouter_echange("Quel est le taux de chômage au Saguenay en 2021 ?", "6,1 %", _contexte())
    depot.enregistrer(conversation)

    reprise = depot.charger(conversation.identifiant)
    assert reprise.titre == "Quel est le taux de chômage au Saguenay en 2021 ?"
    assert reprise.messages[1]["contexte"].tableaux[0].indicateur.code == "txe_chomage"
    assert reprise.messages[1]["contexte"].tableaux[1].indicateur == IndicateurShiny("Emploi", "Taux (%)")
    assert reprise.messages[1]["contexte"].extraits[0].reference == "Rapport.pdf, p. 3"
    assert reprise.messages[1]["contexte"].raffinement[0].valide

    reprise.ajouter_echange("Et en 2016 ?", "5,9 %")
    depot.enregistrer(reprise)
    finale = depot.charger(conversation.identifiant)
    assert len(finale.messages) == 4
    assert finale.titre == "Quel est le taux de chômage au Saguenay en 2021 ?"   # le titre ne change pas
    assert finale.historique_llm()[-1] == {"role": "assistant", "content": "5,9 %"}


def test_archiver_desarchiver_supprimer(depot):
    a, b = depot.creer(), depot.creer()
    for conversation, question in ((a, "Première"), (b, "Deuxième")):
        conversation.ajouter_echange(question, "réponse")
        depot.enregistrer(conversation)

    depot.archiver(a.identifiant)
    assert [c.identifiant for c in depot.lister()] == [b.identifiant]
    assert [c.identifiant for c in depot.lister(archivees=True)] == [a.identifiant]

    depot.archiver(a.identifiant, archivee=False)
    assert {c.identifiant for c in depot.lister()} == {a.identifiant, b.identifiant}

    depot.supprimer(b.identifiant)
    assert depot.charger(b.identifiant) is None
    assert [c.identifiant for c in depot.lister()] == [a.identifiant]


def test_renommer(depot):
    conversation = depot.creer()
    conversation.ajouter_echange("Question", "réponse")
    depot.enregistrer(conversation)
    depot.renommer(conversation.identifiant, "  Chômage régional  ")
    assert depot.charger(conversation.identifiant).titre == "Chômage régional"


def test_tri_plus_recente_en_premier(depot):
    anciennes = []
    for i, date in enumerate(("2026-01-01T10:00:00", "2026-03-01T10:00:00", "2026-02-01T10:00:00")):
        conversation = Conversation(titre=f"c{i}", modifiee_le=date)
        conversation.messages.append({"role": "user", "content": "q"})
        depot.enregistrer(conversation)
        anciennes.append(conversation)
    assert [c.titre for c in depot.lister()] == ["c1", "c2", "c0"]


def test_fichier_corrompu_ignore(depot):
    conversation = depot.creer()
    conversation.ajouter_echange("q", "r")
    depot.enregistrer(conversation)
    (depot.dossier / "abimee.json").write_text("{pas du json", encoding="utf-8")
    assert [c.identifiant for c in depot.lister()] == [conversation.identifiant]


def test_identifiant_dangereux_refuse(depot):
    with pytest.raises(ValueError):
        depot.charger("../secret")


def test_titre_tronque_au_mot():
    titre = titre_depuis_question("mot " * 30)
    assert titre.endswith("…") and len(titre) <= 61 and not titre.endswith(" …")


def test_annuler_suppression(depot):
    conversation = depot.creer()
    conversation.ajouter_echange("Question", "réponse")
    depot.enregistrer(conversation)
    depot.supprimer(conversation.identifiant)
    assert depot.lister() == [] and depot.charger(conversation.identifiant) is None
    assert depot.restaurer(conversation.identifiant)
    assert depot.charger(conversation.identifiant).messages[0]["content"] == "Question"
    assert not depot.restaurer("inconnue")


def test_corbeille_videe_apres_delai(depot):
    import os

    vieille, recente = depot.creer(), depot.creer()
    for conversation in (vieille, recente):
        conversation.ajouter_echange("q", "r")
        depot.enregistrer(conversation)
    depot.supprimer(vieille.identifiant)
    chemin = depot.corbeille / f"{vieille.identifiant}.json"
    os.utime(chemin, (0, 0))   # mise à la corbeille il y a très longtemps
    depot.supprimer(recente.identifiant)
    assert not chemin.exists()
    assert depot.restaurer(recente.identifiant)
