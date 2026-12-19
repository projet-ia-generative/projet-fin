import pytest

from src.decoupage import decouper_texte


def test_texte_court_reste_entier():
    assert decouper_texte("Une phrase.", taille=100, chevauchement=10) == ["Une phrase."]


def test_texte_vide():
    assert decouper_texte("   \n ", 100, 10) == []


def test_fragments_bornes_et_chevauchants():
    texte = " ".join(f"Phrase numéro {i} sur le logement." for i in range(200))
    fragments = decouper_texte(texte, taille=300, chevauchement=60)
    assert len(fragments) > 1
    assert all(len(f) <= 300 for f in fragments)
    # le début de chaque fragment reprend la fin du précédent
    for avant, apres in zip(fragments, fragments[1:]):
        assert apres[:20] in avant


def test_mot_plus_long_que_la_taille():
    assert all(len(f) <= 10 for f in decouper_texte("a" * 35, taille=10, chevauchement=2))


def test_chevauchement_invalide():
    with pytest.raises(ValueError):
        decouper_texte("texte", taille=10, chevauchement=10)
