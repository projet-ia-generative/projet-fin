import pytest

from src.shiny_regard360 import ClientRegard360, ErreurShiny


def test_choisir_signale_une_connexion_shiny_perdue():
    client = ClientRegard360.__new__(ClientRegard360)
    client.delai_ms = 100
    reponses = iter((False, False))
    client._js = lambda *_: next(reponses)

    with pytest.raises(ErreurShiny, match="Connexion Shiny perdue"):
        client._choisir("theme", "Emploi, occupation et revenu")
