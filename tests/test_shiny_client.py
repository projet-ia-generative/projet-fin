"""Client Playwright testé sur une fausse page Shiny locale (nécessite Chrome ou Chromium)."""

import shutil
import threading
from pathlib import Path

import pytest

from src.shiny_regard360 import ClientRegard360, IndicateurShiny, formater_resultat

NAVIGATEUR = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
pytestmark = pytest.mark.skipif(NAVIGATEUR is None, reason="Chrome/Chromium introuvable")

PAGE = (Path(__file__).parent / "donnees" / "faux_shiny.html").resolve().as_uri()
REVENU = IndicateurShiny("Emploi, occupation et revenu", "Revenu moyen après impôt  –  Familles ($)")


@pytest.fixture
def client():
    client = ClientRegard360(PAGE, delai_s=20, chemin_navigateur=NAVIGATEUR)
    yield client
    client.fermer()


def test_catalogue(client):
    assert REVENU in client.catalogue()


def test_interroger_depuis_un_autre_fil(client):
    # Streamlit appelle le client depuis des fils différents : il doit le supporter.
    resultats = []
    fil = threading.Thread(target=lambda: resultats.append(client.interroger(REVENU, "Bas-Saint-Laurent")))
    fil.start()
    fil.join()
    resultat = resultats[0]
    assert resultat.annees == ["2016", "2021"]
    assert "Bas-Saint-Laurent, 2016 : **68 700 $**" in formater_resultat(resultat, ["Bas-Saint-Laurent"], [2016])
    assert resultat.definition.startswith("Définition de Revenu")
