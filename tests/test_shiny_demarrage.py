"""Échec du lancement de Chromium : erreur claire à chaque appel, jamais AttributeError."""

import pytest

import src.shiny_regard360 as module
from src.shiny_regard360 import ClientRegard360, ErreurShiny, IndicateurShiny


class _FauxChromium:
    def launch(self, **_):
        raise RuntimeError("BrowserType.launch: Executable doesn't exist at C:\\...\\chrome.exe")


class _FauxPlaywright:
    chromium = _FauxChromium()
    arrets = 0

    def stop(self):
        _FauxPlaywright.arrets += 1


def test_chromium_absent_donne_une_erreur_claire_a_chaque_appel(monkeypatch):
    monkeypatch.setattr(module, "_demarrer_playwright", _FauxPlaywright)
    client = ClientRegard360("about:blank")
    indicateur = IndicateurShiny("Thème", "Indicateur")
    try:
        for _ in range(2):   # le 2e appel plantait sur None.new_page
            with pytest.raises(ErreurShiny, match="playwright install chromium"):
                client.interroger(indicateur)
        assert _FauxPlaywright.arrets == 2
    finally:
        client.fermer()
