"""Compatibility Playwright pour les noyaux Jupyter Windows."""

import asyncio
import sys

import pytest

from src.shiny_regard360 import _demarrer_playwright


@pytest.mark.skipif(sys.platform != "win32", reason="Politique asyncio Windows uniquement")
def test_demarrer_playwright_fonctionne_avec_la_politique_selector():
    obtenir_politique = getattr(asyncio, "get_event_loop_policy", None)
    definir_politique = getattr(asyncio, "set_event_loop_policy", None)
    if obtenir_politique is None or definir_politique is None:
        pytest.skip("API de politique asyncio retirée")
    politique_initiale = obtenir_politique()
    politique_selector = asyncio.WindowsSelectorEventLoopPolicy()
    definir_politique(politique_selector)
    try:
        playwright = _demarrer_playwright()
        try:
            assert obtenir_politique() is politique_selector
        finally:
            playwright.stop()
    finally:
        definir_politique(politique_initiale)
