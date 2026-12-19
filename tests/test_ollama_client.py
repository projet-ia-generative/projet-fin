"""Ajout d'un modèle depuis l'interface : client Ollama simulé (aucun appel réseau)."""

from __future__ import annotations

import json

import pytest

from src.ollama_client import (
    ClientOllama,
    OllamaIndisponible,
    est_modele_embedding,
    nom_modele_valide,
    normaliser_nom_modele,
)


class FausseReponse:
    """Imite la réponse en flux de ``POST /api/pull``."""

    def __init__(self, lignes: list[dict], status_code: int = 200, text: str = "") -> None:
        self.lignes = [json.dumps(l).encode() for l in lignes]
        self.status_code = status_code
        self.text = text

    def iter_lines(self):
        yield from self.lignes

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _simuler_pull(monkeypatch, reponse: FausseReponse) -> list[dict]:
    appels: list[dict] = []

    def faux_post(url, json=None, **kwargs):
        appels.append({"url": url, "json": json})
        return reponse

    monkeypatch.setattr("src.ollama_client.requests.post", faux_post)
    return appels


@pytest.mark.parametrize(
    "nom, attendu",
    [
        ("llama3.1:8b", True),
        ("mistral", True),
        ("qwen2.5:7b-instruct-q4_K_M", True),
        ("hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M", True),
        ("", False),
        ("llama 3", False),
        ("modele;rm -rf", False),
        ("../secret", False),
        (":8b", False),
    ],
)
def test_nom_modele_valide(nom, attendu):
    assert nom_modele_valide(nom) is attendu


def test_normaliser_retire_commande_collee():
    assert normaliser_nom_modele("  ollama pull llama3.1:8b ") == "llama3.1:8b"
    assert normaliser_nom_modele("Ollama run mistral") == "mistral"


def test_modele_embedding_detecte():
    assert est_modele_embedding("bge-m3")
    assert est_modele_embedding("nomic-embed-text")
    assert not est_modele_embedding("llama3.1:8b")


def test_telecharger_modele_renvoie_la_progression(monkeypatch):
    appels = _simuler_pull(monkeypatch, FausseReponse([
        {"status": "pulling manifest"},
        {"status": "pulling 6a0746a1ec1a", "digest": "sha256:6a07", "total": 200, "completed": 50},
        {"status": "pulling 6a0746a1ec1a", "digest": "sha256:6a07", "total": 200, "completed": 200},
        {"status": "verifying sha256 digest"},
        {"status": "success"},
    ]))
    etapes = list(ClientOllama("http://ollama:11434/").telecharger_modele("ollama pull llama3.1:8b"))

    assert appels == [{"url": "http://ollama:11434/api/pull", "json": {"model": "llama3.1:8b", "stream": True}}]
    assert [e.fraction for e in etapes] == [None, 0.25, 1.0, None, None]
    assert etapes[-1].statut == "success"


def test_modele_introuvable_message_clair(monkeypatch):
    _simuler_pull(monkeypatch, FausseReponse([
        {"status": "pulling manifest"},
        {"error": "pull model manifest: file does not exist"},
    ]))
    with pytest.raises(OllamaIndisponible, match="introuvable"):
        list(ClientOllama().telecharger_modele("llama9:999b"))


def test_telechargement_interrompu(monkeypatch):
    _simuler_pull(monkeypatch, FausseReponse([{"status": "pulling manifest"}]))
    with pytest.raises(OllamaIndisponible, match="interrompu"):
        list(ClientOllama().telecharger_modele("mistral"))


def test_nom_invalide_refuse_sans_appel(monkeypatch):
    appels = _simuler_pull(monkeypatch, FausseReponse([{"status": "success"}]))
    with pytest.raises(ValueError):
        list(ClientOllama().telecharger_modele("llama 3; echo"))
    assert appels == []


def test_ollama_arrete(monkeypatch):
    import requests

    def faux_post(*a, **k):
        raise requests.ConnectionError("refus")

    monkeypatch.setattr("src.ollama_client.requests.post", faux_post)
    with pytest.raises(OllamaIndisponible, match="ne répond pas"):
        list(ClientOllama().telecharger_modele("mistral"))
