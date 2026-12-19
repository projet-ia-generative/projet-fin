"""Données factices partagées par les tests (aucun appel réseau)."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import pytest

from src.embeddings import FournisseurEmbedding


def _entete(code: str, nom: str, unite: str, theme: str = "Démographie") -> str:
    return (
        f'"{code} [Nom de l\'indicateur={nom}; Unité={unite}; Définition de l\'indicateur=Indique {nom.lower()}.<br>\r\n'
        f"Deuxième ligne de définition.; \nDécoupage geographique=Région administrative et MRC+; "
        f"Années disponibles=2016 et 2021;Producteur des données=Statistique Canada; "
        f"Source des données=ÉCOBES – Recherche et transfert. (2024). Bibliothèque d’indicateurs : thème {theme}, "
        f'(Statistique Canada) [Plateforme]. Regard 360.]"'
    )


CLES = [
    _entete("code_geo", "Code géographique", "Non applicable."),
    _entete("nom", "Nom de la région", "Non applicable."),
    _entete("annee", "Année", "Non applicable."),
    _entete("sexe", "Sexe", "Non applicable."),
]


@pytest.fixture
def dossier_tabulaire(tmp_path: Path) -> Path:
    """Deux petits CSV au format Regard 360, plus un doublon exact."""
    dossier = tmp_path / "tabulaire"
    dossier.mkdir()
    demo = ",".join(CLES + [_entete("pop", "Nombre de personnes", "(nb)"), _entete("tx_pop_65plus", "Proportion des 65 ans et plus", "(%)")])
    lignes = [
        "24,Ensemble du Québec,2021,total,8501835,20.6",
        "24,Ensemble du Québec,2021,feminin,4299875,22.1",
        "2402,Saguenay–Lac-Saint-Jean,2016,total,276368,21.0",
        "2402,Saguenay–Lac-Saint-Jean,2021,total,278971,24.5",
        "2402941,MRC (Ville) de Saguenay,2021,total,144723,23.9",
        "2406,Montréal,2021,total,2004265,16.8",
        "92406,RSS Montréal,2021,total,2004265,16.8",
    ]
    (dossier / "Bd_demo.csv").write_text(demo + "\n" + "\n".join(lignes) + "\n", encoding="utf-8")
    (dossier / "Bd_demo_copie.csv").write_bytes((dossier / "Bd_demo.csv").read_bytes())
    theme = "Emploi, occupation et revenu"
    revenu = ",".join(
        CLES
        + [
            _entete("txe_chomage", "Taux de chômage", "(%)", theme),
            _entete("revtot_apres_moy_fam_eco", "Revenu moyen des familles après impôt - tous types de familles", "($)", theme),
            _entete("revtot_apres_moy_fam_eco_mono", "Revenu moyen des familles après impôt - familles monoparentales", "($)", theme),
        ]
    )
    (dossier / "Bd_revenu.csv").write_text(
        revenu
        + "\n24,Ensemble du Québec,2016,total,,79100,60900"
        "\n24,Ensemble du Québec,2021,total,7.6,,"
        "\n2401,Bas-Saint-Laurent,2016,total,,68700,52300"
        "\n2402,Saguenay–Lac-Saint-Jean,2021,total,6.1,,"
        "\n2406,Montréal,2021,total,,,\n",
        encoding="utf-8",
    )
    return dossier


class EmbeddingFactice(FournisseurEmbedding):
    """Sac de mots haché : des textes qui partagent des mots sont proches."""

    nom = "Factice"
    modele = "factice"
    DIM = 256

    def __init__(self) -> None:
        super().__init__(pause_s=0)

    def _appeler(self, textes: list[str], est_requete: bool) -> list[list[float]]:
        vecteurs = []
        for texte in textes:
            v = [0.0] * self.DIM
            for mot in re.findall(r"\w{4,}", texte.lower()):
                v[int(hashlib.md5(mot.encode()).hexdigest(), 16) % self.DIM] += 1
            norme = math.sqrt(sum(x * x for x in v)) or 1.0
            vecteurs.append([x / norme for x in v])
        return vecteurs


@pytest.fixture
def embedding_factice() -> EmbeddingFactice:
    return EmbeddingFactice()

