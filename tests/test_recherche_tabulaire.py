import pytest

from src.chargement_tabulaire import charger_bases_tabulaires
from src.recherche_tabulaire import AnalyseurQuestion, classer_indicateurs, extraire_tableau, normaliser


@pytest.fixture
def base(dossier_tabulaire):
    return charger_bases_tabulaires(dossier_tabulaire)


@pytest.fixture
def analyseur(base):
    return AnalyseurQuestion(base)


def test_normaliser():
    assert normaliser("Saguenay–Lac-St-Jean") == "saguenay lac saint jean"


@pytest.mark.parametrize(
    ("question", "attendus"),
    [
        ("Chômage au Saguenay–Lac-Saint-Jean ?", ["2402"]),
        ("saguenay lac st-jean", ["2402"]),
        ("Et à Saguenay ?", ["2402941"]),
        ("Population de Montréal", ["2406"]),          # la région, pas la RSS
        ("RSS Montréal", ["92406"]),
        ("au Québec", ["24"]),
        ("Bas-Saint- Laurent", ["2401"]),                     # espace en trop
        ("logement des aînés", []),
    ],
)
def test_territoires(analyseur, question, attendus):
    assert analyseur.territoires(question) == attendus


@pytest.mark.parametrize(
    ("question", "attendus"),
    [
        ("Revenu au Bas-Saint-Laurant ?", ["2401"]),           # faute de frappe
        ("BasSaint-Laurent", ["2401"]),                         # espace oublié
        ("saguenaylacsaintjean", ["2402"]),                     # aucun espace
        ("Saguenay Lac Saint Jan", ["2402"]),                   # la région, pas seulement « Saguenay »
        ("Montral en 2021", ["2406"]),
    ],
)
def test_territoires_fautes_et_espaces(analyseur, question, attendus):
    assert analyseur.territoires(question) == attendus
    assert [code for _, code in analyseur.corrections] == attendus


@pytest.mark.parametrize(
    "question",
    [
        "Quels sont les principaux enjeux de logement vécus par les populations aînées ?",
        "Quel est le taux de chômage des femmes de 25 à 64 ans ?",
        "Quelle région a le revenu médian le plus élevé ?",
        "Quelles sont les sources des données ?",
        "Population immigrante et diversité culturelle",
    ],
)
def test_pas_de_fausse_correction(analyseur, question):
    analyseur.territoires(question)
    assert analyseur.corrections == []


def test_corrections_dans_les_filtres(analyseur):
    filtres = analyseur.analyser("Revenu des familles au Bas-Saint-Laurant en 2016")
    assert filtres.territoires == ("2401",)
    assert filtres.corrections == (("bas saint laurant", "2401"),)


def test_annees_sexe_classement(analyseur):
    filtres = analyseur.analyser("Quelle région a le plus de femmes de 65 ans en 2021 ?")
    assert filtres.annees == (2021,)
    assert filtres.sexe == "feminin"
    assert filtres.classement


def test_tableau_territoire_avec_quebec_en_comparaison(base, analyseur):
    tableau = extraire_tableau(base, "tx_pop_65plus", analyseur.analyser("65 ans au Saguenay–Lac-Saint-Jean en 2021"))
    assert "24,5 %" in tableau.markdown
    assert "Ensemble du Québec" in tableau.markdown
    assert "21,0 %" not in tableau.markdown        # 2016 exclu


def test_tableau_sans_territoire_donne_le_quebec(base, analyseur):
    tableau = extraire_tableau(base, "pop", analyseur.analyser("population totale"))
    assert "8 501 835" in tableau.markdown


def test_classement_regions(base, analyseur):
    tableau = extraire_tableau(base, "tx_pop_65plus", analyseur.analyser("Quelle région a le plus de 65 ans ?"))
    assert tableau.markdown.index("Saguenay") < tableau.markdown.index("Montréal")
    assert "RSS" not in tableau.markdown


QUESTION_REVENU = (
    "À partir d'une base de données, quel est le revenu moyen après impôt "
    "d'une famille économique au Bas-Saint-Laurent en 2016?"
)


def test_revenu_famille_economique(base, analyseur):
    """Cas signalé : la réponse attendue est 68 700 $ (tous types de familles)."""
    # À distance vectorielle égale, les mots de la question départagent :
    # l'indicateur général passe devant celui des familles monoparentales.
    distances = {code: 0.4 for code in base.indicateurs}
    meilleur = classer_indicateurs(QUESTION_REVENU, distances, base)[0][0]
    assert meilleur == "revtot_apres_moy_fam_eco"

    tableau = extraire_tableau(base, meilleur, analyseur.analyser(QUESTION_REVENU))
    assert "VALEUR DEMANDÉE" in tableau.markdown
    assert "Bas-Saint-Laurent, 2016 : **68 700 $**" in tableau.markdown


def test_mot_precis_l_emporte(base):
    distances = {code: 0.4 for code in base.indicateurs}
    question = "revenu moyen après impôt des familles monoparentales"
    assert classer_indicateurs(question, distances, base)[0][0] == "revtot_apres_moy_fam_eco_mono"
