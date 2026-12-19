from src.chargement_tabulaire import charger_bases_tabulaires, lire_csv, niveau_geographique, parser_entete


def test_parser_entete_complet(dossier_tabulaire):
    colonnes = lire_csv(dossier_tabulaire / "Bd_revenu.csv").columns
    fiche = parser_entete(colonnes[4], "Bd_revenu.csv")
    assert fiche.code == "txe_chomage"
    assert fiche.nom == "Taux de chômage"
    assert fiche.unite == "(%)"
    assert fiche.theme == "Emploi, occupation et revenu"
    assert "<br>" not in fiche.definition and "Deuxième ligne" in fiche.definition
    assert fiche.annees == "2016 et 2021"


def test_parser_entete_sans_crochets():
    assert parser_entete("colonne_simple").code == "colonne_simple"


def test_lire_csv_points_virgules_dans_les_entetes(dossier_tabulaire):
    df = lire_csv(dossier_tabulaire / "Bd_demo.csv")
    assert df.shape == (7, 6)   # les « ; » des en-têtes ne sont pas des séparateurs


def test_chargement_format_long_et_doublons(dossier_tabulaire):
    base = charger_bases_tabulaires(dossier_tabulaire)
    assert set(base.indicateurs) == {
        "pop", "tx_pop_65plus", "txe_chomage", "revtot_apres_moy_fam_eco", "revtot_apres_moy_fam_eco_mono"
    }
    # le doublon exact n'est pas compté deux fois ; les valeurs vides sont retirées
    assert len(base.valeurs) == 7 * 2 + 2 + 4
    assert base.valeurs["valeur"].dtype.kind == "f"


def test_niveaux_geographiques():
    assert niveau_geographique("24", "Ensemble du Québec") == "Québec"
    assert niveau_geographique("2402", "Saguenay–Lac-Saint-Jean") == "Région administrative"
    assert niveau_geographique("2402941", "MRC (Ville) de Saguenay") == "MRC"
    assert niveau_geographique("2406905", "Côte-des-Neiges") == "Secteur / quartier"
    assert niveau_geographique("92406", "RSS Montréal") == "Région sociosanitaire (RSS)"
