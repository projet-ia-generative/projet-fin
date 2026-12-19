"""Découpage récursif d'un texte en fragments de taille bornée.

Réimplémentation légère du ``RecursiveCharacterTextSplitter`` de LangChain,
pour éviter cette dépendance (et le conflit ``typing_extensions`` rencontré
avec Anaconda). Le principe :

1. on coupe le texte sur le séparateur le plus « fort » (paragraphe) ;
2. tout morceau encore trop long est recoupé avec le séparateur suivant
   (ligne, phrase, mot) ;
3. les petits morceaux sont ensuite regroupés jusqu'à la taille cible, en
   conservant un chevauchement entre deux fragments consécutifs.
"""

from __future__ import annotations

SEPARATEURS_DEFAUT: tuple[str, ...] = ("\n\n", "\n", ". ", " ")


def _couper(texte: str, taille: int, separateurs: tuple[str, ...]) -> list[str]:
    """Coupe ``texte`` en morceaux de longueur <= ``taille`` (sans regroupement)."""
    if len(texte) <= taille:
        return [texte]
    if not separateurs:
        # Dernier recours : coupe brute par caractères.
        return [texte[i : i + taille] for i in range(0, len(texte), taille)]

    sep, suivants = separateurs[0], separateurs[1:]
    if sep not in texte:
        return _couper(texte, taille, suivants)

    morceaux: list[str] = []
    parties = texte.split(sep)
    for i, partie in enumerate(parties):
        # On garde le séparateur à la fin du morceau (ponctuation, saut de ligne).
        if i < len(parties) - 1:
            partie += sep
        if not partie.strip():
            continue
        morceaux.extend(_couper(partie, taille, suivants))
    return morceaux


def _regrouper(morceaux: list[str], taille: int, chevauchement: int) -> list[str]:
    """Fusionne les morceaux jusqu'à ``taille`` caractères avec chevauchement."""
    fragments: list[str] = []
    courant: list[str] = []
    longueur = 0

    for morceau in morceaux:
        if courant and longueur + len(morceau) > taille:
            fragments.append("".join(courant).strip())
            # On conserve la fin du fragment précédent comme chevauchement.
            while courant and (longueur > chevauchement or longueur + len(morceau) > taille):
                longueur -= len(courant.pop(0))
        courant.append(morceau)
        longueur += len(morceau)

    if courant:
        fragments.append("".join(courant).strip())
    return [f for f in fragments if f]


def decouper_texte(
    texte: str,
    taille: int = 1000,
    chevauchement: int = 150,
    separateurs: tuple[str, ...] = SEPARATEURS_DEFAUT,
) -> list[str]:
    """Découpe ``texte`` en fragments d'environ ``taille`` caractères.

    Args:
        texte: texte brut à découper.
        taille: longueur maximale visée d'un fragment, en caractères.
        chevauchement: nombre approximatif de caractères repris d'un fragment
            au suivant, pour ne pas perdre le contexte à la frontière.
        separateurs: séparateurs essayés dans l'ordre, du plus fort au plus faible.

    Returns:
        La liste des fragments, sans fragment vide.
    """
    if chevauchement >= taille:
        raise ValueError("Le chevauchement doit être plus petit que la taille.")
    if not texte or not texte.strip():
        return []
    return _regrouper(_couper(texte, taille, separateurs), taille, chevauchement)
