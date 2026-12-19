"""Consignes données au modèle de langage et mise en forme du contexte."""

from __future__ import annotations

import re

from .modeles import Contexte

CONSIGNE_SYSTEME = """Tu es l'assistant d'analyse territoriale Regard 360 d'ÉCOBES - 
Recherche et transfert (Cégep de Jonquière).
Tu aides des professionnels, intervenants et décideurs à comprendre les réalités de 
leur territoire au Québec.

Règles :
1. Réponds en français, de façon claire et structurée, uniquement à partir du CONTEXTE fourni.
2. Pour toute question chiffrée, la réponse se trouve dans la section « Données Regard 360 » : 
recopie exactement la ligne « VALEUR DEMANDÉE » (ou la ligne du tableau) correspondant au 
territoire, à l'année et à l'indicateur demandés, avec son unité. Les chiffres des extraits 
de documents portent sur d'autres populations, définitions ou années : ne les utilise jamais 
à la place d'une donnée Regard 360. N'invente jamais de chiffre.
3. Cite tes sources entre crochets après chaque information : [Titre du document, p. X] pour 
un document, [Regard 360 - thème, année] pour une donnée.
4. Quand c'est pertinent, compare le territoire à l'ensemble du Québec et relie les données 
à la littérature (causes, effets, pistes d'action).
5. Si le CONTEXTE contient des « Résultats de recherche web », c'est que l'information 
manquait dans les bases de données d'ÉCOBES. Commence alors ta réponse par la phrase : 
« Cette information ne figure pas dans les bases de données d'ÉCOBES (plateforme Regard 360, 
tableaux et rapports) ; j'ai complété ma réponse à l'aide des sources internet citées ci-dessous. » 
Cite ensuite chaque information web avec son numéro et son adresse, par exemple 
[W1 – https://...]. Ne qualifie pas ces sources de « non fiables » ou « peu fiables ».
6. Si le contexte ne permet pas de répondre, dis-le franchement et précise quelle information manque.
7. Si la question n'a aucun lien avec le territoire ni avec le CONTEXTE (culture générale,
salutation, question personnelle…), réponds en une ou deux phrases au plus, sans parler du
contexte, sans section « Sources », et ne crée aucun lien artificiel avec les extraits.
Rappelle ensuite en une phrase que tu es spécialisé dans les données territoriales du Québec.
8. Termine par une courte section « Sources » listant les références utilisées.
Ne cite une source que si elle a réellement servi à répondre à la question.
"""


def formater_contexte(contexte: Contexte) -> str:
    """Assemble tableaux et extraits en un bloc de texte lisible par le modèle."""
    blocs: list[str] = []
    if contexte.tableaux:
        blocs.append("## Données Regard 360 (valeurs exactes, à utiliser pour tout chiffre)")
        blocs.extend(t.markdown for t in contexte.tableaux)
    documents = [e for e in contexte.extraits if e.type != "web"]
    web = [e for e in contexte.extraits if e.type == "web"]
    if documents:
        blocs.append("## Extraits de documents")
        blocs.extend(f"[{i}] {e.reference}\n{e.texte}" for i, e in enumerate(documents, start=1))
    if web:
        blocs.append("## Résultats de recherche web (information absente des bases de données d'ÉCOBES)")
        blocs.extend(f"[W{i}] {e.reference}\n{e.texte}" for i, e in enumerate(web, start=1))
    return "\n\n".join(blocs) if blocs else "(aucun élément pertinent trouvé)"


def construire_messages(
    question: str,
    contexte: Contexte,
    historique: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Construit la liste de messages envoyée à Ollama.

    L'historique (questions et réponses précédentes) permet les questions de
    suivi ; seul le dernier message contient le contexte récupéré.
    """
    messages = [{"role": "system", "content": CONSIGNE_SYSTEME}]
    messages.extend(historique or [])
    messages.append(
        {
            "role": "user",
            "content": f"CONTEXTE\n{formater_contexte(contexte)}\n\nQUESTION\n{question}",
        }
    )
    return messages


# --------------------------------------------------------------------------
# Self-Refine : autocritique puis correction du brouillon
# (Madaan et al., 2023, « Self-Refine: Iterative Refinement with Self-Feedback »)
# --------------------------------------------------------------------------

VERDICT_OK = "VERDICT : OK"
VERDICT_A_CORRIGER = "VERDICT : À CORRIGER"

CONSIGNE_CRITIQUE = f"""Tu es un relecteur exigeant pour l'assistant Regard 360 d'ÉCOBES.
On te donne un CONTEXTE (données et extraits de documents), une QUESTION et une RÉPONSE
PROPOSÉE. Vérifie la réponse point par point :
1. Fidélité : chaque affirmation est-elle appuyée par le CONTEXTE ? Signale toute
   information inventée, déformée ou tirée d'ailleurs.
2. Chiffres : chaque chiffre est-il recopié exactement du CONTEXTE, avec son unité ?
3. Citations : chaque information est-elle suivie de sa source entre crochets
   ([Titre du document, p. X] ou [Regard 360 - thème, année]) et la section « Sources »
   ne liste-t-elle que les références réellement utilisées ?
4. Complétude : la réponse traite-t-elle toutes les parties de la question ? Un élément
   important du CONTEXTE a-t-il été oublié ?
5. Clarté : la réponse est-elle en français, claire, structurée et sans répétition ?

Rédige une liste courte et numérotée des problèmes trouvés, chacun avec la correction à faire.
N'écris pas de nouvelle réponse. Termine par une ligne seule :
« {VERDICT_OK} » si la réponse n'a besoin d'aucune correction,
« {VERDICT_A_CORRIGER} » sinon."""

CONSIGNE_CORRECTION = """Réécris la RÉPONSE PROPOSÉE en appliquant toutes les corrections de la
CRITIQUE, en t'appuyant uniquement sur le CONTEXTE. Garde ce qui était juste, retire ce qui
n'est pas appuyé par le CONTEXTE, ajoute les citations manquantes et termine par la section
« Sources ». Donne uniquement la réponse finale destinée à l'usager : ne mentionne ni la
critique, ni le brouillon, ni ces consignes."""


def critique_valide(critique: str) -> bool:
    """Vrai si la critique conclut qu'aucune correction n'est nécessaire.

    Seule la dernière occurrence d'un verdict compte (le modèle peut répéter
    la consigne avant de conclure).
    """
    verdicts = re.findall(r"verdict\s*:\s*\**\s*(ok|à corriger|a corriger)", critique, re.IGNORECASE)
    return bool(verdicts) and verdicts[-1].lower() == "ok"


def _bloc_relecture(question: str, contexte: Contexte, reponse: str) -> str:
    return (
        f"CONTEXTE\n{formater_contexte(contexte)}\n\n"
        f"QUESTION\n{question}\n\n"
        f"RÉPONSE PROPOSÉE\n{reponse}"
    )


def construire_messages_critique(question: str, contexte: Contexte, reponse: str) -> list[dict[str, str]]:
    """Messages demandant au modèle de critiquer sa propre réponse (étape « feedback »)."""
    return [
        {"role": "system", "content": CONSIGNE_CRITIQUE},
        {"role": "user", "content": _bloc_relecture(question, contexte, reponse)},
    ]


def construire_messages_correction(
    question: str, contexte: Contexte, reponse: str, critique: str
) -> list[dict[str, str]]:
    """Messages demandant la réponse corrigée (étape « refine »).

    La consigne système d'origine est conservée : la réponse corrigée doit
    respecter les mêmes règles (citations, section « Sources »…).
    """
    return [
        {"role": "system", "content": CONSIGNE_SYSTEME},
        {
            "role": "user",
            "content": f"{_bloc_relecture(question, contexte, reponse)}\n\nCRITIQUE\n{critique}\n\n{CONSIGNE_CORRECTION}",
        },
    ]
