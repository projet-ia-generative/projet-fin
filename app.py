"""Interface de discussion Streamlit de l'assistant Regard 360.

Lancement, depuis la racine du projet :

    streamlit run app.py
"""

from __future__ import annotations

import base64
import html
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import streamlit as st

from moteur import QUESTIONS_EXEMPLES, IndexVide, MoteurRAG
from src.conversations import TITRE_PAR_DEFAUT, Conversation, DepotConversations
from src.embeddings import ErreurEmbedding
from src.modeles import Contexte
from src.ollama_client import OllamaIndisponible, est_modele_embedding, normaliser_nom_modele, nom_modele_valide

st.set_page_config(page_title="Assistant Regard 360", page_icon="📊", layout="wide")

DOSSIER_ASSETS = Path(__file__).resolve().parent / "assets"
LOGO = DOSSIER_ASSETS / "logo.svg"
AVATARS = {"user": ":material/person:", "assistant": ":material/insights:"}
MODELES_SUGGERES = ("llama3.1:8b", "mistral", "qwen2.5:7b", "gemma3:4b")


def appliquer_style() -> None:
    """Charge la feuille de style (assets/style.css) ; les couleurs de base sont dans .streamlit/config.toml."""
    if (DOSSIER_ASSETS / "style.css").exists():
        css = (DOSSIER_ASSETS / "style.css").read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _choisir_exemple() -> None:
    """Mémorise la question choisie puis remet le menu à vide (pour pouvoir la reposer plus tard)."""
    st.session_state.question_exemple = st.session_state.exemple_choisi
    st.session_state.exemple_choisi = None


def bandeau(moteur: MoteurRAG, bloque: bool = False) -> str | None:
    """Bannière fixe (reste visible au défilement) : logo, titre, sources et questions d'exemple.

    Les questions d'exemple sont dans un menu déroulant. Renvoie celle qui
    vient d'être choisie, le cas échéant. Un éclair signale celles dont la
    réponse est déjà prête dans le cache. Quand l'assistant est indisponible
    (``bloque``), seules ces dernières sont proposées.
    """
    logo = ""
    if LOGO.exists():
        donnees = base64.b64encode(LOGO.read_bytes()).decode()
        logo = f'<img src="data:image/svg+xml;base64,{donnees}" alt="">'
    etiquettes = "".join(
        f'<span class="etiquette">{t}</span>'
        for t in ("1 · Plateforme Regard 360", "2 · Données et rapports d’ÉCOBES", "3 · Web en dernier recours")
    )
    choisie = None
    with st.container(key="bandeau"):
        st.markdown(
            f"""<div class="bandeau">{logo}<div>
            <h1>Assistant Regard 360</h1>
            <p>Posez une question sur votre territoire : données Regard 360 et littérature scientifique d’ÉCOBES.</p>
            {etiquettes}</div></div>""",
            unsafe_allow_html=True,
        )
        prets = {q for q in QUESTIONS_EXEMPLES if moteur.config.cache.actif and moteur.cache.contient(q)}
        # Assistant indisponible : seules les questions dont la réponse est en cache restent proposées.
        options = [q for q in QUESTIONS_EXEMPLES if q in prets or not bloque]
        st.selectbox(
            "Exemple de question à poser au modèle",
            options,
            index=None,
            key="exemple_choisi",
            placeholder="👉 Exemple de question à poser au modèle",
            label_visibility="collapsed",
            format_func=lambda q: f"⚡ {q}" if q in prets else q,
            on_change=_choisir_exemple,
            help="⚡ = réponse déjà prête, affichée immédiatement",
        )
        choisie = st.session_state.pop("question_exemple", None)
    return choisie


@st.cache_resource(show_spinner="Chargement de l'index et des données…")
def charger_moteur() -> MoteurRAG:
    """Le moteur (index Chroma, données pandas) est chargé une seule fois par session serveur."""
    return MoteurRAG()


@st.cache_resource
def charger_depot(dossier: str) -> DepotConversations:
    return DepotConversations(Path(dossier))


@dataclass
class EtatPrechargement:
    """Avancement du préchargement des questions d'exemple (lu par l'interface)."""

    etats: dict[str, str] = field(default_factory=dict)
    termine: bool = False

    def noter(self, question: str, etat: str) -> None:
        self.etats[question] = etat

    @property
    def prets(self) -> int:
        return sum(1 for e in self.etats.values() if e in ("pret", "deja en cache"))


@st.cache_resource(show_spinner=False)
def lancer_prechargement(_moteur: MoteurRAG, modele: str) -> EtatPrechargement:
    """Prépare en arrière-plan (une seule fois par modèle) les réponses aux questions d'exemple."""
    etat = EtatPrechargement()

    def travail() -> None:
        try:
            _moteur.precharger_cache(modele, QUESTIONS_EXEMPLES, rappel=etat.noter)
        finally:
            etat.termine = True

    threading.Thread(target=travail, name="prechargement-cache", daemon=True).start()
    return etat


def afficher_sources(contexte: Contexte) -> None:
    """Affiche, sous une réponse, les tableaux et extraits qui l'ont alimentée."""
    st.markdown(f'<span class="origine">Source : {html.escape(contexte.origine)}</span>', unsafe_allow_html=True)
    if contexte.etapes:
        with st.expander("Démarche suivie (plateforme → bases locales → web)"):
            st.markdown("\n".join(f"- {etape}" for etape in contexte.etapes))
    if contexte.raffinement:
        with st.expander(f"Auto-correction Self-Refine ({len(contexte.raffinement)} itération(s))"):
            for etape in contexte.raffinement:
                verdict = "validée sans correction" if etape.valide else "corrigée"
                st.markdown(f"**Itération {etape.iteration} : réponse {verdict}**")
                st.markdown("*Brouillon relu :*")
                st.markdown(etape.brouillon)
                st.markdown("*Autocritique du modèle :*")
                st.markdown(etape.critique)
    if contexte.tableaux:
        with st.expander(f"Données utilisées ({len(contexte.tableaux)} tableaux)"):
            for tableau in contexte.tableaux:
                st.markdown(tableau.markdown)
    if contexte.extraits:
        with st.expander(f"Extraits de documents ({len(contexte.extraits)})"):
            for extrait in contexte.extraits:
                distance = "" if extrait.type == "web" else f" · distance {extrait.distance:.3f}"
                st.markdown(f"**{extrait.reference}**{distance}\n\n{extrait.texte[:500]}…")


def _date_lisible(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%d/%m/%Y à %H:%M")
    except ValueError:
        return iso


def ouvrir_conversation(conversation: Conversation) -> None:
    st.session_state.conversation = conversation


def proposer_annulation(action: str, conversation: Conversation, active: bool) -> None:
    """Mémorise la dernière action réversible (archivage ou suppression) pour le bouton « Annuler »."""
    st.session_state.annulable = {
        "action": action, "id": conversation.identifiant, "titre": conversation.titre, "active": active,
    }


def annuler_action(depot: DepotConversations) -> None:
    """Défait le dernier archivage ou la dernière suppression, et rouvre la conversation si elle l'était."""
    action = st.session_state.pop("annulable", None)
    if not action:
        return
    if action["action"] == "archive":
        depot.archiver(action["id"], archivee=False)
    else:
        depot.restaurer(action["id"])
    if action["active"]:
        conversation = depot.charger(action["id"])
        if conversation is not None:
            st.session_state.conversation = conversation


def bandeau_annulation(depot: DepotConversations) -> None:
    """Message « Conversation archivée / supprimée » avec un bouton Annuler."""
    action = st.session_state.get("annulable")
    if not action:
        return
    verbe = "archivée" if action["action"] == "archive" else "supprimée"
    with st.container(key="annulation"):
        st.markdown(f"Conversation « {html.escape(action['titre'])} » {verbe}.")
        annuler, fermer = st.columns(2)
        annuler.button("Annuler", icon=":material/undo:", key="annuler_action", width="stretch",
                       on_click=annuler_action, args=(depot,))
        fermer.button("OK", key="fermer_annulation", width="stretch",
                      on_click=lambda: st.session_state.pop("annulable", None))


@st.dialog("Supprimer la conversation ?")
def confirmer_suppression(depot: DepotConversations, conversation: Conversation) -> None:
    st.write(f"« {conversation.titre} » va être supprimée.")
    st.caption(
        "Tu pourras encore l'annuler juste après avec le bouton « Annuler » de la barre latérale. "
        "Pour la mettre de côté sans la supprimer, utilise plutôt « Archiver »."
    )
    annuler, supprimer = st.columns(2)
    if annuler.button("Garder", width="stretch"):
        st.rerun()
    if supprimer.button("Supprimer", icon=":material/delete:", width="stretch", key="confirmer_suppression"):
        active = st.session_state.conversation.identifiant == conversation.identifiant
        depot.supprimer(conversation.identifiant)
        if active:
            st.session_state.conversation = depot.creer()
        proposer_annulation("suppression", conversation, active)
        st.rerun()


def ligne_conversation(depot: DepotConversations, conversation: Conversation, archivee: bool) -> None:
    """Une conversation dans la barre latérale : l'ouvrir, et un menu d'actions."""
    active = st.session_state.conversation.identifiant == conversation.identifiant
    titre, menu = st.columns([0.82, 0.18], vertical_alignment="center")
    if titre.button(
        conversation.titre, key=f"ouvrir_{conversation.identifiant}", type="primary" if active else "tertiary",
        width="stretch", help=f"Modifiée le {_date_lisible(conversation.modifiee_le)}",
    ):
        ouvrir_conversation(conversation)
        st.rerun()
    with menu.popover("", icon=":material/more_vert:", help="Actions"):
        nouveau = st.text_input("Renommer", conversation.titre, key=f"titre_{conversation.identifiant}")
        if st.button("Enregistrer le nom", key=f"renommer_{conversation.identifiant}", icon=":material/edit:"):
            depot.renommer(conversation.identifiant, nouveau)
            if active:
                st.session_state.conversation.titre = nouveau.strip() or conversation.titre
            st.rerun()
        if archivee:
            if st.button("Désarchiver", key=f"desarchiver_{conversation.identifiant}", icon=":material/unarchive:"):
                depot.archiver(conversation.identifiant, archivee=False)
                st.toast("Conversation restaurée.", icon=":material/unarchive:")
                st.rerun()
        elif st.button("Archiver", key=f"archiver_{conversation.identifiant}", icon=":material/archive:"):
            depot.archiver(conversation.identifiant)
            if active:
                st.session_state.conversation = depot.creer()
            proposer_annulation("archive", conversation, active)
            st.rerun()
        st.divider()
        if st.button("Supprimer…", key=f"supprimer_{conversation.identifiant}", icon=":material/delete:",
                     width="stretch"):
            confirmer_suppression(depot, conversation)


def panneau_conversations(depot: DepotConversations) -> None:
    """Nouvelle conversation, conversations récentes et archives."""
    if st.button("Nouvelle conversation", icon=":material/add_comment:", type="primary", width="stretch"):
        st.session_state.conversation = depot.creer()
        st.rerun()
    bandeau_annulation(depot)
    actives = depot.lister()
    st.markdown("**Conversations**")
    if not actives:
        st.caption("Aucune conversation enregistrée pour l'instant.")
    for conversation in actives:
        ligne_conversation(depot, conversation, archivee=False)
    archives = depot.lister(archivees=True)
    if archives:
        with st.expander(f"Archives ({len(archives)})", icon=":material/inventory_2:"):
            for conversation in archives:
                ligne_conversation(depot, conversation, archivee=True)


@dataclass
class Reglages:
    modele: str | None
    temperature: float
    k: int
    indisponible: str | None   # explication quand l'assistant ne peut pas répondre


def barre_laterale(moteur: MoteurRAG, depot: DepotConversations) -> Reglages:
    """Conversations, choix (ou ajout) du modèle Ollama et réglages avancés."""
    with st.sidebar:
        if LOGO.exists():
            st.logo(str(LOGO), size="large")
        panneau_conversations(depot)
        st.divider()

        st.header("Réglages")
        indisponible = None
        ollama_arrete = False
        try:
            modeles = moteur.ollama.lister_modeles()
            if not modeles:
                indisponible = (
                    "Aucun modèle de langage n'est installé dans Ollama. Ajoute-en un dans « Réglages avancés » "
                    "(« Ajouter un modèle », par exemple `llama3.2:3b`) ou dans un terminal "
                    "(`ollama pull llama3.2:3b`), puis clique sur « Réessayer »."
                )
        except OllamaIndisponible:
            modeles = []
            ollama_arrete = True
            indisponible = (
                "Ollama, le programme qui fait tourner le modèle de langage, ne répond pas. "
                "Lance l'application Ollama (ou `ollama serve` dans un terminal, ou encore `lancer_app.bat`), "
                "puis clique sur « Réessayer »."
            )

        # Un modèle qui vient d'être ajouté est sélectionné d'office (avant de créer le menu).
        nouveau = st.session_state.pop("modele_a_selectionner", None)
        if nouveau in modeles:
            st.session_state.modele_choisi = nouveau
        if st.session_state.get("modele_choisi") not in modeles:
            defaut = moteur.config.ollama.modele_defaut
            st.session_state.modele_choisi = defaut if defaut in modeles else (modeles[0] if modeles else None)
        modele = st.selectbox("Modèle de langage (Ollama)", modeles, key="modele_choisi") if modeles else None
        if modele is None:
            st.caption("Aucun modèle disponible.")
        if message := st.session_state.pop("message_modele", None):
            st.success(message, icon=":material/check_circle:")

        # Sans aucun modèle installé, le volet s'ouvre pour proposer « Ajouter un modèle ».
        with st.expander("Réglages avancés", icon=":material/tune:", expanded=not modeles and not ollama_arrete):
            temperature = st.slider(
                "Température", 0.0, 1.0, moteur.config.ollama.temperature, 0.05,
                help="Part de hasard dans la rédaction. Basse (0,2) : réponses stables et chiffres recopiés "
                     "fidèlement. Haute : formulations plus variées, mais risque d'erreur plus grand.",
            )
            k = st.slider(
                "Extraits de documents", 2, 12, moteur.config.recherche.k_documents,
                help="Nombre de passages de rapports PDF transmis au modèle. Plus : contexte plus riche "
                     "mais réponse plus lente. Les questions chiffrées en utilisent au plus 2.",
            )
            if not ollama_arrete:
                ajouter_modele(moteur, modeles)

        if moteur.config.cache.actif:
            st.divider()
            if st.button("Vider le cache", icon=":material/delete_sweep:", width="stretch", key="vider_cache",
                         help="Efface les réponses mémorisées (pas les conversations) ; "
                              "celles des questions d'exemple sont ensuite préparées de nouveau."):
                moteur.cache.vider()
                lancer_prechargement.clear()   # relance le préchargement des questions d'exemple
                st.toast("Cache vidé : les réponses d'exemple vont être préparées de nouveau.")
                st.rerun()
    return Reglages(modele, temperature, k, indisponible)


def ajouter_modele(moteur: MoteurRAG, installes: list[str]) -> None:
    """Formulaire « Ajouter un modèle » (dans « Réglages avancés ») : télécharge un modèle Ollama puis le sélectionne.

    Le modèle est récupéré dans la bibliothèque d'Ollama (https://ollama.com/library),
    comme avec ``ollama pull <nom>`` dans un terminal. Il reste ensuite installé et
    apparaît dans le menu des modèles à chaque lancement.
    """
    st.markdown("**Ajouter un modèle**")
    with st.form("form_ajout_modele", clear_on_submit=False, border=False):
        saisie = st.text_input(
            "Nom du modèle",
            placeholder="ex. llama3.1:8b",
            help="Nom tel qu'il apparaît sur ollama.com/library, avec son étiquette de taille "
                 f"après les deux-points. Exemples : {', '.join(MODELES_SUGGERES)}.",
        )
        envoye = st.form_submit_button("Télécharger et utiliser", icon=":material/download:", width="stretch")
    st.caption(
        "Le téléchargement peut peser plusieurs Go et prendre quelques minutes : garde la page ouverte. "
        "Un modèle de 7–8 milliards de paramètres suit mieux les consignes qu'un modèle de 1–3 milliards."
    )
    if not envoye:
        return
    nom = normaliser_nom_modele(saisie)
    if not nom_modele_valide(nom):
        st.error(f"Indique un nom de modèle valide, par exemple {MODELES_SUGGERES[0]}.", icon=":material/error:")
        return
    if est_modele_embedding(nom):
        st.error(
            f"« {nom} » est un modèle d'embedding : il sert à vectoriser les documents, pas à rédiger "
            "des réponses. Choisis un modèle de discussion (ex. llama3.1:8b).",
            icon=":material/error:",
        )
        return
    if nom in installes or f"{nom}:latest" in installes:
        st.session_state.modele_a_selectionner = nom if nom in installes else f"{nom}:latest"
        st.session_state.message_modele = f"« {nom} » est déjà installé : il est maintenant sélectionné."
        st.rerun()

    barre = st.progress(0.0, text=f"Connexion à Ollama pour « {nom} »…")
    try:
        for etape in moteur.ollama.telecharger_modele(nom):
            texte = f"{nom} : {etape.statut}"
            if etape.fraction is not None:
                texte += f" ({etape.fraction:.0%})"
            barre.progress(etape.fraction if etape.fraction is not None else 0.0, text=texte)
    except (ValueError, OllamaIndisponible) as erreur:
        barre.empty()
        st.error(str(erreur), icon=":material/error:")
        return
    barre.empty()
    # Ollama range les modèles sans étiquette sous « nom:latest ».
    st.session_state.modele_a_selectionner = nom if ":" in nom else f"{nom}:latest"
    st.session_state.message_modele = f"Modèle « {nom} » ajouté et sélectionné."
    st.rerun()


def afficher_mention_cache(infos: dict) -> None:
    """Indique qu'une réponse vient du cache, et de quelle question."""
    texte = f"Réponse instantanée tirée du cache (préparée le {_date_lisible(infos.get('cree_le', ''))}"
    if infos.get("similarite", 1) < 1:
        texte += f", pour la question similaire « {infos.get('question', '')} »"
    st.caption(f":material/bolt: {texte})")


def _retirer_dernier_echange(depot: DepotConversations, conversation: Conversation) -> str:
    """Enlève la dernière question et sa réponse ; renvoie la question."""
    question = conversation.messages[-2]["content"]
    del conversation.messages[-2:]
    if conversation.messages:
        depot.enregistrer(conversation)
    else:
        conversation.titre = TITRE_PAR_DEFAUT   # la nouvelle question donnera le titre
    # Sinon le fichier garde l'ancien échange jusqu'à ce que la nouvelle réponse le remplace :
    # la conversation reste visible dans la barre latérale pendant la recherche.
    return question


def relancer_recherche(depot: DepotConversations, conversation: Conversation) -> None:
    """Retire la dernière réponse (venue du cache) et repose la question sans passer par le cache."""
    question = _retirer_dernier_echange(depot, conversation)
    st.session_state.question_en_attente = {"texte": question, "ignorer_cache": True}


def demander_arret() -> None:
    st.session_state.arret_demande = True


def recuperer_generation_interrompue(depot: DepotConversations) -> None:
    """Après un clic sur « Arrêter » (ou toute action pendant la rédaction), garde le début de réponse.

    Streamlit interrompt le script dès qu'un bouton est cliqué : la
    génération en cours est notée dans ``st.session_state.generation`` au fil
    de l'eau, et on l'enregistre ici au passage suivant.
    """
    generation = st.session_state.pop("generation", None)
    arret = st.session_state.pop("arret_demande", False)
    if not generation:
        return
    conversation = st.session_state.conversation
    if conversation.identifiant != generation["conversation_id"]:
        # l'usager a changé de conversation pendant la rédaction : on range la réponse dans la bonne
        conversation = depot.charger(generation["conversation_id"]) or Conversation(
            identifiant=generation["conversation_id"]
        )
    debut = generation["texte"].strip()
    if debut:
        texte = debut + "\n\n*Réponse interrompue avant la fin.*"
    else:
        texte = "*Recherche arrêtée avant la réponse. Utilise « Modifier » pour reposer la question.*"
    # La question est gardée dans la conversation : l'usager peut la modifier ou la renvoyer.
    conversation.ajouter_echange(generation["question"], texte, generation["contexte"], interrompue=True)
    depot.enregistrer(conversation)
    if arret:
        message = "le début de la réponse est conservé" if debut else "la question est conservée"
        st.toast(f"Génération arrêtée : {message}.", icon=":material/stop_circle:")


def editer_question(depot: DepotConversations, conversation: Conversation, question: str, bloque: bool) -> None:
    """Formulaire « Modifier la question » : remplace le dernier échange par la question corrigée."""
    with st.form("edition"):
        nouvelle = st.text_area("Modifier la question", question, label_visibility="collapsed")
        st.caption("La réponse actuelle sera remplacée par une nouvelle réponse.")
        envoyer, annuler = st.columns(2)
        if envoyer.form_submit_button("Renvoyer", type="primary", icon=":material/send:", disabled=bloque):
            if nouvelle.strip():
                _retirer_dernier_echange(depot, conversation)
                st.session_state.question_en_attente = {"texte": nouvelle.strip(), "ignorer_cache": False}
            st.session_state.edition_active = False
            st.rerun()
        if annuler.form_submit_button("Annuler"):
            st.session_state.edition_active = False
            st.rerun()


def afficher_conversation(depot: DepotConversations, conversation: Conversation, bloque: bool) -> None:
    """Messages de la conversation, avec les actions sur le dernier échange."""
    dernier = len(conversation.messages) - 1
    for i, message in enumerate(conversation.messages):
        with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
            derniere_question = message["role"] == "user" and i == dernier - 1
            if derniere_question and st.session_state.get("edition_active"):
                editer_question(depot, conversation, message["content"], bloque)
                continue
            st.markdown(message["content"])
            if derniere_question:
                st.button("Modifier", icon=":material/edit:", key="modifier", type="tertiary", disabled=bloque,
                          help="Corriger la question et obtenir une nouvelle réponse",
                          on_click=lambda: st.session_state.update(edition_active=True))
            if message.get("cache"):
                afficher_mention_cache(message["cache"])
            if message.get("contexte"):
                afficher_sources(message["contexte"])
            if message.get("cache") and i == dernier:
                st.button(
                    "Relancer la recherche", icon=":material/refresh:", key="relancer", type="tertiary",
                    help="Ignore le cache et refait la recherche complète (données à jour)",
                    on_click=relancer_recherche, args=(depot, conversation), disabled=bloque,
                )


def generer_reponse(moteur: MoteurRAG, conversation: Conversation, question: str,
                    historique: list[dict[str, str]], reglages: Reglages) -> tuple[str, Contexte] | None:
    """Recherche (étapes affichées en direct) puis rédaction diffusée, avec un bouton « Arrêter »."""
    zone_arret = st.empty()
    zone_arret.button("Arrêter", icon=":material/stop_circle:", key="arreter", on_click=demander_arret,
                      help="Interrompt la recherche ou la rédaction ; le début de réponse est conservé")
    st.session_state.generation = {
        "conversation_id": conversation.identifiant, "question": question, "texte": "", "contexte": None,
    }
    statut = st.status("Recherche en cours…", expanded=True)

    def suivi(message: str) -> None:
        statut.update(label=message, expanded=True)
        statut.markdown(f"- {message}")

    try:
        flux, contexte = moteur.repondre_en_continu(
            question, reglages.modele, historique, reglages.temperature, reglages.k, suivi
        )
        st.session_state.generation["contexte"] = contexte
        statut.update(label="Rédaction de la réponse…", state="running", expanded=True)
        zone = st.empty()
        texte = ""
        for morceau in flux:
            texte += morceau
            st.session_state.generation["texte"] = texte
            zone.markdown(texte + " ▌")
        zone.markdown(texte)
    except (IndexVide, ErreurEmbedding, OllamaIndisponible) as erreur:
        st.session_state.pop("generation", None)
        statut.update(label="La recherche a échoué", state="error", expanded=False)
        zone_arret.empty()
        st.error(f"{erreur}\n\nCorrige le problème puis repose la question.")
        return None
    st.session_state.pop("generation", None)
    statut.update(label="Recherche terminée", state="complete", expanded=False)
    zone_arret.empty()
    return texte, contexte


def main() -> None:
    appliquer_style()
    moteur = charger_moteur()
    depot = charger_depot(str(moteur.config.chemins.dossier_conversations))
    if "conversation" not in st.session_state:
        st.session_state.conversation = depot.creer()
    recuperer_generation_interrompue(depot)
    reglages = barre_laterale(moteur, depot)
    bloque = reglages.indisponible is not None
    exemple = bandeau(moteur, bloque)
    if reglages.modele and moteur.config.cache.actif and moteur.config.cache.prechargement:
        lancer_prechargement(moteur, reglages.modele)

    conversation: Conversation = st.session_state.conversation
    afficher_conversation(depot, conversation, bloque)

    if bloque:
        with st.container(key="indisponible"):
            st.warning(reglages.indisponible, icon=":material/power_off:")
            st.caption("Les questions d'exemple marquées ⚡ restent disponibles : leur réponse est déjà prête.")
            st.button("Réessayer", icon=":material/refresh:", key="reessayer")

    en_attente = st.session_state.pop("question_en_attente", None)
    saisie = st.chat_input(
        "Saisie désactivée : l'assistant est indisponible (voir le message ci-dessus)" if bloque
        else "Ex. : Quel est le taux de faible revenu au Saguenay–Lac-Saint-Jean ?",
        disabled=bloque,
    )
    question = saisie or exemple or (en_attente or {}).get("texte")
    if not question:
        return
    ignorer_cache = bool(en_attente and question == en_attente["texte"] and en_attente["ignorer_cache"])
    st.session_state.pop("annulable", None)
    st.session_state.edition_active = False

    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)

    historique_llm = conversation.historique_llm()
    entree = None if ignorer_cache else moteur.chercher_en_cache(question, historique_llm)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        if entree is not None:
            reponse, contexte = entree.reponse, entree.contexte
            infos_cache = {"question": entree.question, "cree_le": entree.cree_le, "similarite": entree.similarite}
            st.markdown(reponse)
        else:
            infos_cache = None
            if bloque:
                st.warning(reglages.indisponible, icon=":material/power_off:")
                return
            resultat = generer_reponse(moteur, conversation, question, historique_llm, reglages)
            if resultat is None:
                return
            reponse, contexte = resultat
            moteur.mettre_en_cache(question, reponse, contexte, reglages.modele, historique_llm)

    extra = {"cache": infos_cache} if infos_cache else {}
    conversation.ajouter_echange(question, reponse, contexte, **extra)
    depot.enregistrer(conversation)
    st.rerun()   # met à jour la liste des conversations


if __name__ == "__main__":
    main()
