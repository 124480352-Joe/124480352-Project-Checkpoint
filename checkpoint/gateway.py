"""Gateway: the single entry point for the screens.

It sends each request to the right service and turns their errors into plain
replies. There is no sign-in in the prototype (one user, one machine)."""
from dataclasses import asdict

from flask import Flask, jsonify, render_template, request

from checkpoint.review_service import (AlreadyDecided, CardNotFound, EvidenceNotOpened,
                                       ReviewError)
from checkpoint.setup_service import SetupError


def _slim(card: dict) -> dict:
    keys = ("card_id", "claim_text", "speaker", "on_brief", "status", "verdict",
            "decision", "edited_verdict", "start_s", "checked")
    return {k: card[k] for k in keys}


def _usage(services) -> dict:
    """The counters shown on the live page, so nothing runs up unseen."""
    budget, retriever = services.budget, services.retriever
    return {"source_searches": getattr(retriever, "requests", 0),
            "source_retries": getattr(retriever, "retried", 0),
            "llm_calls": budget.used if budget else 0,
            "llm_limit": budget.limit if budget else 0,
            "llm_mode": services.settings.llm_mode,
            "transcriber_mode": services.settings.transcriber_mode,
            "input": "microphone" if services.settings.audio_source == "mic" else "recording"}


def create_gateway(services) -> Flask:
    app = Flask(__name__, template_folder="review_ui/templates", static_folder="review_ui/static")
    review, setup_store = services.review, services.setup_store

    def error(message: str, code: int):
        return jsonify({"error": message}), code

    # ------------------------------------------------------------ pages
    @app.get("/")
    def setup_page():
        return render_template("setup.html")

    @app.get("/live/<session_id>")
    def live_page(session_id):
        if setup_store.get(session_id) is None:
            return "Debate not found", 404
        return render_template("live.html", session_id=session_id,
                               demo_controls=services.settings.demo_controls)

    @app.get("/card/<card_id>")
    def card_page(card_id):
        if review.get_card(card_id) is None:
            return "Card not found", 404
        return render_template("card.html", card_id=card_id)

    # ------------------------------------------------------------ API
    @app.get("/api/sources")
    def sources():
        return jsonify([asdict(i) for i in services.registry.catalogue()])

    @app.post("/api/sessions")
    def create_session():
        body = request.get_json(silent=True) or {}
        try:
            session = services.setup.create_session(body.get("title"), body.get("topics"),
                                                    body.get("key_terms"), body.get("source_ids"))
        except SetupError as err:
            return error(str(err), 400)
        return jsonify({"session_id": session.session_id}), 201

    @app.post("/api/sessions/<session_id>/start")
    def start(session_id):
        try:
            services.runner.start(session_id)
        except KeyError:
            return error("Debate not found.", 404)
        return jsonify({"started": True}), 202

    @app.post("/api/sessions/<session_id>/stop")
    def stop(session_id):
        if setup_store.get(session_id) is None:
            return error("Debate not found.", 404)
        services.runner.stop(session_id)
        return jsonify({"stopping": True}), 202

    @app.get("/api/sessions/<session_id>/cards")
    def cards(session_id):
        session = setup_store.get(session_id)
        if session is None:
            return error("Debate not found.", 404)
        return jsonify({"title": session.brief.title,
                        "banner": review.get_banner(session_id),
                        "finished": services.runner.is_finished(session_id),
                        "usage": _usage(services),
                        "outages": services.outage.broken(),
                        "mic": services.runner.live_status(session_id),
                        "transcript": services.pipeline.transcript.lines(session_id),
                        "cards": [_slim(c) for c in review.list_cards(session_id)]})

    @app.post("/api/demo/outage")
    def outage():
        """Switch one part off or on, to show how the app copes. Only when demo controls are enabled."""
        if not services.settings.demo_controls:
            return error("Demo controls are switched off.", 403)
        body = request.get_json(silent=True) or {}
        try:
            services.outage.set(body.get("component", ""), bool(body.get("broken")))
        except ValueError as err:
            return error(str(err), 400)
        return jsonify({"outages": services.outage.broken()})

    @app.get("/api/cards/<card_id>")
    def card(card_id):
        found = review.get_card(card_id)
        if found is None:
            return error("Card not found.", 404)
        found["source_names"] = {i.source_id: i.name for i in services.registry.catalogue()}
        return jsonify(found)

    @app.post("/api/cards/<card_id>/opened")
    def opened(card_id):
        try:
            review.mark_evidence_opened(card_id)
        except CardNotFound:
            return error("Card not found.", 404)
        return jsonify({"ok": True})

    @app.post("/api/cards/<card_id>/decision")
    def decision(card_id):
        body = request.get_json(silent=True) or {}
        try:
            result = review.decide(card_id, body.get("decision", ""), body.get("note", ""),
                                   body.get("edited_verdict", ""))
        except CardNotFound:
            return error("Card not found.", 404)
        except (AlreadyDecided, EvidenceNotOpened) as err:
            return error(str(err), 409)
        except ReviewError as err:
            return error(str(err), 400)
        return jsonify(_slim(result))

    return app
