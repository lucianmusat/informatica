from unittest.mock import Mock, call

import pytest
from streamlit.testing.v1 import AppTest

import app
from access import Access


class SignedInUser(dict):
    is_logged_in = True


@pytest.mark.parametrize("email, verified", [
    ("other@example.com", True),
    ("amibadesign@gmail.com", False),
])
def test_ineligible_account_cannot_route_to_briareix(monkeypatch, email, verified):
    monkeypatch.setattr(app.st, "user", SignedInUser(email=email, email_verified=verified))
    status = Mock(return_value="ready")
    monkeypatch.setattr(app, "big_status", status)

    assert app.pick_backend("big") is app.SMALL
    status.assert_not_called()


def test_model_choice_tracks_availability_and_resets_on_account_switch(monkeypatch):
    user = SignedInUser(email="amibadesign@gmail.com", email_verified=True)
    monkeypatch.setattr(app.st, "user", user)
    monkeypatch.setattr(app, "check_access", Mock(return_value=Access.APPROVED))
    status = Mock(return_value="warming")
    monkeypatch.setattr(app, "big_status", status)
    page = AppTest.from_string("""
import app
if app.gate().allowed:
    app.render_model_choice()
""").run()

    assert not page.exception
    assert page.selectbox[0].options == [app.backend_label(app.SMALL)]
    assert "warming up" in page.caption[0].value

    status.return_value = "ready"
    page.run()
    assert page.selectbox[0].options == [app.backend_label(app.SMALL), app.backend_label(app.BIG)]
    assert page.selectbox[0].value == "big"
    page.selectbox[0].select("small").run()
    assert page.selectbox[0].value == "small"

    status.return_value = "down"
    page.run()
    assert page.selectbox[0].value == "small"
    assert "unavailable" in page.caption[0].value

    status.return_value = "ready"
    page.run()
    page.selectbox[0].select("big").run()
    user["email"] = "other@example.com"
    status.reset_mock()
    page.run()
    assert not page.exception
    assert not page.selectbox
    assert app.MODEL_CHOICE_KEY not in page.session_state
    status.assert_not_called()


def test_selected_model_falls_back_to_kottos_if_stream_fails(monkeypatch):
    monkeypatch.setattr(app.st, "user", SignedInUser(email=app.BIG_MODEL_EMAIL, email_verified=True))
    status = Mock(return_value="ready")
    monkeypatch.setattr(app, "big_status", status)
    placeholder = Mock()
    monkeypatch.setattr(app.st, "empty", Mock(return_value=placeholder))
    stream = Mock(side_effect=[ConnectionError("Ollama went offline"), ("reply", {})])
    monkeypatch.setattr(app, "_stream_from", stream)
    mark_down = Mock()
    monkeypatch.setattr(app, "mark_big_down", mark_down)

    assert app.pick_backend("small") is app.SMALL
    status.assert_not_called()
    messages = []
    assert app.stream_reply(messages, "big") == ("reply", app.SMALL, {})
    assert stream.call_args_list == [call(app.BIG, messages, placeholder), call(app.SMALL, messages, placeholder)]
    mark_down.assert_called_once_with()
