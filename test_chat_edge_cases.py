import asyncio
import json

import pytest
from starlette.responses import StreamingResponse
from pydantic import ValidationError

from src.api.routes import chat


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_query_request_rejects_empty_query(query):
    with pytest.raises(ValidationError):
        chat.QueryRequest(query=query)


@pytest.mark.parametrize("k", [0, -1, 11, 1000])
def test_query_request_rejects_out_of_range_k(k):
    with pytest.raises(ValidationError):
        chat.QueryRequest(query="test", k=k)


@pytest.mark.parametrize("k", [1, 5, 10])
def test_query_request_accepts_boundary_k(k):
    req = chat.QueryRequest(query="  test query  ", k=k)
    assert req.query == "test query"
    assert req.k == k


def test_query_request_normalizes_uuid():
    req = chat.QueryRequest(
        query="test",
        session_id=" 123e4567-e89b-12d3-a456-426614174000 ",
    )
    assert req.session_id == "123e4567-e89b-12d3-a456-426614174000"


@pytest.mark.parametrize(
    "session_id",
    ["not-a-uuid", "123", "00000000-0000-0000-0000-00000000000"],
)
def test_query_request_rejects_malformed_uuid(session_id):
    with pytest.raises(ValidationError):
        chat.QueryRequest(query="test", session_id=session_id)


def test_stream_does_not_log_error_events(monkeypatch):
    logged = []

    monkeypatch.setattr(
        chat,
        "answer_query_stream",
        lambda query, **kwargs: iter([
            json.dumps({"stage": "retrieving"}) + "\n",
            json.dumps({"stage": "error", "detail": "backend unavailable"}) + "\n",
        ]),
    )
    monkeypatch.setattr(chat, "log_chat_history", lambda **kwargs: logged.append(kwargs))

    async def collect():
        return [
            event async for event in chat.stream_query_and_log(
                "test",
                k=5,
                session_id=None,
                current_user="alice",
            )
        ]

    events = asyncio.run(collect())

    assert len(events) == 2
    assert logged == []


def test_stream_logs_only_successful_done_answer(monkeypatch):
    logged = []

    monkeypatch.setattr(
        chat,
        "answer_query_stream",
        lambda query, **kwargs: iter([
            json.dumps({"stage": "done", "answer": "The answer"}) + "\n",
        ]),
    )
    monkeypatch.setattr(chat, "log_chat_history", lambda **kwargs: logged.append(kwargs))

    async def collect():
        return [
            event async for event in chat.stream_query_and_log(
                "test",
                k=5,
                session_id=None,
                current_user="alice",
            )
        ]

    asyncio.run(collect())

    assert logged == [{
        "username": "alice",
        "session_id": None,
        "query": "test",
        "answer": "The answer",
    }]


def run_mock_stream(monkeypatch, events):
    logged = []
    monkeypatch.setattr(
        chat,
        "answer_query_stream",
        lambda query, **kwargs: iter([
            event if isinstance(event, str) else json.dumps(event) + "\n"
            for event in events
        ]),
    )
    monkeypatch.setattr(chat, "log_chat_history", lambda **kwargs: logged.append(kwargs))

    async def collect():
        return [
            event async for event in chat.stream_query_and_log(
                "test",
                k=5,
                session_id=None,
                current_user="alice",
            )
        ]

    streamed = asyncio.run(collect())
    return streamed, logged


def test_valid_done_event_is_persisted_once(monkeypatch):
    streamed, logged = run_mock_stream(monkeypatch, [
        {"stage": "done", "answer": "The answer", "error": None},
    ])

    assert len(streamed) == 1
    assert len(logged) == 1
    assert logged[0]["answer"] == "The answer"


def test_error_before_done_prevents_persistence(monkeypatch):
    _, logged = run_mock_stream(monkeypatch, [
        {"stage": "error", "detail": "retrieval failed"},
        {"stage": "done", "answer": "Late answer", "error": None},
    ])

    assert logged == []


def test_done_followed_by_error_freezes_success(monkeypatch):
    _, logged = run_mock_stream(monkeypatch, [
        {"stage": "done", "answer": "First answer", "error": None},
        {"stage": "error", "detail": "later failure"},
    ])

    assert len(logged) == 1
    assert logged[0]["answer"] == "First answer"


def test_error_followed_by_done_freezes_error(monkeypatch):
    _, logged = run_mock_stream(monkeypatch, [
        {"stage": "error", "detail": "retrieval failed"},
        {"stage": "done", "answer": "Late answer", "error": None},
    ])

    assert logged == []


def test_multiple_done_events_persist_only_first(monkeypatch):
    _, logged = run_mock_stream(monkeypatch, [
        {"stage": "done", "answer": "First answer", "error": None},
        {"stage": "done", "answer": "Second answer", "error": None},
    ])

    assert len(logged) == 1
    assert logged[0]["answer"] == "First answer"


@pytest.mark.parametrize("done_payload", [
    {"stage": "done"},
    {"stage": "done", "answer": None},
    {"stage": "done", "answer": ""},
    {"stage": "done", "answer": "   "},
])
def test_done_with_missing_or_empty_answer_is_not_persisted(monkeypatch, done_payload):
    _, logged = run_mock_stream(monkeypatch, [done_payload])
    assert logged == []


def test_done_with_non_null_error_is_not_persisted(monkeypatch):
    _, logged = run_mock_stream(monkeypatch, [
        {"stage": "done", "answer": "Unsuccessful answer", "error": "generation failed"},
    ])
    assert logged == []


def test_malformed_json_is_not_persisted(monkeypatch):
    _, logged = run_mock_stream(monkeypatch, ["not-json\n"])
    assert logged == []


def test_interrupted_stream_without_terminal_event_is_not_persisted(monkeypatch):
    _, logged = run_mock_stream(monkeypatch, [
        {"stage": "retrieving"},
        {"stage": "reranking"},
    ])
    assert logged == []


def test_closing_outer_generator_closes_inner(monkeypatch):
    inner_closed = []
    logged = []

    def inner_stream():
        try:
            yield json.dumps({"stage": "retrieving"}) + "\n"
            yield json.dumps({
                "stage": "done",
                "answer": "Should not be persisted",
                "error": None,
            }) + "\n"
        finally:
            inner_closed.append(True)

    monkeypatch.setattr(
        chat,
        "answer_query_stream",
        lambda query, **kwargs: inner_stream(),
    )
    monkeypatch.setattr(chat, "log_chat_history", lambda **kwargs: logged.append(kwargs))

    async def close_during_yield():
        outer = chat.stream_query_and_log("test", k=5, session_id=None, current_user="alice")
        first = await anext(outer)
        await outer.aclose()
        return first

    first = asyncio.run(close_during_yield())

    assert "retrieving" in first
    assert inner_closed == [True]
    assert logged == []


def test_closing_outer_generator_before_iteration_does_not_create_inner(monkeypatch):
    created = []
    logged = []

    def inner_stream():
        created.append(True)
        yield json.dumps({"stage": "retrieving"}) + "\n"

    monkeypatch.setattr(
        chat,
        "answer_query_stream",
        lambda query, **kwargs: inner_stream(),
    )
    monkeypatch.setattr(chat, "log_chat_history", lambda **kwargs: logged.append(kwargs))

    async def close_before_start():
        outer = chat.stream_query_and_log("test", k=5, session_id=None, current_user="alice")
        await outer.aclose()

    asyncio.run(close_before_start())

    assert created == []
    assert logged == []


def test_closing_outer_generator_after_done_persists_once(monkeypatch):
    inner_closed = []
    logged = []

    def inner_stream():
        try:
            yield json.dumps({
                "stage": "done",
                "answer": "Completed answer",
                "error": None,
            }) + "\n"
        finally:
            inner_closed.append(True)

    monkeypatch.setattr(
        chat,
        "answer_query_stream",
        lambda query, **kwargs: inner_stream(),
    )
    monkeypatch.setattr(chat, "log_chat_history", lambda **kwargs: logged.append(kwargs))

    async def close_after_done():
        outer = chat.stream_query_and_log("test", k=5, session_id=None, current_user="alice")
        done_event = await anext(outer)
        await outer.aclose()
        return done_event

    done_event = asyncio.run(close_after_done())

    assert "Completed answer" in done_event
    assert inner_closed == [True]
    assert len(logged) == 1
    assert logged[0]["answer"] == "Completed answer"


def test_inner_exception_immediately_after_done_prevents_persistence(monkeypatch):
    inner_closed = []
    logged = []

    def inner_stream():
        try:
            yield json.dumps({
                "stage": "done",
                "answer": "Premature answer",
                "error": None,
            }) + "\n"
            raise RuntimeError("unexpected failure after done")
        finally:
            inner_closed.append(True)

    monkeypatch.setattr(
        chat,
        "answer_query_stream",
        lambda query, **kwargs: inner_stream(),
    )
    monkeypatch.setattr(chat, "log_chat_history", lambda **kwargs: logged.append(kwargs))

    async def consume():
        outer = chat.stream_query_and_log("test", k=5, session_id=None, current_user="alice")
        assert "Premature answer" in await anext(outer)
        await anext(outer)

    with pytest.raises(RuntimeError, match="unexpected failure after done"):
        asyncio.run(consume())

    assert inner_closed == [True]
    assert logged == []


def test_inner_exception_before_done_prevents_persistence(monkeypatch):
    logged = []

    def inner_stream():
        yield json.dumps({"stage": "retrieving"}) + "\n"
        raise RuntimeError("unexpected failure before done")

    monkeypatch.setattr(
        chat,
        "answer_query_stream",
        lambda query, **kwargs: inner_stream(),
    )
    monkeypatch.setattr(chat, "log_chat_history", lambda **kwargs: logged.append(kwargs))

    async def consume():
        outer = chat.stream_query_and_log("test", k=5, session_id=None, current_user="alice")
        assert "retrieving" in await anext(outer)
        await anext(outer)

    with pytest.raises(RuntimeError, match="unexpected failure before done"):
        asyncio.run(consume())

    assert logged == []


def test_starlette_disconnect_during_stream_closes_inner_without_persistence(monkeypatch):
    inner_closed = []
    logged = []
    disconnected = asyncio.Event()
    sent_messages = []

    def inner_stream():
        try:
            yield json.dumps({"stage": "retrieving"}) + "\n"
            yield json.dumps({"stage": "reranking"}) + "\n"
        finally:
            inner_closed.append(True)

    monkeypatch.setattr(
        chat,
        "answer_query_stream",
        lambda query, **kwargs: inner_stream(),
    )
    monkeypatch.setattr(chat, "log_chat_history", lambda **kwargs: logged.append(kwargs))

    async def run_disconnect():
        response = StreamingResponse(
            chat.stream_query_and_log("test", k=5, session_id=None, current_user="alice"),
            media_type="application/x-ndjson",
        )

        received_request = False

        async def receive():
            nonlocal received_request
            if not received_request:
                received_request = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent_messages.append(message)
            if message["type"] == "http.response.body":
                body = message.get("body", b"")
                if b"retrieving" in body:
                    disconnected.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/query",
            "raw_path": b"/query",
            "query_string": b"",
            "root_path": "",
            "headers": [],
            "client": ("testclient", 123),
            "server": ("testserver", 80),
        }

        await response(scope, receive, send)

    asyncio.run(run_disconnect())

    assert inner_closed == [True]
    assert logged == []
    assert any(
        b"retrieving" in message.get("body", b"")
        for message in sent_messages
        if message["type"] == "http.response.body"
    )


def test_inner_exception_closes_inner_and_is_not_persisted(monkeypatch):
    inner_closed = []
    logged = []

    def failing_inner():
        try:
            yield json.dumps({"stage": "retrieving"}) + "\n"
            raise RuntimeError("pipeline failed")
        finally:
            inner_closed.append(True)

    monkeypatch.setattr(
        chat,
        "answer_query_stream",
        lambda query, **kwargs: failing_inner(),
    )
    monkeypatch.setattr(chat, "log_chat_history", lambda **kwargs: logged.append(kwargs))

    async def consume():
        outer = chat.stream_query_and_log("test", k=5, session_id=None, current_user="alice")
        assert "retrieving" in await anext(outer)
        await anext(outer)

    with pytest.raises(RuntimeError, match="pipeline failed"):
        asyncio.run(consume())

    assert inner_closed == [True]
    assert logged == []
