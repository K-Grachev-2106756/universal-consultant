import json
import logging

import httpx
import pytest

from tests.test_embeddings import API_KEY, FOLDER, RecordingTransport, _client, _settings
from yandex_gateway.client import FINAL_STATUS, GatewayError


def _final(text: str = "ответ", status: str = FINAL_STATUS) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "alternatives": [{"message": {"role": "assistant", "text": text}, "status": status}],
            "modelVersion": "gpt-1",
        },
    )


def test_completion_log_contains_the_question_and_the_answer(caplog) -> None:
    caplog.set_level(logging.INFO, logger="yandex_gateway.client")
    transport = RecordingTransport(_final())
    client = _client(_settings(), transport)

    client.complete([{"role": "user", "text": "вопрос"}])

    assert "вопрос" in caplog.text
    assert "ответ" in caplog.text
    assert API_KEY not in caplog.text


def test_default_uri_and_temperature_passthrough() -> None:
    transport = RecordingTransport(_final())
    client = _client(_settings(), transport)

    result = client.complete([{"role": "user", "text": "вопрос"}], max_tokens=20)

    body = json.loads(transport.requests[0].content)
    assert body["modelUri"] == f"gpt://{FOLDER}/yandexgpt/latest"
    assert "temperature" not in body["completionOptions"]
    assert body["completionOptions"]["maxTokens"] == "20"
    assert body["completionOptions"]["stream"] is False
    assert "tools" not in body
    assert "jsonSchema" not in body
    assert "responseFormat" not in body
    assert result.text == "ответ"
    assert result.model_version == "gpt-1"


def test_reasoning_mode_is_sent_when_set() -> None:
    transport = RecordingTransport(_final())
    client = _client(_settings(), transport)

    client.complete(
        [{"role": "user", "text": "вопрос"}],
        temperature=0,
        reasoning_mode="ENABLED_HIDDEN",
    )

    body = json.loads(transport.requests[0].content)
    assert body["completionOptions"]["reasoningOptions"] == {"mode": "ENABLED_HIDDEN"}

    with pytest.raises(GatewayError, match="рассужден"):
        client.complete([{"role": "user", "text": "вопрос"}], reasoning_mode="top_p")


def test_temperature_is_sent_only_when_set() -> None:
    transport = RecordingTransport(_final())
    client = _client(_settings(), transport)

    client.complete([{"role": "user", "text": "вопрос"}], temperature=0.5)

    body = json.loads(transport.requests[0].content)
    assert body["completionOptions"]["temperature"] == 0.5
    assert "maxTokens" not in body["completionOptions"]


def test_result_wrapper_still_returns_the_final_text() -> None:
    transport = RecordingTransport(
        httpx.Response(
            200,
            json={
                "result": {
                    "alternatives": [
                        {
                            "message": {"role": "assistant", "text": "готово"},
                            "status": "ALTERNATIVE_STATUS_FINAL",
                        }
                    ],
                    "modelVersion": "gpt-1",
                }
            },
        )
    )
    client = _client(_settings(), transport)

    result = client.complete([{"role": "user", "text": "вопрос"}])

    assert result.text == "готово"
    assert result.model_version == "gpt-1"


def test_content_filter_is_not_a_successful_answer() -> None:
    transport = RecordingTransport(_final(status="ALTERNATIVE_STATUS_CONTENT_FILTER"))
    client = _client(_settings(), transport)

    with pytest.raises(GatewayError, match="окончательн"):
        client.complete([{"role": "user", "text": "вопрос"}])


@pytest.mark.parametrize(
    ("messages", "temperature", "max_tokens", "match"),
    [
        ([], None, None, "одно сообщение"),
        ([{"role": "tool", "text": "вопрос"}], None, None, "роль"),
        ([{"role": "user", "text": "вопрос"}], 1.5, None, "Температура"),
        ([{"role": "user", "text": "вопрос"}], None, 0, "больше нуля"),
    ],
)
def test_invalid_completion_does_not_call_provider(
    messages, temperature, max_tokens, match
) -> None:
    transport = RecordingTransport(_final())
    client = _client(_settings(), transport)

    with pytest.raises(GatewayError, match=match):
        client.complete(messages, temperature=temperature, max_tokens=max_tokens)

    assert transport.requests == []


def test_missing_credentials_do_not_call_provider() -> None:
    transport = RecordingTransport(_final())
    client = _client(_settings(folder_id="", api_key=None), transport)

    with pytest.raises(GatewayError, match="учётные данные") as caught:
        client.complete([{"role": "user", "text": "вопрос"}])

    assert transport.requests == []
    assert API_KEY not in str(caught.value)


def _tool() -> dict[str, object]:
    return {
        "function": {
            "name": "end_dialog",
            "description": "Завершает диалог",
            "parameters": {"type": "object", "properties": {}},
        }
    }


def test_tool_completion_returns_final_text_without_calls() -> None:
    transport = RecordingTransport(_final())
    client = _client(_settings(), transport)

    result = client.complete_with_tools(
        [{"role": "user", "text": "вопрос"}],
        [_tool()],
        temperature=0,
        max_tokens=2000,
    )

    body = json.loads(transport.requests[0].content)
    assert body["modelUri"] == f"gpt://{FOLDER}/yandexgpt/latest"
    assert body["completionOptions"] == {"stream": False, "temperature": 0, "maxTokens": "2000"}
    assert body["tools"] == [_tool()]
    assert "jsonSchema" not in body
    assert "responseFormat" not in body
    assert result.text == "ответ"
    assert result.tool_calls == []
    assert result.model_version == "gpt-1"


def test_tool_completion_keeps_function_calls_and_text() -> None:
    transport = RecordingTransport(
        httpx.Response(
            200,
            json={
                "alternatives": [
                    {
                        "message": {
                            "role": "assistant",
                            "text": "смотрю",
                            "toolCallList": {
                                "toolCalls": [
                                    {"functionCall": {"name": "end_dialog", "arguments": {}}},
                                    {
                                        "functionCall": {
                                            "name": "search_knowledge_abcd1234",
                                            "arguments": {"user_query": "номер"},
                                        }
                                    },
                                ]
                            },
                        },
                        "status": "ALTERNATIVE_STATUS_TOOL_CALLS",
                    }
                ],
                "modelVersion": "gpt-1",
            },
        )
    )
    client = _client(_settings(), transport)

    result = client.complete_with_tools(
        [{"role": "user", "text": "вопрос"}],
        [_tool()],
    )

    assert result.text == "смотрю"
    assert [(call.name, call.arguments) for call in result.tool_calls] == [
        ("end_dialog", {}),
        ("search_knowledge_abcd1234", {"user_query": "номер"}),
    ]


def test_text_marker_is_a_tool_call_and_not_the_answer() -> None:
    text = (
        "[TOOL_CALL_START]query_table_3dc24470 "
        "{\"sql\":\"SELECT room FROM availability WHERE date IN ('2026-11-16', '2026-11-17') "
        'AND available = TRUE"}'
    )
    transport = RecordingTransport(_final(text))
    client = _client(_settings(), transport)

    result = client.complete_with_tools([{"role": "user", "text": "какие номера"}], [_tool()])

    assert result.text == ""
    assert [(call.name, call.arguments["sql"]) for call in result.tool_calls] == [
        (
            "query_table_3dc24470",
            "SELECT room FROM availability "
            "WHERE date IN ('2026-11-16', '2026-11-17') AND available = TRUE",
        )
    ]


def test_text_marker_accepts_newline_and_escaped_quotes() -> None:
    text = (
        "[TOOL_CALL_START]query_table_3dc24470\n"
        '{"sql":"SELECT room FROM availability WHERE date IN '
        "(\\'2026-11-16\\', \\'2026-11-17\\') AND available = TRUE\"}"
    )
    transport = RecordingTransport(_final(text))
    client = _client(_settings(), transport)

    result = client.complete_with_tools([{"role": "user", "text": "какие номера"}], [_tool()])

    assert result.text == ""
    assert result.tool_calls[0].name == "query_table_3dc24470"
    assert result.tool_calls[0].arguments["sql"] == (
        "SELECT room FROM availability "
        "WHERE date IN ('2026-11-16', '2026-11-17') AND available = TRUE"
    )


def test_tool_result_message_omits_text() -> None:
    transport = RecordingTransport(_final("дальше"))
    client = _client(_settings(), transport)

    client.complete_with_tools(
        [
            {"role": "user", "text": "вопрос"},
            {
                "role": "user",
                "tool_results": [{"name": "end_dialog", "content": '{"flag": "ended"}'}],
            },
        ],
        [_tool()],
    )

    body = json.loads(transport.requests[0].content)
    result = body["messages"][1]
    assert "text" not in result
    assert result["toolResultList"]["toolResults"] == [
        {"functionResult": {"name": "end_dialog", "content": '{"flag": "ended"}'}}
    ]


def test_nameless_tool_does_not_call_provider() -> None:
    transport = RecordingTransport(_final())
    client = _client(_settings(), transport)
    nameless = {"function": {"name": " ", "description": "пусто", "parameters": {"type": "object"}}}

    with pytest.raises(GatewayError, match="имени"):
        client.complete_with_tools([{"role": "user", "text": "вопрос"}], [nameless])

    assert transport.requests == []
