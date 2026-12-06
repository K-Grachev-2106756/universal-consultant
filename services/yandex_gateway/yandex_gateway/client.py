"""REST-клиент TextEmbedding и Completion. Журнал пишет тело запроса и ответа, без ключа."""

import json
import logging
from dataclasses import dataclass
from typing import Any

import httpx

from yandex_gateway.config import Settings

logger = logging.getLogger(__name__)
_LOG_LIMIT = 32000

PROVIDER_ORIGIN = "https://ai.api.cloud.yandex.net"
EMBEDDING_PATH = "/foundationModels/v1/textEmbedding"
COMPLETION_PATH = "/foundationModels/v1/completion"
FINAL_STATUS = "ALTERNATIVE_STATUS_FINAL"
ROLES = frozenset({"system", "user", "assistant"})
REASONING_MODES = frozenset({"DISABLED", "ENABLED_HIDDEN"})
EMBEDDING_KINDS = {
    "doc": "text-search-doc",
    "query": "text-search-query",
}


class GatewayError(Exception):
    """Ошибка вызова, которую можно отдать вызывающему: без ключа и без токена."""


@dataclass(frozen=True)
class EmbeddingResult:
    embedding: list[float]
    num_tokens: int
    model_version: str
    dimension: int


@dataclass(frozen=True)
class CompletionResult:
    text: str
    model_version: str


@dataclass(frozen=True)
class FunctionCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolCompletionResult:
    text: str
    tool_calls: list[FunctionCall]
    model_version: str


class YandexClient:
    """Один httpx-клиент на процесс. Учётные данные проверяются только на вызове модели."""

    def __init__(self, settings: Settings, http: httpx.Client) -> None:
        self._settings = settings
        self._http = http

    @property
    def dimension(self) -> int:
        return self._settings.dimension

    def embed(self, text: str, kind: str) -> EmbeddingResult:
        model_name = EMBEDDING_KINDS.get(kind)
        if model_name is None:
            raise GatewayError("Вид текста должен быть doc или query.")
        if not text.strip():
            raise GatewayError("Текст пустой.")
        self._require_credentials()
        body: dict[str, object] = {
            "modelUri": f"emb://{self._settings.folder_id}/{model_name}/latest",
            "text": text,
        }
        if self._settings.sends_dimension:
            body["dim"] = str(self._settings.dimension)
        payload = self._post(EMBEDDING_PATH, body)
        embedding = payload.get("embedding")
        if not isinstance(embedding, list) or len(embedding) != self.dimension:
            raise GatewayError("Длина вектора не совпала с настроенной размерностью.")
        num_tokens = payload.get("numTokens", payload.get("num_tokens"))
        model_version = payload.get("modelVersion", payload.get("model_version", ""))
        return EmbeddingResult(
            embedding=[float(value) for value in embedding],
            num_tokens=int(num_tokens),
            model_version=str(model_version),
            dimension=len(embedding),
        )

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_mode: str | None = None,
    ) -> CompletionResult:
        self._validate_completion(messages, temperature, max_tokens, reasoning_mode)
        self._require_credentials()
        body = {
            "modelUri": self._settings.completion_uri(),
            "completionOptions": _completion_options(temperature, max_tokens, reasoning_mode),
            "messages": [{"role": item["role"], "text": item["text"]} for item in messages],
        }
        payload = _completion_payload(self._post(COMPLETION_PATH, body))
        alternatives = payload.get("alternatives") or []
        final = [
            item
            for item in alternatives
            if isinstance(item, dict) and _is_final(item.get("status"))
        ]
        if not final:
            raise GatewayError("Провайдер не вернул окончательный ответ.")
        message = final[0].get("message") or {}
        text = message.get("text") if isinstance(message, dict) else None
        if not isinstance(text, str) or not text:
            raise GatewayError("Провайдер не вернул окончательный ответ.")
        model_version = payload.get("modelVersion", payload.get("model_version", ""))
        return CompletionResult(text=text, model_version=str(model_version))

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_mode: str | None = None,
    ) -> ToolCompletionResult:
        provider_messages = self._validate_tool_completion(
            messages, tools, temperature, max_tokens, reasoning_mode
        )
        self._require_credentials()
        body = {
            "modelUri": self._settings.completion_uri(),
            "completionOptions": _completion_options(temperature, max_tokens, reasoning_mode),
            "messages": provider_messages,
            "tools": tools,
        }
        payload = _completion_payload(self._post(COMPLETION_PATH, body))
        alternatives = payload.get("alternatives") or []
        chosen = next((item for item in alternatives if isinstance(item, dict)), None)
        if chosen is None:
            raise GatewayError("Провайдер не вернул окончательный ответ.")
        message = chosen.get("message") if isinstance(chosen.get("message"), dict) else {}
        calls = _function_calls(message)
        text = message.get("text") if isinstance(message, dict) else ""
        if not isinstance(text, str):
            text = ""
        if calls:
            text, _leaked = _text_tool_calls(text)
        else:
            text, calls = _text_tool_calls(text)
        model_version = payload.get("modelVersion", payload.get("model_version", ""))
        if calls:
            return ToolCompletionResult(
                text=text, tool_calls=calls, model_version=str(model_version)
            )
        if _is_final(chosen.get("status")) and text:
            return ToolCompletionResult(text=text, tool_calls=[], model_version=str(model_version))
        raise GatewayError("Провайдер не вернул окончательный ответ.")

    def _validate_tool_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float | None,
        max_tokens: int | None,
        reasoning_mode: str | None,
    ) -> list[dict[str, Any]]:
        _validate_tools(tools)
        if not messages:
            raise GatewayError("Нужно хотя бы одно сообщение.")
        _validate_sampling(temperature, max_tokens, reasoning_mode)
        return [_provider_message(item) for item in messages]

    def _validate_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float | None,
        max_tokens: int | None,
        reasoning_mode: str | None,
    ) -> None:
        if not messages:
            raise GatewayError("Нужно хотя бы одно сообщение.")
        for item in messages:
            if item.get("role") not in ROLES:
                raise GatewayError("Неизвестная роль сообщения.")
            if not str(item.get("text", "")).strip():
                raise GatewayError("Текст сообщения пустой.")
        _validate_sampling(temperature, max_tokens, reasoning_mode)

    def _require_credentials(self) -> None:
        if not self._settings.folder_id or not (self._settings.api_key or self._settings.iam_token):
            raise GatewayError("Не заданы каталог Yandex Cloud или учётные данные.")

    def _post(self, path: str, body: dict[str, object]) -> dict[str, object]:
        headers = {
            "Authorization": self._authorization(),
            "x-folder-id": self._settings.folder_id,
        }
        logger.info(
            "yandex request %s body=%s",
            path,
            self._for_log(json.dumps(body, ensure_ascii=False)),
        )
        try:
            response = self._http.post(path, json=body, headers=headers)
        except httpx.HTTPError as exc:
            logger.info("yandex response %s transport error %s", path, type(exc).__name__)
            raise GatewayError("Yandex AI Studio недоступен.") from exc
        logger.info(
            "yandex response %s status=%s body=%s",
            path,
            response.status_code,
            self._for_log(_response_body(path, response)),
        )
        if response.status_code >= 400:
            raise GatewayError(self._public_failure(response))
        payload = response.json()
        if not isinstance(payload, dict):
            raise GatewayError("Yandex AI Studio вернул неожиданный ответ.")
        return payload

    def _for_log(self, text: str) -> str:
        for secret in (self._settings.api_key, self._settings.iam_token):
            if secret:
                text = text.replace(secret, "***")
        if len(text) <= _LOG_LIMIT:
            return text
        return f"{text[:_LOG_LIMIT]}... <truncated {len(text)} chars>"

    def _authorization(self) -> str:
        if self._settings.api_key:
            return f"Api-Key {self._settings.api_key}"
        return f"Bearer {self._settings.iam_token}"

    def _public_failure(self, response: httpx.Response) -> str:
        if response.status_code in {401, 403}:
            return "Yandex AI Studio отклонил авторизацию."
        if response.status_code == 400 and _looks_like_token_limit(_body_text(response)):
            return "Yandex AI Studio отклонил текст: превышен предел токенов."
        return f"Yandex AI Studio вернул ошибку {response.status_code}."


def _completion_options(
    temperature: float | None,
    max_tokens: int | None,
    reasoning_mode: str | None,
) -> dict[str, object]:
    options: dict[str, object] = {"stream": False}
    if temperature is not None:
        options["temperature"] = temperature
    if max_tokens is not None:
        options["maxTokens"] = str(max_tokens)
    mode = _checked_reasoning_mode(reasoning_mode)
    if mode:
        options["reasoningOptions"] = {"mode": mode}
    return options


def _checked_reasoning_mode(value: str | None) -> str | None:
    mode = value.strip() if isinstance(value, str) else ""
    if not mode:
        return None
    if mode not in REASONING_MODES:
        raise GatewayError("Режим рассуждений: DISABLED или ENABLED_HIDDEN.")
    return mode


def _validate_sampling(
    temperature: float | None,
    max_tokens: int | None,
    reasoning_mode: str | None,
) -> None:
    if temperature is not None and not 0 <= temperature <= 1:
        raise GatewayError("Температура должна быть от 0 до 1.")
    if max_tokens is not None and (
        isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1
    ):
        raise GatewayError("Предел ответа должен быть целым больше нуля.")
    _checked_reasoning_mode(reasoning_mode)


def _completion_payload(payload: dict[str, object]) -> dict[str, object]:
    if isinstance(payload.get("alternatives"), list):
        return payload
    result = payload.get("result")
    if isinstance(result, dict):
        return result
    return payload


def _is_final(status: object) -> bool:
    return status == FINAL_STATUS or status in {3, "3"}


def _response_body(path: str, response: httpx.Response) -> str:
    if path != EMBEDDING_PATH or response.status_code >= 400:
        return _body_text(response)
    try:
        payload = response.json()
    except ValueError:
        return _body_text(response)
    embedding = payload.get("embedding") if isinstance(payload, dict) else None
    if not isinstance(payload, dict) or not isinstance(embedding, list):
        return _body_text(response)
    shown = {**payload, "embedding": f"<{len(embedding)} floats>"}
    return json.dumps(shown, ensure_ascii=False)


def _body_text(response: httpx.Response) -> str:
    try:
        return response.text
    except httpx.HTTPError:
        return ""


def _validate_tools(tools: list[dict[str, Any]]) -> None:
    if not tools:
        raise GatewayError("Нужен хотя бы один инструмент.")
    for tool in tools:
        if not isinstance(tool, dict) or set(tool) != {"function"}:
            raise GatewayError("У инструмента нет имени функции.")
        function = tool.get("function")
        if not isinstance(function, dict):
            raise GatewayError("У инструмента нет имени функции.")
        name = function.get("name")
        parameters = function.get("parameters")
        if not isinstance(name, str) or not name.strip():
            raise GatewayError("У инструмента нет имени функции.")
        if not isinstance(parameters, dict) or parameters.get("type") != "object":
            raise GatewayError("Параметры инструмента должны быть объектом.")


def _provider_message(item: dict[str, Any]) -> dict[str, Any]:
    role = item.get("role")
    tool_calls = item.get("tool_calls")
    tool_results = item.get("tool_results")
    text = item.get("text", "")
    if tool_calls:
        if role != "assistant" or not isinstance(tool_calls, list):
            raise GatewayError("Неизвестная роль сообщения.")
        calls = []
        for call in tool_calls:
            if not isinstance(call, dict):
                raise GatewayError("Аргументы вызова должны быть объектом.")
            name = call.get("name")
            arguments = call.get("arguments")
            if not isinstance(name, str) or not name.strip() or not isinstance(arguments, dict):
                raise GatewayError("Аргументы вызова должны быть объектом.")
            calls.append({"functionCall": {"name": name, "arguments": arguments}})
        message: dict[str, Any] = {"role": "assistant", "toolCallList": {"toolCalls": calls}}
        if isinstance(text, str) and text.strip():
            message["text"] = text
        return message
    if tool_results:
        if role != "user" or not isinstance(tool_results, list):
            raise GatewayError("Неизвестная роль сообщения.")
        results = []
        for result in tool_results:
            if not isinstance(result, dict):
                raise GatewayError("Результат функции пустой.")
            name = result.get("name")
            content = result.get("content")
            if not isinstance(name, str) or not name.strip() or not isinstance(content, str):
                raise GatewayError("Результат функции пустой.")
            results.append({"functionResult": {"name": name, "content": content}})
        return {"role": "user", "toolResultList": {"toolResults": results}}
    if role not in ROLES:
        raise GatewayError("Неизвестная роль сообщения.")
    if not isinstance(text, str) or not text.strip():
        raise GatewayError("Текст сообщения пустой.")
    return {"role": role, "text": text}


def _function_calls(message: dict[str, Any]) -> list[FunctionCall]:
    listed = message.get("toolCallList")
    if not isinstance(listed, dict):
        return []
    raw_calls = listed.get("toolCalls")
    if not isinstance(raw_calls, list) or not raw_calls:
        return []
    calls: list[FunctionCall] = []
    for raw in raw_calls:
        function = raw.get("functionCall") if isinstance(raw, dict) else None
        if not isinstance(function, dict):
            raise GatewayError("Провайдер не вернул окончательный ответ.")
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            raise GatewayError("Провайдер не вернул окончательный ответ.")
        calls.append(FunctionCall(name=name, arguments=_arguments(function.get("arguments"))))
    return calls


def _text_tool_calls(text: str) -> tuple[str, list[FunctionCall]]:
    """Модель иногда пишет вызов текстом, а не полем toolCallList."""
    marker = "[TOOL_CALL_START]"
    end_marker = "[TOOL_CALL_END]"
    calls: list[FunctionCall] = []
    pieces: list[str] = []
    position = 0
    while True:
        found = text.find(marker, position)
        if found < 0:
            pieces.append(text[position:])
            break
        pieces.append(text[position:found])
        cursor = found + len(marker)
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        name_end = cursor
        while name_end < len(text) and (text[name_end].isalnum() or text[name_end] in "_-"):
            name_end += 1
        name = text[cursor:name_end]
        cursor = name_end
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not name or cursor >= len(text) or text[cursor] != "{":
            pieces.append(text[found:])
            break
        arguments, cursor = _decode_call_object(text, cursor)
        if arguments is None:
            pieces.append(text[found:])
            break
        calls.append(FunctionCall(name=name, arguments=arguments))
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if text.startswith(end_marker, cursor):
            cursor += len(end_marker)
        position = cursor
    return "".join(pieces).strip(), calls


def _decode_call_object(text: str, cursor: int) -> tuple[dict[str, Any] | None, int]:
    try:
        value, relative = json.JSONDecoder().raw_decode(text[cursor:])
        end = cursor + relative
    except json.JSONDecodeError:
        end = _object_end(text, cursor)
        if end is None:
            return None, cursor
        repaired = text[cursor:end].replace("\\'", "'")
        try:
            value = json.loads(repaired)
        except json.JSONDecodeError:
            return None, cursor
    if not isinstance(value, dict):
        return None, cursor
    return value, end


def _object_end(text: str, start: int) -> int | None:
    depth = 0
    index = start
    in_string = False
    while index < len(text):
        char = text[index]
        if in_string:
            if char == "\\" and index + 1 < len(text):
                index += 2
                continue
            if char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
        index += 1
    return None


def _arguments(value: object) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise GatewayError("Аргументы вызова должны быть объектом.") from exc
    if isinstance(value, dict):
        return value
    raise GatewayError("Аргументы вызова должны быть объектом.")


def _looks_like_token_limit(body: str) -> bool:
    lowered = body.lower()
    return "2048" in lowered or "token" in lowered
