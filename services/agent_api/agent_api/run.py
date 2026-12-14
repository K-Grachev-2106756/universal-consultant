"""Пробный ход: промпт и сохранённые инструменты в цикле ReAct."""

import json
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import MessagesState
from pydantic import ConfigDict, Field

from agent_api.collections import CollectionService
from agent_api.errors import RunError
from agent_api.sql_tables import SqlCatalog
from agent_api.state import state_block
from agent_api.tools import build_tools, envelopes

MAX_MODEL_CALLS = 8
RUN_TEMPERATURE = 0
RUN_MAX_TOKENS = 2000
STOP_FLAGS = frozenset({"ended", "operator"})
RECORDED_FLAGS = STOP_FLAGS | {"request"}


class RunState(MessagesState):
    model_calls: int
    flags: list[str]


class GatewayChat(BaseChatModel):
    """Модель хода. Инструменты уходят в шлюз конвертом Yandex."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    gateway: Any
    temperature: float = RUN_TEMPERATURE
    max_tokens: int = RUN_MAX_TOKENS
    reasoning_mode: str = ""
    bound_tools: list[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "gateway"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self.model_copy(update={"bound_tools": list(tools)})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        payload = [_gateway_message(message) for message in messages]
        if self.bound_tools:
            result = self.gateway.tool_complete(
                payload,
                [envelopes(tool)[1] for tool in self.bound_tools],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                reasoning_mode=self.reasoning_mode or None,
            )
            text = str(result["text"])
            tool_calls = [
                {
                    "name": call["name"],
                    "args": call["arguments"],
                    "id": f"call_{index}",
                    "type": "tool_call",
                }
                for index, call in enumerate(result["tool_calls"])
            ]
        else:
            text = self.gateway.complete(
                payload,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                reasoning_mode=self.reasoning_mode or None,
            )
            tool_calls = []
        reply = AIMessage(content=text, tool_calls=tool_calls)
        return ChatResult(generations=[ChatGeneration(message=reply)])


def build_graph(model: GatewayChat, tools: list[BaseTool]):
    """Цикл модели и инструментов. Новая ветка позже добавляется узлом сюда же."""
    by_name = {tool.name: tool for tool in tools}

    def model_node(state: RunState) -> dict[str, Any]:
        calls = int(state.get("model_calls", 0)) + 1
        if calls > MAX_MODEL_CALLS:
            raise RunError("Агент не закончил ответ.")
        chat = model.bind_tools(tools) if tools else model
        return {"messages": [chat.invoke(state["messages"])], "model_calls": calls}

    def tool_node(state: RunState) -> dict[str, Any]:
        last = state["messages"][-1]
        flags = list(state.get("flags") or [])
        messages: list[ToolMessage] = []
        for call in last.tool_calls:
            tool = by_name.get(call["name"])
            if tool is None:
                raise RunError("Неизвестный инструмент.")
            result = tool.invoke(call["args"])
            flag = result.get("flag") if isinstance(result, dict) else None
            if flag in RECORDED_FLAGS:
                flags.append(flag)
            messages.append(
                ToolMessage(
                    content=_observation(result),
                    name=call["name"],
                    tool_call_id=call["id"],
                )
            )
        return {"messages": messages, "flags": flags}

    def after_model(state: RunState) -> Literal["tools", "__end__"]:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        return END

    def after_tools(state: RunState) -> Literal["model", "__end__"]:
        if any(flag in STOP_FLAGS for flag in state.get("flags") or []):
            return END
        return "model"

    graph = StateGraph(RunState)
    graph.add_node("model", model_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", after_model, ["tools", END])
    graph.add_conditional_edges("tools", after_tools, ["model", END])
    return graph.compile()


def run_agent(
    service: CollectionService,
    messages: list[dict[str, str]],
    agent_id: str | None = None,
    channel: str = "chat",
) -> dict[str, object]:
    if channel not in {"chat", "ivr"}:
        raise RunError("Неизвестный канал.")
    history = _history(messages)
    records = service.list_tools(agent_id)
    fields = service.store.list_state(agent_id)
    prompt = service.store.prompt(agent_id, channel)
    if fields and any(record.kind == "create_request" for record in records):
        prompt = f"{prompt}\n{state_block(fields)}"
    descriptions = {item.name: item.description for item in service.list_collections()}

    def save_request(values: dict[str, str | int]) -> str:
        return service.store.add_request(agent_id, values).id

    tools = build_tools(
        records,
        service.search,
        descriptions,
        SqlCatalog(service.store),
        fields,
        save_request,
    )
    generation = service.store.generation_of(agent_id)
    outcome = build_graph(
        GatewayChat(
            gateway=service.gateway,
            temperature=generation.temperature,
            max_tokens=generation.max_tokens,
            reasoning_mode=generation.reasoning_options.mode,
        ),
        tools,
    ).invoke(
        {
            "messages": [SystemMessage(content=prompt), *history],
            "model_calls": 0,
            "flags": [],
        },
        config={"recursion_limit": 40},
    )
    text = _assistant_text(outcome["messages"]).strip()
    flags = list(outcome.get("flags") or [])
    calls = _calls(outcome["messages"])
    if not text and not any(flag in STOP_FLAGS for flag in flags):
        raise RunError("Модель вернула пустой ответ.")
    return {"text": text, "flags": flags, "calls": calls}


def _history(messages: list[dict[str, str]]) -> list[BaseMessage]:
    if not messages:
        raise RunError("Нужно хотя бы одно сообщение.")
    history: list[BaseMessage] = []
    for item in messages:
        role = item.get("role")
        text = item.get("text", "")
        if not isinstance(text, str) or not text.strip():
            raise RunError("Текст сообщения пустой.")
        if role == "user":
            history.append(HumanMessage(content=text.strip()))
        elif role == "assistant":
            history.append(AIMessage(content=text.strip()))
        else:
            raise RunError("Неизвестная роль сообщения.")
    if messages[-1].get("role") != "user":
        raise RunError("Последняя реплика должна быть от пользователя.")
    return history


def _gateway_message(message: BaseMessage) -> dict[str, object]:
    if isinstance(message, SystemMessage):
        return {"role": "system", "text": _plain(message)}
    if isinstance(message, HumanMessage):
        return {"role": "user", "text": _plain(message)}
    if isinstance(message, ToolMessage):
        return {
            "role": "user",
            "tool_results": [{"name": message.name or "", "content": _plain(message)}],
        }
    if isinstance(message, AIMessage) and message.tool_calls:
        payload: dict[str, object] = {
            "role": "assistant",
            "tool_calls": [
                {"name": call["name"], "arguments": call["args"]} for call in message.tool_calls
            ],
        }
        text = _plain(message).strip()
        if text:
            payload["text"] = text
        return payload
    if isinstance(message, AIMessage):
        return {"role": "assistant", "text": _plain(message)}
    raise RunError("Неизвестная роль сообщения.")


def _calls(messages: list[BaseMessage]) -> list[dict[str, object]]:
    results = [_decode(_plain(message)) for message in messages if isinstance(message, ToolMessage)]
    found: list[dict[str, object]] = []
    index = 0
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            result = results[index] if index < len(results) else None
            index += 1
            found.append({"name": call["name"], "arguments": call["args"], "result": result})
    return found


def _decode(content: str) -> object:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return content


def _assistant_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return _plain(message)
    return ""


def _plain(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
    return "".join(parts)


def _observation(result: object) -> str:
    if isinstance(result, str):
        return result
    return json.dumps(result, ensure_ascii=False)
