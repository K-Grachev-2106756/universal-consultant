# Запуск

Нужны Docker и файл окружения. Секретов в `.env.example` нет: туда подставляются каталог и ключ Yandex Cloud.

```bash
docker compose --env-file .env.example up --build
```

Рабочий файл обычно называют `.env` и не коммитят. Тогда:

```bash
docker compose --env-file .env up --build
```

Создание коллекции доходит до Qdrant и без ключа. Эмбеддинги, генерация и ход диалога без `YC_FOLDER_ID` и одного из `YC_API_KEY` или `YC_IAM_TOKEN` не заработают.

## Куда открывать

Все порты опубликованы только на localhost.

| Что | Адрес |
| --- | --- |
| Страница настройки | http://127.0.0.1:5173 |
| API агента и Swagger | http://127.0.0.1:8080/docs |
| Шлюз Yandex | http://127.0.0.1:8081/docs |
| Qdrant | http://127.0.0.1:6333 |

Корень http://127.0.0.1:8080 перенаправляет на Swagger.

Страница настройки вызывает API по относительному пути `/api`. В контейнере nginx снимает этот префикс и проксирует запрос на API агента. Swagger и ноутбуки ходят на порт 8080 напрямую.

Настройки агентов пишутся в том `settings.json`, который примонтирован к API. Рядом с ним появляются файлы sqlite для SQL-баз. В compose это том `agent_settings`.

## Переменные

Для шлюза, из `.env.example`:

| Переменная | Смысл |
| --- | --- |
| `YC_FOLDER_ID` | Каталог Yandex Cloud |
| `YC_API_KEY` | Ключ API. Достаточно его или токена |
| `YC_IAM_TOKEN` | IAM-токен, если ключа нет |
| `YANDEX_COMPLETION_MODEL` | Модель, по умолчанию `yandexgpt` |
| `YANDEX_COMPLETION_VERSION` | Версия модели, по умолчанию `latest` |
| `YANDEX_EMBEDDING_DIM` | Размерность эмбеддинга. Пусто — 256 |

Для API, их задаёт compose:

| Переменная | Смысл |
| --- | --- |
| `QDRANT_URL` | Адрес Qdrant |
| `GATEWAY_URL` | Адрес шлюза |
| `AGENT_SETTINGS_PATH` | Файл JSON с агентами |
| `MAX_UPLOAD_BYTES` | Предел одного файла коллекции, по умолчанию 20 МиБ. Загрузка SQL-базы ограничена 20 МиБ в коде и эту переменную не читает |

## Проверки без контейнеров

Из корня репозитория:

```bash
uv sync
uv run ruff check .
uv run ruff format .
```

Тесты API агента:

```bash
cd services/agent_api
uv run pytest
```

Тесты шлюза лежат в `services/yandex_gateway` и не ходят в настоящий Yandex: транспорт подменяется.
