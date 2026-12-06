class CollectionError(Exception):
    """Ошибка коллекции, которую видит страница настройки."""


class PromptError(Exception):
    """Ошибка системного промпта, которую видит страница настройки."""


class RunError(Exception):
    """Ошибка пробного хода, которую видит панель RUN."""
