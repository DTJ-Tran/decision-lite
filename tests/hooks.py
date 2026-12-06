"""Sample hooks used by the test suite (FR-9)."""


def uppercase(value: str) -> str:
    return value.upper()


def lowercase(value: str) -> str:
    return value.lower()


def strip_exclamation(value: str) -> str:
    return value.replace("!", "")
