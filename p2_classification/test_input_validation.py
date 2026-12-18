"""Проверки валидации входных данных без загрузки моделей."""
from .ticket_classifier import TicketClassifier


def run_tests():
    classifier = TicketClassifier.__new__(TicketClassifier)
    classifier.use_context = True
    classifier.max_context_turns = 3
    classifier.max_turn_chars = 300
    tests = [
        {"text": "", "context": []},
        {"text": "  ", "context": []},
        {"text": None, "context": []},
        {"text": "Valid", "context": {}},
    ]
    for case in tests:
        try:
            classifier._preprocess([case])
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"Некорректный ввод ошибочно принят: {case!r}")
    print(f"Проверки валидации входных данных пройдены: {len(tests)}")


if __name__ == "__main__":
    run_tests()
