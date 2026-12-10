"""Сервис принимает строку закрытого CSV в том виде, в каком её может прислать скрипт жюри."""

from app import server

TASK = "Тело прошло 100 м за 20 с. Какова средняя скорость в м/с?"


def request(**fields):
    row = {"id": 1, "subject": "physics", "language": "ru", "task": TASK,
           "correct_answer": "5", "student_answer": "2000"}
    return server.TutorRequest.model_validate({**row, **fields})


def test_numbers_from_csv_are_taken_as_text():
    # pandas читает ответ «5» как 5, а «2.5» — как 2.5
    req = request(correct_answer=5, student_answer=2.5)
    assert (req.correct_answer, req.student_answer) == ("5", "2.5")


def test_whole_floats_keep_the_spelling_of_the_csv():
    # столбец с пропусками pandas хранит как float: 125.0 в файле записано как «125»
    req = request(correct_answer=125.0, student_answer=-8.0)
    assert (req.correct_answer, req.student_answer) == ("125", "-8")


def test_reply_to_numeric_fields_is_complete():
    reply = server.answer(request(correct_answer=5, student_answer=2000))
    assert reply["diagnosis"] and reply["check_question"]
    assert 2 <= len(reply["hint_steps"]) <= 4


def test_demo_page_works_offline_and_calls_tutor():
    page = server.demo_page()
    assert '<form id="form">' in page and 'fetch("/tutor"' in page
    assert "http://" not in page and "https://" not in page   # в образе нет интернета
