from bench.run_bench import jury_speed


def _rec(tokens, latency, json_ok=True, leak=False):
    return {"tokens": tokens, "latency": latency, "json_ok": json_ok, "leak": leak}


def test_jury_speed_is_median_tokens_per_second_over_valid_answers():
    # ТЗ: токены ответа / время ответа, медиана; брак (сломанный JSON, утечка) не учитывается
    results = [_rec(100, 2.0), _rec(90, 3.0), _rec(120, 2.0),
               _rec(500, 1.0, leak=True), _rec(None, 0.1, json_ok=False)]
    assert jury_speed(results) == 50.0


def test_jury_speed_is_none_without_token_counts():
    assert jury_speed([_rec(None, 1.0)]) is None
    assert jury_speed([]) is None
