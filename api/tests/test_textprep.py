from ml.textprep import mindbridge_v1


def test_mindbridge_cleaning_matches_notebook_rules():
    out = mindbridge_v1("I'm SO stressed!!! Visit https://x.com @friend #help — can't sleep, feeling worried")
    assert "http" not in out and "friend" not in out and "help" not in out
    assert "stressed" in out and "sleep" in out and "feeling" in out
    assert all(len(t) > 2 for t in out.split())
    assert "im" not in out.split()


def test_lemmatizes():
    assert mindbridge_v1("panic attacks") == "panic attack"
