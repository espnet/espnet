from espnet2.utils.kwargs2args import kwargs2args


def test_kwargs2args_all_positional_args_present():
    def f(a, b):
        return a, b

    args = kwargs2args(f, {"a": 1, "b": 2})
    assert args == (1, 2)
    assert f(*args) == (1, 2)

    class Model:
        def forward(self, speech, speech_lengths):
            return speech, speech_lengths

    model = Model()
    model_args = kwargs2args(model.forward, {"speech": [1, 2], "speech_lengths": [2]})
    assert model_args == ([1, 2], [2])
    assert model.forward(*model_args) == ([1, 2], [2])


def test_kwargs2args_zero_parameters():
    def f():
        return "ok"

    assert kwargs2args(f, {}) == ()
    assert kwargs2args(f, {"extra": 1}) == ()
    assert f(*kwargs2args(f, {})) == "ok"


def test_kwargs2args_preserves_explicit_none():
    def f(a, b, c):
        return a, b, c

    args = kwargs2args(f, {"a": 1, "b": None, "c": 3})
    assert args == (1, None, 3)
    assert f(*args) == (1, None, 3)


def test_kwargs2args_stops_before_non_positional_params():
    def f_kw(a, b, *, c=1, **kwargs):
        return a, b, c, kwargs

    args = kwargs2args(f_kw, {"a": 1, "b": 2, "c": 3, "kwargs": 4})
    assert args == (1, 2)
    assert f_kw(*args) == (1, 2, 1, {})

    def f_var(a, *rest, b=1):
        return a, rest, b

    assert kwargs2args(f_var, {"a": 1, "rest": (2, 3), "b": 4}) == (1,)


def test_kwargs2args_positional_only_and_partial_prefix():
    def f_posonly(a, /, b, c=0):
        return a, b, c

    assert kwargs2args(f_posonly, {"a": 1, "b": 2}) == (1, 2)

    def f(a, b, c=0):
        return a, b, c

    assert kwargs2args(f, {"a": 1, "c": 3, "unused": 9}) == (1,)
    assert kwargs2args(f, {"b": 2}) == ()
