import inspect


def func(a: int, b, *, c, **kwargs):
    pass


def kwargs2args(func, kwargs):
    parameters = inspect.signature(func).parameters
    args = []
    for name, param in parameters.items():
        if param.kind not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            break
        if name not in kwargs:
            break
        args.append(kwargs[name])
    return tuple(args)
