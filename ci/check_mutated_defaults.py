#!/usr/bin/env python3
"""Fail on a function that modifies its own list, dict or set default argument.

Python creates a default argument once, when it defines the function, and
every call that omits the argument gets that same object. A function that
writes into it (`params.update(...)`, `params["k"] = v`, `del params["k"]`,
`items.append(x)`) changes the default for every later call. In ESPnet the
change also reaches the generated configs: `get_default_kwargs()` reads these
defaults into the `*_conf` sections of config.yaml.

ruff's B006 flags every mutable default, including the several hundred that
are only read, and its fix (a default of None with the annotation unchanged)
fails @typechecked signatures and writes null into the generated configs.
This check flags only the defaults that the function itself modifies. The fix
is to copy the argument at the top of the function:

    params = copy.deepcopy(params)

An assignment to the parameter name counts as that copy when it is a
statement directly in the function body (not inside an if, loop, try or with)
and it ends before the modification starts. A comprehension whose own loop
variable has the parameter's name does not touch the parameter.

Not detected: a modification made by a function the argument is passed to,
through an attribute the argument was stored in (`self.params = params`), or
inside a nested function or class.

Usage: check_mutated_defaults.py FILE [FILE ...]
"""

import argparse
import ast
import sys

# Methods of list, dict and set that modify the object in place.
MUTATING_METHODS = {
    "add",
    "append",
    "clear",
    "difference_update",
    "discard",
    "extend",
    "insert",
    "intersection_update",
    "pop",
    "popitem",
    "remove",
    "reverse",
    "setdefault",
    "sort",
    "symmetric_difference_update",
    "update",
}

MUTABLE_CALLS = {"dict", "list", "set"}

# Nodes that open a new scope whose names are not the function's parameters.
NESTED_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)

COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def is_mutable(default):
    """Return True if the default expression builds a list, dict or set."""
    if isinstance(
        default,
        (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp),
    ):
        return True
    return (
        isinstance(default, ast.Call)
        and isinstance(default.func, ast.Name)
        and default.func.id in MUTABLE_CALLS
    )


def mutable_defaults(func):
    """Return the names of the parameters of func that have a mutable default."""
    args = func.args
    positional = args.posonlyargs + args.args
    pairs = list(zip(positional[len(positional) - len(args.defaults) :], args.defaults))
    pairs += [
        (arg, default)
        for arg, default in zip(args.kwonlyargs, args.kw_defaults)
        if default is not None
    ]
    return {arg.arg for arg, default in pairs if is_mutable(default)}


def flatten(target):
    """Yield the single targets of an assignment target, unpacking tuples."""
    if isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from flatten(element)
    elif isinstance(target, ast.Starred):
        yield from flatten(target.value)
    else:
        yield target


def bound_names(targets):
    """Return the plain names that the given assignment targets bind."""
    return {t.id for each in targets for t in flatten(each) if isinstance(t, ast.Name)}


def own_scope(func):
    """Yield (node, shadowed) for the nodes in the body of func.

    Nested functions and classes are skipped. Inside a comprehension,
    shadowed holds the names its own loop variables bind; the iterable of
    its first generator is evaluated outside it and is not shadowed.
    """
    stack = [
        (node, frozenset()) for node in func.body if not isinstance(node, NESTED_SCOPES)
    ]
    while stack:
        node, shadowed = stack.pop()
        yield node, shadowed
        if isinstance(node, COMPREHENSIONS):
            inner = shadowed | bound_names(g.target for g in node.generators)
            stack.append((node.generators[0].iter, shadowed))
            for i, generator in enumerate(node.generators):
                stack.append((generator.target, inner))
                if i > 0:
                    stack.append((generator.iter, inner))
                stack.extend((cond, inner) for cond in generator.ifs)
            if isinstance(node, ast.DictComp):
                stack += [(node.key, inner), (node.value, inner)]
            else:
                stack.append((node.elt, inner))
            continue
        stack.extend(
            (child, shadowed)
            for child in ast.iter_child_nodes(node)
            if not isinstance(child, NESTED_SCOPES)
        )


def subscript_base(node):
    """Return the name that a chain of subscripts starts from, or None.

    `params["a"]["b"]` gives "params"; `params.copy()["a"]` gives None.
    """
    while isinstance(node, ast.Subscript):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def modifications(func, names):
    """Return the in-place modifications of names as (name, node, description)."""
    modified = []
    for node, shadowed in own_scope(func):
        live = names - shadowed
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in MUTATING_METHODS
        ):
            name = subscript_base(node.func.value)
            if name in live:
                modified.append((name, node, f".{node.func.attr}()"))

        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
            if isinstance(node, (ast.Assign, ast.Delete)):
                targets = node.targets
            else:
                targets = [node.target]
            for target in (t for each in targets for t in flatten(each)):
                if isinstance(target, ast.Subscript):
                    name = subscript_base(target)
                    if name in live:
                        how = "del [...]" if isinstance(node, ast.Delete) else "[...] ="
                        modified.append((name, node, how))
                elif (
                    isinstance(node, ast.AugAssign)
                    and isinstance(target, ast.Name)
                    and target.id in live
                ):
                    # list += and dict |= modify the object in place.
                    modified.append((target.id, node, "augmented assignment"))
    return modified


def copies(func, names):
    """Map each name to the end positions of the statements that rebind it.

    Only assignments directly in the function body count, so a copy made in
    one branch of an if does not cover a modification on the other path.
    """
    rebound = {name: [] for name in names}
    for node in func.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        else:
            continue
        for name in bound_names(targets) & names:
            rebound[name].append((node.end_lineno, node.end_col_offset))
    return rebound


def check_source(source, filename):
    """Return one error message per modified default argument in source."""
    errors = []
    tree = ast.parse(source, filename)
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        names = mutable_defaults(func)
        if not names:
            continue
        rebound = copies(func, names)
        found = sorted(
            modifications(func, names), key=lambda m: (m[1].lineno, m[1].col_offset)
        )
        for name, node, how in found:
            start = (node.lineno, node.col_offset)
            if any(end <= start for end in rebound[name]):
                continue
            line = node.lineno
            errors.append(
                f"{filename}:{line}: {func.name}() modifies its default argument "
                f"'{name}' ({how}); copy it first: "
                f"{name} = copy.deepcopy({name})"
            )
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+")
    args = parser.parse_args(argv)
    errors = []
    for filename in args.files:
        with open(filename, encoding="utf-8") as f:
            source = f.read()
        try:
            errors += check_source(source, filename)
        except SyntaxError as e:
            errors.append(f"{filename}:{e.lineno}: cannot parse: {e.msg}")
    for error in errors:
        print(error)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
