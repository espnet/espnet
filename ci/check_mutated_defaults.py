#!/usr/bin/env python3
"""Report in-place changes to shared list, dict and set defaults.

Python reuses the same default object whenever a caller omits an argument.
Calls such as `params.update(...)` and `items.append(...)`, item assignments,
deletions and augmented assignments can change what later calls receive.
ESPnet also reads these defaults into generated configuration files.

Copy the argument before changing it. Use a deep copy for nested values.

    params = copy.deepcopy(params)

The check accepts a fresh object assigned to the parameter in the function's
top-level body. Finish that assignment before the first change. A copy inside
a branch, loop, try block or context manager can be skipped. Assignments
such as `params = params` and `params = params or {}` can keep the same object.

The check follows direct changes in the function body. Its analysis stops at
nested function and class boundaries and does not follow aliases or calls.
It also accepts shallow copies, which still share their nested values.

Usage:
    check_mutated_defaults.py FILE [FILE ...]
    check_mutated_defaults.py --repo DIR

The pre-commit hook passes a file list. CI uses --repo to scan the tree.
"""

import argparse
import ast
import os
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

# Skip docs, vendored code and directories where CI installs dependencies.
# --repo also skips hidden directories and symbolic links.
REPO_EXCLUDES = {
    "doc",
    "egs2/TEMPLATE/asr1/steps",
    "egs2/TEMPLATE/asr1/utils",
    "egs2/TEMPLATE/tts1/sid",
    "test_utils/bats-assert",
    "test_utils/bats-core",
    "test_utils/bats-support",
    "tools",
}

# Analyze each nested scope separately.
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
    """Yield body nodes with the comprehension names bound at each node.

    Skip nested scopes. Visit each iterable in the scope that exists before
    its loop variable is bound.
    """
    stack = [
        (node, frozenset()) for node in func.body if not isinstance(node, NESTED_SCOPES)
    ]
    while stack:
        node, shadowed = stack.pop()
        yield node, shadowed
        if isinstance(node, COMPREHENSIONS):
            inner = shadowed
            for generator in node.generators:
                stack.append((generator.iter, inner))
                inner = inner | bound_names([generator.target])
                stack.append((generator.target, inner))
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


COPY_FUNCTIONS = {"copy", "deepcopy"}


def copy_imports(tree):
    """Return the aliases for the copy module and its two copy functions.

    Count a bare copy or deepcopy call only if the file imports that name
    from the copy module.
    """
    modules, functions = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {a.asname or a.name for a in node.names if a.name == "copy"}
        elif isinstance(node, ast.ImportFrom) and node.module == "copy":
            functions |= {
                a.asname or a.name for a in node.names if a.name in COPY_FUNCTIONS
            }
    return modules, functions


def is_new_object(value, copy_names):
    """Recognize literals, comprehensions, constructors and copy calls.

    Use copy_names to recognize imports from the copy module.
    """
    modules, functions = copy_names
    if isinstance(
        value,
        (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp),
    ):
        return True
    if not isinstance(value, ast.Call):
        return False
    func = value.func
    if isinstance(func, ast.Name):
        return func.id in MUTABLE_CALLS or func.id in functions
    if isinstance(func, ast.Attribute):
        if func.attr == "copy" and not value.args and not value.keywords:
            return True
        return (
            func.attr in COPY_FUNCTIONS
            and isinstance(func.value, ast.Name)
            and func.value.id in modules
        )
    return False


def copies(func, names, copy_names):
    """Find where top-level assignments finish rebinding each parameter.

    Skip assignments inside branches because another path can bypass them.
    """
    rebound = {name: [] for name in names}
    for node in func.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        else:
            continue
        if not is_new_object(node.value, copy_names):
            continue
        for name in bound_names(targets) & names:
            rebound[name].append((node.end_lineno, node.end_col_offset))
    return rebound


def check_source(source, filename):
    """Return one error message per modified default argument in source."""
    errors = []
    tree = ast.parse(source, filename)
    copy_names = copy_imports(tree)
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        names = mutable_defaults(func)
        if not names:
            continue
        rebound = copies(func, names, copy_names)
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


def repo_files(root):
    """Return the .py files under root, skipping REPO_EXCLUDES, in sorted order."""
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, root)
        dirnames[:] = [
            d
            for d in dirnames
            if not d.startswith(".")
            and os.path.normpath(os.path.join(rel, d)) not in REPO_EXCLUDES
            and not os.path.islink(os.path.join(dirpath, d))
        ]
        files += [
            os.path.join(dirpath, f)
            for f in filenames
            if f.endswith(".py") and not os.path.islink(os.path.join(dirpath, f))
        ]
    return sorted(files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*")
    parser.add_argument("--repo", help="check every .py file under this directory")
    args = parser.parse_args(argv)
    if bool(args.files) == bool(args.repo):
        parser.error("give either files or --repo")
    files = repo_files(args.repo) if args.repo else args.files
    errors = []
    for filename in files:
        with open(filename, encoding="utf-8") as f:
            source = f.read()
        try:
            errors += check_source(source, filename)
        except SyntaxError as e:
            errors.append(f"{filename}:{e.lineno}: cannot parse: {e.msg}")
    for error in errors:
        print(error)
    if args.repo:
        print(f"checked {len(files)} files, {len(errors)} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
