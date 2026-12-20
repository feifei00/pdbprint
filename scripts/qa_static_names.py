"""Lightweight AST undefined-name scanner (catches missing imports such as `export_parts_to_3mf`)."""

import ast
import builtins
import os
import sys

ROOTS = [
    r"E:\分子模型打印系统开发\chimerax-protein3mf\src",
    r"E:\分子模型打印系统开发\chimerax-protein3mf\pymol_plugin\pdbprint_pymol",
    r"E:\分子模型打印系统开发\chimerax-protein3mf\blender_addon\pdbprint_blender",
]
BUILTINS = set(dir(builtins)) | {"__file__", "__name__", "__doc__"}


def scan(path):
    tree = ast.parse(open(path, "r", encoding="utf-8").read(), filename=path)
    bound = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            if not isinstance(node, ast.ClassDef):
                a = node.args
                for arg in a.args + a.kwonlyargs + getattr(a, "posonlyargs", []):
                    bound.add(arg.arg)
                if a.vararg:
                    bound.add(a.vararg.arg)
                if a.kwarg:
                    bound.add(a.kwarg.arg)
        elif isinstance(node, ast.Lambda):
            a = node.args
            for arg in a.args + a.kwonlyargs:
                bound.add(arg.arg)
            if a.vararg:
                bound.add(a.vararg.arg)
            if a.kwarg:
                bound.add(a.kwarg.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for al in node.names:
                bound.add((al.asname or al.name).split(".")[0])
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
    missing = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in bound and node.id not in BUILTINS:
                missing.append((node.lineno, node.id))
    return sorted(set(missing))


def main():
    total = 0
    for root in ROOTS:
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in ("__pycache__",)]
            for fn in fns:
                if fn.endswith(".py"):
                    p = os.path.join(dp, fn)
                    for line, name in scan(p):
                        total += 1
                        print(f"UNDEFINED {name!r} at {p}:{line}")
    print(f"undefined-name findings: {total}")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
