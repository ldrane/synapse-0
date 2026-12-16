"""SYNAPSE-0 parser portfolio: compose one router from many layout parsers.

A "part" is a complete parser module source (the same shape cold start
promotes). Composition renames each part's top-level names with a ``_sp<index>_``
prefix so helpers, constants and entry functions never collide, keeps the
original sources inside the artifact, and appends a small dispatcher keyed by
part index. Renaming is done on the AST: text inside string literals (regex
patterns) is never rewritten.

Routes are the persistent fingerprint -> part map the future engine uses to
send each layout to the parser that was built for it.
"""
import ast
import json
import os

from core._lock import file_lock

_PREFIX = "_sp"
_PART_ENTRY = "_SYNAPSE_PARTS"
_SOURCES = "_SYNAPSE_SOURCES"


def _assignment_names(target: ast.AST) -> list[str]:
    """Names bound by one assignment target (Name, or Tuple/List of Names)."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for element in target.elts:
            names.extend(_assignment_names(element))
        return names
    return []


def _top_level_names(tree: ast.Module) -> set[str]:
    """Names the part defines at module level; imports are deliberately excluded."""
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                names.update(_assignment_names(target))
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            names.update(_assignment_names(node.target))
    return names


class _Renamer(ast.NodeTransformer):
    """Rename every binding/reference of the part's own top-level identifiers."""

    def __init__(self, mapping: dict[str, str]):
        self.mapping = mapping

    def visit_Name(self, node: ast.Name):
        if node.id in self.mapping:
            node.id = self.mapping[node.id]
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef):
        if node.name in self.mapping:
            node.name = self.mapping[node.name]
        self.generic_visit(node)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        if node.name in self.mapping:
            node.name = self.mapping[node.name]
        self.generic_visit(node)
        return node

    def visit_arg(self, node: ast.arg):
        if node.arg in self.mapping:
            node.arg = self.mapping[node.arg]
        return node

    def visit_keyword(self, node: ast.keyword):
        if node.arg is not None and node.arg in self.mapping:
            node.arg = self.mapping[node.arg]
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler):
        if node.name is not None and node.name in self.mapping:
            node.name = self.mapping[node.name]
        self.generic_visit(node)
        return node


def rename_part(source: str, func_name: str, index: int) -> str:
    """Return one part with its top-level identifiers prefixed ``_sp<index>_``.

    Raises ``ValueError`` when the part does not define ``func_name`` (the
    dispatcher needs every part to expose the same entry point)."""
    tree = ast.parse(source)
    names = _top_level_names(tree)
    if func_name not in names:
        raise ValueError(
            f"part {index} does not define {func_name!r} (top-level names: {sorted(names)})"
        )
    prefix = f"{_PREFIX}{index}_"
    mapping = {name: prefix + name for name in names}
    renamed = _Renamer(mapping).visit(tree)
    ast.fix_missing_locations(renamed)
    return ast.unparse(renamed)


def compose(func_name: str, sources: list[str] | tuple[str, ...]) -> str:
    """Compose renamed parts into one deterministic, sandbox-valid artifact."""
    parts = list(sources)
    if not parts:
        raise ValueError("cannot compose an empty portfolio")
    renamed = [rename_part(source, func_name, index) for index, source in enumerate(parts)]

    # A trailing comma keeps every size a real tuple: a one-part portfolio
    # would otherwise emit `(_sp0_task)` (a parenthesized function), and the
    # dispatcher's `_SYNAPSE_PARTS[part]` would fail on cold start.
    entries = "".join(f"{_PREFIX}{index}_{func_name}, " for index in range(len(parts)))
    block = "\n\n".join(renamed)
    tail = (
        f"\n\n{_SOURCES} = {tuple(parts)!r}\n"
        f"{_PART_ENTRY} = ({entries})\n"
        f"def {func_name}(raw_text, part=0):\n"
        f"    return {_PART_ENTRY}[part](raw_text)\n"
    )
    return block + tail


def sources_of(code: str) -> list[str] | None:
    """The original part sources embedded by ``compose``; None for a plain parser."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == _SOURCES
        ):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                return None
            if isinstance(value, (tuple, list)):
                return list(value)
            return None
    return None


class RouteStore:
    """Persistent fingerprint -> part routing plus per-fingerprint heal failures.

    ``failed`` counts failed heals for a fingerprint; ``llm_only`` marks a
    fingerprint that should stop trying to synthesize a parser. Every mutation
    is written atomically under an advisory file lock, so two processes cannot
    lose each other's routes.
    """

    def __init__(self, path: str):
        self.path = path
        self.routes: dict[str, int] = {}
        self.failed: dict[str, int] = {}
        self.llm_only: set[str] = set()
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            self.routes = {
                str(key): int(value)
                for key, value in (payload.get("routes") or {}).items()
            }
            self.failed = {
                str(key): int(value)
                for key, value in (payload.get("failed") or {}).items()
            }
            self.llm_only = set(payload.get("llm_only") or [])
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            # A corrupt routing cache is discarded, not fatal: the next
            # request can always fall back to synthesis.
            self.routes = {}
            self.failed = {}
            self.llm_only = set()

    def _save(self) -> None:
        payload = {
            "routes": self.routes,
            "failed": self.failed,
            "llm_only": sorted(self.llm_only),
        }
        with file_lock(self.path + ".lock"):
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            tmp = f"{self.path}.tmp"
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)

    def get(self, fp: str) -> int | None:
        return self.routes.get(fp)

    def bind(self, fp: str, part: int) -> None:
        self.routes[fp] = part
        # A successful bind is a fresh start: the old heal failures are gone.
        self.failed.pop(fp, None)
        self._save()

    def record_failure(self, fp: str) -> int:
        count = self.failed.get(fp, 0) + 1
        self.failed[fp] = count
        self._save()
        return count

    def give_up(self, fp: str) -> None:
        self.llm_only.add(fp)
        self._save()

    def is_llm_only(self, fp: str) -> bool:
        return fp in self.llm_only
