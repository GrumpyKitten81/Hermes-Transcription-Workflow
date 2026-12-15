"""Keep the package's dependency direction and invocation boundaries enforceable."""

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "src/audioanalysis"
ALLOWED = {
    "core": {"core"},
    "infrastructure": {"core", "infrastructure"},
    "config": {"core", "config"},
    "processing": {"core", "processing"},
    "application": {"core", "config", "processing", "application"},
}


def modules():
    for path in PACKAGE.rglob("*.py"):
        name = "audioanalysis." + ".".join(path.relative_to(PACKAGE).with_suffix("").parts)
        yield name.removesuffix(".__init__"), ast.parse(path.read_text(encoding="utf-8"))


def dependencies(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("audioanalysis."):
                for alias in node.names:
                    child = PACKAGE.joinpath(*node.module.split(".")[1:], alias.name)
                    yield (
                        node.module + "." + alias.name
                        if (child.with_suffix(".py").is_file() or child.is_dir())
                        else node.module
                    )
        elif isinstance(node, ast.Import):
            yield from (a.name for a in node.names if a.name.startswith("audioanalysis."))
        elif isinstance(node, ast.Call) and node.args:
            if isinstance(node.func, ast.Attribute) and node.func.attr == "import_module":
                value = node.args[0]
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    if value.value.startswith("audioanalysis."):
                        yield value.value


def test_layers_only_depend_on_allowed_layers():
    violations = []
    for module, tree in modules():
        layer = module.split(".")[1] if "." in module else ""
        for dependency in dependencies(tree):
            target = dependency.split(".")[1]
            if layer in ALLOWED and target not in ALLOWED[layer]:
                violations.append((module, dependency))
            if module.startswith(
                (
                    "audioanalysis.adapters.asr.",
                    "audioanalysis.adapters.llm.",
                    "audioanalysis.adapters.storage.",
                )
            ):
                if target in {"application", "cli", "bootstrap"}:
                    violations.append((module, dependency))
    assert violations == []


def test_module_import_graph_has_no_cycles_including_type_imports():
    graph = {name: set(dependencies(tree)) for name, tree in modules()}
    visited = set()
    active = []

    def visit(name):
        assert name not in active, " -> ".join([*active, name])
        if name in visited:
            return
        active.append(name)
        for dependency in sorted(graph.get(name, ())):
            visit(dependency)
        active.pop()
        visited.add(name)

    for name in sorted(graph):
        visit(name)


def test_only_input_boundary_reads_process_environment():
    violations = []
    for module, tree in modules():
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "os" and node.attr in {
                    "environ",
                    "getenv",
                    "putenv",
                    "unsetenv",
                }:
                    if module != "audioanalysis.config.environment":
                        violations.append((module, node.lineno))
    assert violations == []


def test_business_processing_does_not_read_or_write_files():
    violations = []
    operations = {"open", "read_text", "read_bytes", "write_text", "write_bytes", "mkdir"}
    for module, tree in modules():
        if not module.startswith(("audioanalysis.core.", "audioanalysis.processing.")):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = (
                    node.func.attr
                    if isinstance(node.func, ast.Attribute)
                    else (node.func.id if isinstance(node.func, ast.Name) else "")
                )
                if name in operations:
                    # Physical writing is a capability, not a local filesystem call.
                    if (
                        isinstance(node.func, ast.Attribute)
                        and ast.unparse(node.func.value) == "services.storage"
                    ):
                        continue
                    violations.append((module, node.lineno, name))
    assert violations == []


def test_argument_parsing_stays_at_incoming_boundaries():
    violations = []
    for module, tree in modules():
        if module.startswith(
            (
                "audioanalysis.cli",
                "audioanalysis.adapters.termux",
                "audioanalysis.adapters.scheduler",
            )
        ):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(a.name == "argparse" for a in node.names):
                violations.append(module)
            elif isinstance(node, ast.ImportFrom) and node.module == "argparse":
                violations.append(module)
    assert violations == []


def test_outgoing_adapters_do_not_depend_on_the_service_container():
    violations = []
    for module, tree in modules():
        if not module.startswith(
            (
                "audioanalysis.adapters.asr.",
                "audioanalysis.adapters.llm.",
                "audioanalysis.adapters.storage.",
            )
        ):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "audioanalysis.core.ports":
                if any(alias.name in {"Services", "DEFAULT_SERVICES"} for alias in node.names):
                    violations.append(module)
    assert violations == []


def test_environment_loading_only_happens_at_invocation_entrypoints():
    violations = []
    for module, tree in modules():
        if module in {"audioanalysis.cli", "audioanalysis.cli.worker"}:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id == "load_environment":
                    violations.append(module)
    assert violations == []


def test_service_capabilities_have_public_operation_names():
    tree = ast.parse((PACKAGE / "core/ports.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name.endswith("Services"):
            for field in node.body:
                if isinstance(field, ast.AnnAssign):
                    assert field.target.id.islower() and not field.target.id.startswith("_")
