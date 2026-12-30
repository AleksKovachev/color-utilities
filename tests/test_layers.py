"""Tests for the layers of the package: what each module may import, call and hold

The modules are only read, not imported, so imports inside functions count too.
"""
import ast
import unittest
from collections.abc import Iterator
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

import color_utilities as cu

PACKAGE = cu.__name__

# The layers from the lowest to the highest. A module imports only from its own layer and the ones below it.
# A package stands for all its modules, except the ones listed by their own names.
LAYERS = (
    # The foundations: the options, the types, the settings, the checks and the return helpers
    ("options", "types", "settings", "_internal"),
    # The data tables. The kernels of the transfer functions read two of them.
    ("data",),
    # The math of the transfer functions, which checks only their options
    ("_kernels.transfer_functions",),
    ("transfer_functions",),
    # The color space table, which holds the transfer functions and their kernels
    ("data.color_spaces",),
    # The rest of the math, without checks and output forms
    ("_kernels",),
    # The public functions
    ("rgb", "hue_models", "cmyk", "perceptual", "measure", "adjust", "mixing", "schemes", "research_models",
     "colorimetry", "video", "kernels"),
    # The function that converts between any two color forms
    ("convert",),
    # The Color class and the package itself
    ("color_class", ""),
)
# The layers of the kernels
KERNELS = ("_kernels", "_kernels.transfer_functions")
# The checks that the kernels of the transfer functions call. The conversions pass on the options and the depth
# without knowing the transfer function, so only its kernel can check them.
TRANSFER_CHECKS = ("check_depth", "check_limits")


def get_layer(module: str) -> int:
    """Returns the position in LAYERS of a module, by its name inside the package"""
    positions = {name: position for position, layer in enumerate(LAYERS) for name in layer}
    name = module
    while name not in positions:
        if not name.rpartition(".")[0]:
            raise ValueError(f"The module {module} has no layer: add it to LAYERS")
        name = name.rpartition(".")[0]
    return positions[name]


def is_docstring(node: ast.stmt) -> bool:
    """Checks if a statement is only a string"""
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def get_assigned_names(node: ast.stmt) -> list[str]:
    """Returns the names an assignment sets, or an empty list for any other statement"""
    targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
    return [target.id for target in targets if isinstance(target, ast.Name)]


def get_calls(node: ast.AST, function: str = "") -> Iterator[tuple[str, str]]:
    """Yields every call under a node as the names of the function that makes it and of the function it calls

    The name of a function inside a class or another function has the names around it: `Color.convert_to`."""
    for child in ast.iter_child_nodes(node):
        inside = function
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            inside = f"{function}.{child.name}".lstrip(".")
        if isinstance(child, ast.Call) and isinstance(child.func, (ast.Name, ast.Attribute)):
            yield inside, child.func.id if isinstance(child.func, ast.Name) else child.func.attr
        yield from get_calls(child, inside)


class TestLayers(unittest.TestCase):
    """Tests for the rules every module of the package follows"""
    # By the module's name inside the package, "" for the package itself
    paths: dict[str, Path]
    trees: dict[str, ast.Module]
    imports: dict[str, set[str]]

    @classmethod
    def setUpClass(cls) -> None:
        package = Path(cu.__file__).parent
        cls.paths = {}
        for path in package.rglob("*.py"):
            parts = path.relative_to(package).with_suffix("").parts
            cls.paths[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
        cls.trees = {module: ast.parse(path.read_text(encoding="utf-8")) for module, path in cls.paths.items()}
        cls.imports = {module: cls.get_imports(module) for module in cls.paths}

    @classmethod
    def get_imports(cls, module: str) -> set[str]:
        """Returns the modules of the package that a module imports, with the packages those imports load"""
        full_name = f"{PACKAGE}.{module}".rstrip(".")
        parent = full_name if cls.paths[module].name == "__init__.py" else full_name.rpartition(".")[0]
        full_names = {f"{PACKAGE}.{name}".rstrip("."): name for name in cls.paths}
        imports = set()
        for node in ast.walk(cls.trees[module]):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                source = resolve_name("." * node.level + (node.module or ""), parent)
                # An imported name is a module of the source, or something the source defines
                names = [f"{source}.{alias.name}" for alias in node.names]
                names = [name if name in full_names else source for name in names]
            imports.update(full_names[name] for name in names if name in full_names)
        # Importing data.color_spaces loads data first, unless the module itself is inside data
        for name in tuple(imports):
            while name := name.rpartition(".")[0]:
                if not f"{module}.".startswith(f"{name}."):
                    imports.add(name)
        return imports

    @classmethod
    def only_exports(cls, module: str) -> bool:
        """Checks if a module is there only to export the functions of other modules: a package, `perceptual` or \
            `kernels`"""
        return cls.paths[module].name == "__init__.py" or module in ("perceptual", "kernels")

    def test_import_loops(self):
        """Test that the modules of the package don't import each other in a loop"""
        self.assertIn("options", self.imports["colorimetry.rgb_xyz"])
        try:
            TopologicalSorter(self.imports).prepare()
        except CycleError as error:
            loop = " -> ".join(module or PACKAGE for module in error.args[1])
            self.fail(f"The modules import each other in a loop: {loop}")

    def test_import_layers(self):
        """Test that every module imports only from its own layer and the ones below it

        A package that imports nothing itself is the exception: the lower layers load `_kernels` when they import
        `_kernels.transfer_functions`."""
        empty = {module for module, path in self.paths.items() if path.name == "__init__.py" and not self.imports[module]}
        self.assertIn("_kernels", empty)
        upward = {(module, imported) for module, imports in self.imports.items() for imported in imports - empty
                  if get_layer(imported) > get_layer(module)}
        self.assertEqual(upward, set())

    def test_public_modules(self):
        """Test that no public module imports another one: what they share is in the layers below them

        The modules that only export the functions of other modules are the exception."""
        public = {module for module in self.paths if get_layer(module) == get_layer("rgb")}
        found = {(module, imported) for module in public if not self.only_exports(module)
                 for imported in self.imports[module] & public}
        self.assertEqual(found, set())

    def test_transfer_functions(self):
        """Test that the layers above the color space table use the kernels of the transfer functions, not the \
            public ones, which check and format the colors again"""
        found = {(module, imported) for module, imports in self.imports.items() for imported in imports
                 if module and get_layer(module) >= get_layer("_kernels")
                 and get_layer(imported) == get_layer("transfer_functions")}
        self.assertEqual(found, set())
        readers = {module for module, tree in self.trees.items() for node in ast.walk(tree)
                   if isinstance(node, ast.Attribute) and node.attr == "transfer_function"}
        self.assertEqual(readers, set())

    def test_checks(self):
        """Test that only public functions call the checks of the input values and the return helpers

        The foundations define them, the private functions of `convert` pick them for each color form, and the \
            private methods of Color share them between its constructors. A check can call another one. The \
            kernels of the transfer functions call only `TRANSFER_CHECKS`."""
        found = set()
        for module, tree in self.trees.items():
            if get_layer(module) in map(get_layer, ("_internal", "convert", "color_class")):
                continue
            is_private = get_layer(module) in map(get_layer, KERNELS)
            allowed = TRANSFER_CHECKS if get_layer(module) == get_layer("_kernels.transfer_functions") else ()
            for function, called in get_calls(tree):
                if function.startswith("check_"):
                    continue
                if called.startswith(("check_", "return_")) and called not in allowed and (
                        is_private or function.startswith("_") or not function):
                    found.add((f"{module}.{function}", called))
        self.assertEqual(found, set())

    def test_kernels_and_settings(self):
        """Test that no kernel reads the settings: a kernel takes them as arguments"""
        readers = {module for module, imports in self.imports.items()
                   if get_layer(module) in map(get_layer, KERNELS) and "settings" in imports}
        self.assertEqual(readers, set())

    def test_data(self):
        """Test that the modules of `data` hold only tables and the named tuples they're made of"""
        for module, tree in self.trees.items():
            if module.partition(".")[0] != "data":
                continue
            for node in tree.body:
                with self.subTest(module=module, line=node.lineno):
                    if isinstance(node, ast.ClassDef):
                        self.assertEqual([ast.unparse(base) for base in node.bases], ["NamedTuple"])
                        self.assertTrue(all(is_docstring(i) or isinstance(i, ast.AnnAssign) for i in node.body))
                    else:
                        self.assertTrue(isinstance(node, (ast.Import, ast.ImportFrom)) or is_docstring(node)
                                        or get_assigned_names(node), ast.unparse(node)[:80])

    def test_exporting_modules(self):
        """Test that the `__init__.py` files, `perceptual` and `kernels` hold only imports, `__all__` and the \
            removal of helper names"""
        for module, tree in self.trees.items():
            if not self.only_exports(module):
                continue
            for node in tree.body:
                with self.subTest(module=module or PACKAGE, line=node.lineno):
                    self.assertTrue(isinstance(node, (ast.Import, ast.ImportFrom, ast.Delete)) or is_docstring(node)
                                    or get_assigned_names(node) == ["__all__"], ast.unparse(node)[:80])
