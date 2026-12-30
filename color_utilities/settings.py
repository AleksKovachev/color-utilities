"""
Library-wide settings: choices that hold for a whole program rather than for one call.

    ### Usage:
        * Set:
            `cu.settings.matrix_source = MatrixSource.PUBLISHED`      # For the whole program, in every thread
        * Get:
            `cu.settings.matrix_source`                               # The setting in effect
        * Single use:
            `with cu.settings(allow_imaginary_colors=False):`
                `...`                                            # Only inside the block, in this thread
"""

from contextvars import ContextVar

from .options import MatrixSource

__all__ = ["settings"]

_DEFAULTS = {"matrix_source": MatrixSource.CALCULATED_XY_WHITE, "allow_imaginary_colors": True}


def _check(name: str, value) -> None:
    if name not in _DEFAULTS:
        raise TypeError(f"There's no setting named {name!r}! The settings: {', '.join(_DEFAULTS)}")
    if name == "matrix_source" and not isinstance(value, MatrixSource):
        raise TypeError(f"matrix_source must be a MatrixSource member, got {value!r}!")
    if name == "allow_imaginary_colors" and not isinstance(value, bool):
        raise TypeError(f"allow_imaginary_colors must be True or False, got {value!r}!")


class Settings:
    """### Library-wide settings. There's one, `settings`.

    Set a setting with `=` for the whole program, in every thread. Call the object with settings as keyword \
        arguments for a `with` block: the values hold only inside the block, in the thread (or async task) \
        that entered it, and the previous ones come back when it ends, also after an error. Blocks can nest, \
        and one kept in a variable can be used again, also in several threads at once. \
        A value set with `=` inside a block applies to that thread only after the block ends.

    * `matrix_source` (MatrixSource): where the RGB <-> XYZ matrices come from, see `MatrixSource`. \
        Defaults to CALCULATED_XY_WHITE.
    * `allow_imaginary_colors` (bool): whether values only colors outside the spectral locus have are \
        accepted: X, Y or Z below 0, L* or Oklab L below 0, and x or y outside 0-1 (or x + y above 1). False \
        makes every function that takes an XYZ, L*a*b*, LCh(ab), L*u*v*, LCh(uv), Oklab, OkLCh or Yxy color \
        refuse them in its input. The conversions between RGB and all of these but XYZ go through XYZ, and \
        also refuse an X, Y or Z below 0 there. Results aren't checked: `RGB_to_XYZ` can still give them for \
        a color space with imaginary primaries, and `Lab_to_XYZ` for some a*, b*. a*, b*, u*, v* and \
        Oklab a, b are signed either way. Defaults to True.

    ### Raises:
        TypeError: For a setting that doesn't exist, a value of the wrong type, or a second `Settings` object
    """

    # The library reads only `settings`, so another object's values would quietly do nothing
    _created = False

    def __init__(self) -> None:
        if Settings._created:
            raise TypeError("There's only one Settings object: use color_utilities.settings!")
        Settings._created = True
        self._program = dict(_DEFAULTS)
        # The values of the with blocks, kept only in the thread (or async task) that entered them. There's one
        # dictionary for each open block, with the values of the blocks around it too. The blocks themselves keep
        # nothing, so the same one can be used in several threads, or inside itself.
        self._blocks: ContextVar[tuple[dict, ...]] = ContextVar("settings_blocks", default=())

    def _get(self, name: str):
        # The value of the innermost with block, or the program's
        blocks = self._blocks.get()
        return blocks[-1].get(name, self._program[name]) if blocks else self._program[name]

    def _set(self, name: str, value) -> None:
        _check(name, value)
        self._program[name] = value

    @property
    def matrix_source(self) -> MatrixSource:
        """Where the RGB <-> XYZ matrices come from, see `MatrixSource`"""
        return self._get("matrix_source")

    @matrix_source.setter
    def matrix_source(self, value: MatrixSource) -> None:
        self._set("matrix_source", value)

    @property
    def allow_imaginary_colors(self) -> bool:
        """Whether values only colors outside the spectral locus have are accepted"""
        return self._get("allow_imaginary_colors")

    @allow_imaginary_colors.setter
    def allow_imaginary_colors(self, value: bool) -> None:
        self._set("allow_imaginary_colors", value)

    def __call__(self, **values) -> "SettingsBlock":
        return SettingsBlock(values)

    def __setattr__(self, name: str, value) -> None:
        # A misspelled setting raises instead of quietly becoming a new attribute
        if not name.startswith("_") and name not in _DEFAULTS:
            raise TypeError(f"There's no setting named {name!r}! The settings: {', '.join(_DEFAULTS)}")
        super().__setattr__(name, value)

    def __repr__(self) -> str:
        return f"settings({', '.join(f'{name}={self._get(name)!r}' for name in _DEFAULTS)})"


class SettingsBlock:
    """### The with block that calling `settings` returns

    ### Raises:
        TypeError: For a setting that doesn't exist, or a value of the wrong type
    """

    def __init__(self, values: dict) -> None:
        for name, value in values.items():
            _check(name, value)
        self._values = values

    def __enter__(self) -> Settings:
        # pylint: disable=protected-access
        blocks = settings._blocks.get()
        outer = blocks[-1] if blocks else {}
        settings._blocks.set((*blocks, {**outer, **self._values}))
        return settings

    def __exit__(self, *exc_info) -> None:
        # pylint: disable=protected-access
        settings._blocks.set(settings._blocks.get()[:-1])


settings = Settings()
