"""The math of the transfer functions, one family per module: `display`, `hdr`, `photo`, `aces` \
    and `camera`. The public functions of the same names, in the `transfer_functions` package, \
    describe the options and give the references.

Every kernel takes the arguments of its public function, except `output`: `RGB` as floats on the 0-1 \
    scale, already checked and possibly outside it, `decode`, `depth` and the options. It returns \
    3 floats: the encoded values on the 0-1 scale, unrounded, or the linear values with `decode=True`.

Unlike the other kernels, these have defaults and check their options. The conversions pass on the \
    options of a color space's transfer function without knowing them, so only the transfer \
    function can check them and fill in the missing ones. They also pass on the depth, so every \
    kernel takes it, although most formulas don't use it.
"""
