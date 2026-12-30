"""The math of the conversions on normalized floats, with no checks and no formatting, and the \
    lookups in the data tables, which check that their arguments are in the tables. The kernels of \
    the transfer functions also check their options, see the docstring of their package.

Internal: the public functions check their input, call these and format the result. The names and \
    signatures here can change in any version, except the ones that the public module `kernels` exports.
"""
