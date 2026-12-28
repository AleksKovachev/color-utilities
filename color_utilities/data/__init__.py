"""The data tables, with their sources in comments, one topic per module: `color_spaces`, \
    `illuminants`, `adaptation_matrices`, `oklab`, `constants` and `arri_logc3`.
"""
# The modules aren't imported here: color_spaces reads transfer_functions, which reads arri_logc3,
# so importing them all with the package would make a loop.
