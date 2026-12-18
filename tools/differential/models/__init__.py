"""Model generators. Each module defines `MODELS: dict[str, builder]`.

A builder is `builder(rng, index) -> dict` with keys `kind`, `input`, `expected`
(or None), `sm_error`, and optionally `divergence` and `meta`. It may raise
`common.Skip` to ask the driver for a redraw.
"""
