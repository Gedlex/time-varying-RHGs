import warnings
from typing import Literal

import numpy as np
from matplotlib import figure
from numpy import ndarray

type Definiteness = Literal["pos_def", "semi_def", "indef"]

_LABELS: dict[Definiteness, str] = {
    "pos_def": "positive definite",
    "semi_def": "positive semi-definite",
    "indef": "indefinite",
}


def definiteness(A: ndarray, tol: float = 1e-8) -> Definiteness:
    """Classifies a symmetric matrix by its definiteness.

    Args:
        A: Symmetric matrix.
        tol: Tolerance on the smallest eigenvalue for positive semi-definiteness.

    Returns:
        "pos_def", "semi_def", or "indef".

    Raises:
        ValueError: If A is not symmetric.
    """
    if not np.allclose(A, A.T):
        raise ValueError("Matrix is not symmetric")
    try:
        np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        return "semi_def" if np.all(np.linalg.eigvalsh(A) > -tol) else "indef"
    return "pos_def"


def check_convexity(**matrices: ndarray) -> dict[str, ndarray]:
    """Reports the definiteness of time-varying cost matrices.

    Prints a summary per matrix and warns if a matrix is indefinite at any time.

    Args:
        **matrices: Matrices of shape (T, n, n), keyed by name.

    Returns:
        For each name, the definiteness at every time as an array of shape (T,).
    """
    results = {}
    for name, A in matrices.items():
        kinds = np.array([definiteness(A_t) for A_t in A])
        results[name] = kinds

        if np.all(kinds == kinds[0]):
            msg = f"{name} is {_LABELS[kinds[0]]} for all times."
        else:
            parts = [
                f"{_LABELS[kind]} at t = {np.flatnonzero(kinds == kind)}"
                for kind in ("semi_def", "indef")
                if kind in kinds
            ]
            rest = ", and positive definite otherwise" if "pos_def" in kinds else ""
            msg = f"{name} is {' and '.join(parts)}{rest}."

        if "indef" in kinds:
            warnings.warn(msg, stacklevel=2)
        else:
            print(msg)
    return results


def adjust_margins(
    fig: figure.Figure,
    width: float | None = None,
    height: float | None = None,
    top: float | None = None,
    bottom: float | None = None,
    wspace: float | None = None,
    hspace: float | None = None,
    wshift: float | None = None,
    pad: float = 0.5,
    textwidth: float = 5.90552,
) -> figure.Figure:
    """Resizes a figure for export so that its plotting area has a fixed size.

    The figure is made as wide as the text, and the plotting area of the given width is
    placed horizontally within it. The figure height is the plotting area height plus the
    top and bottom margins. Margins that are not given are taken from `tight_layout`.
    The figure's layout engine is removed, since the margins are set by hand.

    Args:
        fig: Figure to resize, modified in place.
        width: Width of the plotting area in inches. Defaults to the current figure width.
        height: Height of the plotting area in inches. Defaults to the current figure
            height.
        top: Margin above the plotting area in inches.
        bottom: Margin below the plotting area in inches.
        wspace: Horizontal spacing between subplots.
        hspace: Vertical spacing between subplots.
        wshift: Horizontal position of the plotting area between -1 (flush left) and 1
            (flush right). Defaults to centered.
        pad: Padding passed to `tight_layout`, as a fraction of the font size.
        textwidth: Width of the figure in inches, typically the text width of the
            document. Defaults to 15 cm.

    Returns:
        The resized figure.

    Raises:
        ValueError: If width is larger than textwidth.
    """
    # Change layout engine for export
    if fig.get_layout_engine() is not None:
        fig.set_layout_engine(None)

    # Get figure size
    width = fig.get_figwidth() if width is None else width
    height = fig.get_figheight() if height is None else height

    # Check width
    if textwidth < width:
        raise ValueError(
            "The figure width specified is too large for the specified textwidth."
        )

    # Compute tight margins
    fig.tight_layout(pad=pad)
    parms = fig.subplotpars

    # Get margins
    top_inch = (1 - parms.top) * fig.get_figheight() if top is None else top
    bottom_inch = parms.bottom * fig.get_figheight() if bottom is None else bottom
    wspace = parms.wspace * fig.get_figwidth() if wspace is None else wspace
    hspace = parms.hspace * fig.get_figheight() if hspace is None else hspace

    # Adjust figure height
    adjusted_height = height + top_inch + bottom_inch
    fig.set_size_inches(textwidth, adjusted_height)

    # Compute adjusted margins
    margin = 1 - (width / textwidth)
    left = margin / 2 * (1 + wshift) if wshift is not None else margin / 2
    right = (1 - margin / 2 * (1 - wshift)) if wshift is not None else (1 - margin / 2)

    # Update margins
    fig.subplots_adjust(
        left=left,
        right=right,
        top=1 - top_inch / adjusted_height,
        bottom=bottom_inch / adjusted_height,
        wspace=wspace / adjusted_height,
        hspace=hspace / adjusted_height,
    )

    return fig
