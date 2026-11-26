"""Independent Lorentz checks for handwritten rank-one currents.

Components are (x, y, z, E), with metric diag(-1, -1, -1, +1).
No helicity kernel, CG coefficients, or fitted normalization is used.
Time components and p.A are diagnostics, not acceptance criteria.
Only proper orthochronous transformations are tested; parity and photon
Ward identities require separate checks.
"""
from __future__ import annotations

import numpy as np


METRIC_DIAGONAL = np.array([-1.0, -1.0, -1.0, 1.0])
METRIC = np.diag(METRIC_DIAGONAL)


def minkowski_dot(first, second):
    """Contract two upper-index four-vectors, including complex currents."""
    return np.sum(np.asarray(first) * np.asarray(second) * METRIC_DIAGONAL, axis=-1)


def boost_matrix(beta):
    """Return the passive boost E' = gamma * (E - beta.p)."""
    beta = np.asarray(beta, dtype=float)
    if beta.shape != (3,) or not np.isfinite(beta).all():
        raise ValueError("beta must be a finite three-vector")
    beta_squared = float(beta @ beta)
    if beta_squared >= 1.0:
        raise ValueError("boost requires |beta| < 1")
    gamma = 1.0 / np.sqrt(1.0 - beta_squared)
    transform = np.eye(4)
    transform[:3, :3] += gamma ** 2 / (gamma + 1.0) * np.outer(beta, beta)
    transform[:3, 3] = -gamma * beta
    transform[3, :3] = -gamma * beta
    transform[3, 3] = gamma
    return transform


def rotation_matrix(axis, angle):
    """Embed a spatial axis-angle rotation in a Lorentz matrix."""
    axis = np.asarray(axis, dtype=float)
    if (axis.shape != (3,) or not np.isfinite(axis).all()
            or np.linalg.norm(axis) == 0.0 or not np.isfinite(angle)):
        raise ValueError("rotation requires a finite nonzero axis and finite angle")
    axis = axis / np.linalg.norm(axis)
    cross_matrix = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    transform = np.eye(4)
    transform[:3, :3] = (
        np.cos(angle) * np.eye(3)
        + (1.0 - np.cos(angle)) * np.outer(axis, axis)
        + np.sin(angle) * cross_matrix
    )
    return transform


def transform_vectors(vectors, transform):
    """Transform upper vectors stored along the last axis."""
    return np.asarray(vectors) @ np.asarray(transform).T


def sample_transforms(seed=11):
    """Deterministic rotations, boosts, and noncommuting compositions."""
    rotation = rotation_matrix([1.0, 2.0, -3.0], 0.73)
    first_boost = boost_matrix([0.3, -0.2, 0.1])
    second_boost = boost_matrix([-0.5, 0.2, 0.4])
    random = np.random.default_rng(seed)
    direction = random.normal(size=3)
    direction /= np.linalg.norm(direction)
    random_rotation = rotation_matrix(random.normal(size=3), random.uniform(-np.pi, np.pi))
    return {
        "rotation": rotation,
        "boost_1": first_boost,
        "boost_2": second_boost,
        "rotation_then_boost": first_boost @ rotation,
        "boost_then_rotation": rotation @ second_boost,
        "noncollinear_boosts": second_boost @ first_boost,
        "seeded_composition": boost_matrix(0.72 * direction) @ random_rotation,
    }


def polarization_basis(parent):
    """Three physical polarizations obtained by canonical boost from rest.

Subsequent frame comparisons transport these same states, rather than
reconstructing a new helicity basis in each frame. The first two states
represent the transported rest-frame x/y ensemble, not fixed lab axes.
"""
    parent = np.asarray(parent, dtype=float)
    mass_squared = minkowski_dot(parent, parent)
    if (parent.ndim != 2 or parent.shape[1] != 4 or not np.isfinite(parent).all()
            or np.any(mass_squared <= 0.0) or np.any(parent[:, 3] <= 0.0)):
        raise ValueError("parent must be a finite future timelike (N,4) batch")
    mass = np.sqrt(mass_squared)
    polarizations = np.zeros((len(parent), 3, 4))
    polarizations[:, :, :3] = np.eye(3) + np.einsum(
        "ni,nj->nij", parent[:, :3], parent[:, :3]
    ) / (mass * (parent[:, 3] + mass))[:, None, None]
    polarizations[:, :, 3] = parent[:, :3] / mass[:, None]
    return polarizations


def transverse_current(current, parent):
    """Select the parent-transverse representative of an upper current."""
    return current - parent * (
        minkowski_dot(parent, current) / minkowski_dot(parent, parent)
    )[:, None]


def _comparison(actual, expected, scale=None):
    actual = np.asarray(actual).reshape(len(actual), -1)
    expected = np.asarray(expected).reshape(len(expected), -1)
    denominator = np.maximum(np.linalg.norm(actual, axis=1), np.linalg.norm(expected, axis=1))
    if scale is not None:
        denominator = np.maximum(denominator, scale)
    residuals = np.linalg.norm(actual - expected, axis=1) / np.maximum(
        denominator, np.finfo(float).tiny
    )
    worst_event = int(np.argmax(residuals))
    return float(residuals[worst_event]), worst_event


def _evaluate(evaluate, momenta, parent):
    current = np.array(evaluate(
        {name: values.copy() for name, values in momenta.items()}, parent.copy()
    ), copy=True)
    if current.shape != parent.shape or not np.isfinite(current).all():
        raise ValueError("current must be finite with shape (N,4)")
    return current


def _physical_comparison(reference, actual, parent, transformed_parent,
                         polarizations, transformed_polarizations, transform):
    expected = transform_vectors(reference, transform)
    current_scale = np.maximum(np.linalg.norm(actual, axis=1), np.linalg.norm(expected, axis=1))
    projected, _ = _comparison(
        transverse_current(actual, transformed_parent),
        transform_vectors(transverse_current(reference, parent), transform),
        current_scale,
    )
    reference_amplitude = np.einsum(
        "nki,ni,i->nk", polarizations, reference, METRIC_DIAGONAL
    )
    actual_amplitude = np.einsum(
        "nki,ni,i->nk", transformed_polarizations, actual, METRIC_DIAGONAL
    )
    amplitude_scale = np.maximum(
        np.linalg.norm(reference, axis=1) * np.linalg.norm(polarizations, axis=(1, 2)),
        np.linalg.norm(actual, axis=1) * np.linalg.norm(transformed_polarizations, axis=(1, 2)),
    )
    amplitude, event = _comparison(actual_amplitude, reference_amplitude, amplitude_scale)
    beam_amplitude, _ = _comparison(
        actual_amplitude[:, :2], reference_amplitude[:, :2], amplitude_scale
    )
    intensity, _ = _comparison(
        np.sum(np.abs(actual_amplitude) ** 2, axis=1),
        np.sum(np.abs(reference_amplitude) ** 2, axis=1),
        amplitude_scale ** 2,
    )
    beam_intensity, _ = _comparison(
        np.sum(np.abs(actual_amplitude[:, :2]) ** 2, axis=1),
        np.sum(np.abs(reference_amplitude[:, :2]) ** 2, axis=1),
        amplitude_scale ** 2,
    )
    return {"projected": projected, "amplitude": amplitude, "amplitude_event": event,
            "beam_amplitude": beam_amplitude, "intensity": intensity,
            "beam_intensity": beam_intensity}


def check_vector_covariance(evaluate, momenta, parent, transforms=None, tolerance=1e-10):
    """Audit evaluate(momenta, parent) -> (N,4), without fitting constants.

The declared contract is an upper vector. Lower-vector covariance is a
diagnostic, not a pass of that contract. Physical checks additionally
test equality modulo the parent momentum using all three transported
polarizations. Raw residuals are worst-event relative vector norms;
physical residuals use the unprojected current/polarization norm as an
absolute scale to avoid false failures for exactly longitudinal currents.
All-zero outputs are inconclusive and never pass. Exceptions propagate
so callers can record a failed channel without hiding invalid values.
"""
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    parent = np.asarray(parent, dtype=float)
    if parent.ndim != 2 or parent.shape[1:] != (4,) or len(parent) == 0:
        raise ValueError("parent must have nonempty shape (N,4)")
    polarizations = polarization_basis(parent)
    momenta = {name: np.asarray(values, dtype=float) for name, values in momenta.items()}
    if not momenta or any(values.shape != parent.shape or not np.isfinite(values).all()
                          for values in momenta.values()):
        raise ValueError("momenta must contain finite (N,4) batches matching parent")
    transforms = sample_transforms() if transforms is None else transforms
    if not transforms:
        raise ValueError("at least one Lorentz transformation is required")
    reference = _evaluate(evaluate, momenta, parent)
    norm = float(np.abs(reference).max())
    nonzero = norm > 0.0
    details = []
    for name, transform in transforms.items():
        transform = np.asarray(transform, dtype=float)
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform.T @ METRIC @ transform, METRIC,
                                   rtol=1e-12, atol=1e-12)
                or np.linalg.det(transform) <= 0.0 or transform[3, 3] < 1.0 - 1e-12):
            raise ValueError("%s is not a proper orthochronous Lorentz matrix" % name)
        transformed_parent = transform_vectors(parent, transform)
        transformed_momenta = {key: transform_vectors(values, transform)
                               for key, values in momenta.items()}
        actual = _evaluate(evaluate, transformed_momenta, transformed_parent)
        nonzero = nonzero or bool(np.any(actual))
        upper, upper_event = _comparison(actual, transform_vectors(reference, transform))
        lower, lower_event = _comparison(actual, reference @ np.linalg.inv(transform))
        detail = {"name": str(name), "matrix": transform.tolist(),
                  "rel_up": upper, "event_up": upper_event,
                  "rel_low": lower, "event_low": lower_event}
        transformed_polarizations = transform_vectors(polarizations, transform)
        for suffix, signs in (("up", np.ones(4)), ("low", METRIC_DIAGONAL)):
            physical = _physical_comparison(
                reference * signs, actual * signs, parent, transformed_parent,
                polarizations, transformed_polarizations, transform,
            )
            detail.update({key + "_" + suffix: value for key, value in physical.items()})
        details.append(detail)
    upper = max(detail["rel_up"] for detail in details)
    lower = max(detail["rel_low"] for detail in details)
    kind = "upper" if upper < tolerance else ("lower" if lower < tolerance else "mixed")
    physical_upper = all(detail["amplitude_up"] < tolerance
                         and detail["projected_up"] < tolerance for detail in details)
    physical_lower = all(detail["amplitude_low"] < tolerance
                         and detail["projected_low"] < tolerance for detail in details)
    physical_kind = "upper" if physical_upper else ("lower" if physical_lower else "none")
    if not nonzero:
        kind = physical_kind = "zero"
    worst = max(details, key=lambda detail: detail["rel_up"])
    denominator = np.maximum(np.linalg.norm(parent, axis=1) * np.linalg.norm(reference, axis=1),
                             np.finfo(float).tiny)
    return {
        "kind": kind, "physical_kind": physical_kind,
        "passed": kind == "upper" and physical_upper,
        "T": float(np.abs(reference[:, 3]).max() / max(norm, np.finfo(float).tiny)),
        "pA": float(np.max(np.abs(minkowski_dot(parent, reference)) / denominator)),
        "norm": norm, "events": len(parent), "tolerance": float(tolerance),
        "rel": min(upper, lower), "rel_up": upper, "rel_low": lower,
        "projected_up": max(detail["projected_up"] for detail in details),
        "amplitude_up": max(detail["amplitude_up"] for detail in details),
        "beam_amplitude_up": max(detail["beam_amplitude_up"] for detail in details),
        "intensity_up": max(detail["intensity_up"] for detail in details),
        "beam_intensity_up": max(detail["beam_intensity_up"] for detail in details),
        "worst_transform": worst["name"], "worst_event": worst["event_up"],
        "transforms": details,
    }
