"""Jacob–Wick cascades with open external spins in a common canonical basis.

Each daughter frame is a lifted helicity rotation followed by a longitudinal
boost, aligned with tf-pwa conventions: the first daughter uses Rz(phi) Ry(theta)
and the second daughter uses Rz(phi - pi) Ry(pi - theta) = Rz(phi) Ry(theta) Rx(pi),
with no extra (-1)^(j_c - lambda_c) vertex phase. External Wigner rotations map
all chains to rotation-free boosts from the common top rest frame.
"""
import string

import numpy as onp

try:
    from . import _backend as _B
    from . import omega as RT
    from . import spin as SP
except ImportError:
    import _backend as _B
    import runtime as RT
    import spin as SP

xp = _B.xp


def _order(chain, name=None):
    name = name or chain["top"]
    out = [name]
    for d in chain["nodes"][name].get("daughters", []):
        out += _order(chain, d)
    return out


def external_axes(chain):
    """Cache axes: mother spin, then spinful leaves in input momentum order."""
    nodes = chain["nodes"]
    finals = chain.get("finals") or sorted(chain["index"], key=chain["index"].get)
    names = [chain["top"]] + [n for n in finals if nodes[n]["J"] > 0]
    return [{"particle": n, "J": nodes[n]["J"], "slots": SP.slots(nodes[n]["J"])}
            for n in names]


def metadata(chain, add_covariant_term=False):
    axes = external_axes(chain)
    return {"formalism": "jacob_wick", "spin_basis": "canonical_top_rest",
            "axes": axes, "component_shape": [len(a["slots"]) for a in axes],
            "cache_axes": ["wave", "event"] + [a["particle"] for a in axes],
            "flattened": False, "initial_density": "unpolarized",
            "add_covariant_term": add_covariant_term}


def validate_covariant_chain(chain):
    """Chung Eq.52 is implemented for integer-spin LS vertices only."""
    for name, node in chain["nodes"].items():
        if node["J"] % 1:
            raise ValueError("add_covariant_term requires integer spins; %s has J=%g" %
                             (name, node["J"]))
    for name, node in chain["nodes"].items():
        if node.get("daughters") and ("helicity_couplings" in node or node.get("decay_model")):
            raise ValueError("add_covariant_term requires LS vertices; %s has fixed helicity couplings" % name)


def frames(mom, chain):
    """Return local vertex SU(2) rotations and lifted particle rest frames.

    All momenta are expressed in the top rest frame first. An external frame
    is compared with its direct canonical boost in that same frame; sequential
    boosts are retained, including their Wigner rotations and SU(2) signs.
    Spinful particles must be massive. Scalar massless leaves need no frame.
    """
    nodes, top = chain["nodes"], chain["top"]
    order = _order(chain)
    total = RT._node_momentum(mom, chain, top)
    momenta = {n: RT.rest_vector(total, RT._node_momentum(mom, chain, n)) for n in order}
    lifted = {top: xp.broadcast_to(xp.eye(2, dtype=xp.complex128), (mom.shape[0], 2, 2))}
    rotations = {}
    # Second daughter orientation: Rz(phi - pi) Ry(pi - theta) = Rz(phi) Ry(theta) Rx(pi),
    # matching tf-pwa's cal_helicity_angle SU(2) convention (no vertex (-1)^(j_c-lam_c) phase).
    flip = xp.asarray([[0., -1j], [-1j, 0.]], dtype=xp.complex128)
    for n in order:
        ds = nodes[n].get("daughters")
        if not ds:
            continue
        pb = SP.transform(SP.inverse(lifted[n]), momenta[ds[0]])
        phi = xp.arctan2(pb[:, 2], pb[:, 1])
        theta = xp.arctan2(xp.sqrt(pb[:, 1] ** 2 + pb[:, 2] ** 2), pb[:, 3])
        rot = SP.rotation(phi, theta)
        rotations[n] = rot
        for i, d in enumerate(ds):
            if not nodes[d].get("daughters") and nodes[d]["J"] == 0:
                continue
            local = SP.transform(SP.inverse(lifted[n]), momenta[d])
            # Express the momentum in the daughter's helicity axes. Its boost
            # is along +z in those axes, so the symmetric lift has no rotation.
            orient = rot if i == 0 else rot @ flip
            longitudinal = SP.transform(SP.adjoint(orient), local)
            lifted[d] = lifted[n] @ orient @ SP.canonical_boost(longitudinal)
    return rotations, lifted, momenta


def barrier(l, q2, radius=3.0, q02=None, norm=True):
    """Blatt–Weisskopf orbital barrier factor matching tf-pwa ``Bprime_q2``.

    With ``q02`` provided and ``norm=True`` (default, matching tf-pwa
    ``barrier_factor_norm=True`` and PRL 131.031901 Eq. (9)):
        (q / q0)^l * sqrt(P_l(q0^2 d^2) / P_l(q^2 d^2)).
    With ``q02`` provided and ``norm=False`` (tf-pwa ``barrier_factor_norm=False``):
        q^l * sqrt(P_l(q0^2 d^2) / P_l(q^2 d^2)).
    With ``q02=None``:
        q^l / sqrt(P_l(q^2 d^2)).
    """
    q2 = xp.maximum(q2, 0.)
    if l == 0:
        return xp.ones_like(q2)

    def poly(z):
        out = xp.zeros_like(z)
        for c in RT._bprime_coeff(l):
            out = out * z + c
        return out

    den = poly(q2 * radius ** 2)
    if q02 is None:
        return q2 ** (l / 2) / xp.sqrt(den)
    if q02 == 0:
        raise ValueError("barrier reference momentum squared q02 must be nonzero for l > 0")
    num = poly(q02 * radius ** 2)
    ratio = num / den
    bp = xp.sqrt(xp.where(ratio > 0, ratio, 1.0))
    if norm:
        return (q2 / abs(q02)) ** (l / 2) * bp
    return q2 ** (l / 2) * bp


def helicity_couplings(node, jb, jc):
    """Fixed helicity matrix, including a tf-pwa-normalized hyperon decay analyser.

    ``phi`` is in radians. For ``decay_model='hyperon'``, H(+1/2) = 1 and
    H(-1/2) = sqrt((1 - alpha)/(1 + alpha)) * exp(-i phi), matching tf-pwa.
    """
    if node.get("decay_model") == "hyperon":
        a, phi = float(node["alpha"]), float(node.get("phi", 0.))
        if a <= -1.0 or a > 1.0:
            raise ValueError("hyperon alpha must be in (-1, 1] for H(+1/2)=1 normalization")
        return xp.stack((xp.sqrt((1.0 - a) / (1.0 + a)) * xp.exp(-1j * phi),
                         xp.asarray(1.0 + 0j))).reshape(2, 1)
    b, c = SP.slots(jb), SP.slots(jc)
    h = onp.zeros((len(b), len(c)), dtype=onp.complex128)
    for r in node["helicity_couplings"]:
        h[b.index(r["lambda_b"]), c.index(r["lambda_c"])] = complex(*r["value"])
    return xp.asarray(h)


def _nominal_q02(chain, name, b, c):
    """Nominal breakup momentum squared from particle masses (tf-pwa Getp2)."""
    m0 = float(chain["nodes"][name]["mass"])
    m1 = float(chain["nodes"][b]["mass"])
    m2 = float(chain["nodes"][c]["mass"])
    return (m0 - m1 - m2) * (m0 + m1 + m2) * (m0 - m1 + m2) * (m0 + m1 - m2) / (4.0 * m0 * m0)


def node_amplitude(mom, chain, name, rotation, ls_list=(), g=None, add_covariant_term=False):
    node = chain["nodes"][name]
    b, c = node["daughters"]
    jb, jc, ja = (chain["nodes"][n]["J"] for n in (b, c, name))
    if add_covariant_term:
        validate_covariant_chain({"nodes": {n: chain["nodes"][n] for n in (name, b, c)}})
    la, lb, lc = SP.slots(ja), SP.slots(jb), SP.slots(jc)
    d = SP.representation(rotation, ja).conj()
    delta = onp.asarray([x - y for x in lb for y in lc])
    columns = onp.rint(delta + ja).astype(int)
    valid = (onp.abs(delta) <= ja) & (onp.abs(columns - delta - ja) < 1e-9)
    picked = xp.take(d, onp.clip(columns, 0, len(la) - 1), axis=-1)
    picked = xp.where(valid, picked, 0).reshape(mom.shape[0], len(la), len(lb), len(lc))
    if "helicity_couplings" in node or node.get("decay_model"):
        if g is not None:
            raise ValueError("fixed helicity vertex %s does not accept LS couplings" % name)
        h = helicity_couplings(node, jb, jc)[None, :, :]
    else:
        if not ls_list:
            raise ValueError("missing LS or helicity couplings for vertex %s" % name)
        cg = RT.cg_matrix(ls_list, ja, jb, jc, lb, lc)
        pa, pb, pc = (RT._node_momentum(mom, chain, n) for n in (name, b, c))
        q2 = RT.q2_relative(pa, pb, pc)
        if "barrier_q0" in node:
            q02 = float(node["barrier_q0"]) ** 2
        elif node.get("barrier_no_q0", False):
            q02 = None
        else:
            q02 = _nominal_q02(chain, name, b, c)
        norm = bool(node.get("barrier_factor_norm", True))
        k = xp.stack([barrier(l, q2, node.get("barrier_radius", 3.0), q02, norm=norm)
                      if node.get("barrier", True) else xp.ones_like(q2)
                      for l, _s in ls_list])
        if add_covariant_term:
            # W^n belongs to each LS term and must precede their coherent sum.
            exponents = xp.asarray([int(jb+jc+l-ja) % 2 for l, _s in ls_list])
            k = k * RT.mass(pa)[None, :] ** exponents[:, None]
        g = xp.ones(len(ls_list), dtype=xp.complex128) if g is None else xp.asarray(g)
        if g.shape != (len(ls_list),):
            raise ValueError("LS coupling count differs at vertex %s" % name)
        h = _B.einsum("l,le,lbc->ebc", g, k, xp.asarray(cg))
        if add_covariant_term:
            fb = RT.covariant_hel_term(int(jb), lb, RT.gamma_of(pb, q2))
            fc = RT.covariant_hel_term(int(jc), lc, RT.gamma_of(pc, q2))
            picked = picked * fb[:, None, :, None] * fc[:, None, None, :]
    return picked * h[:, None, :, :]


def chain_amplitude(mom, chain, ls_map, g_map=None, align=True, add_covariant_term=False):
    """Keep mother and all spinful leaves open; sum only internal spins.

    Output axes follow ``external_axes``. ``align=False`` exposes local
    helicity components for diagnostics; only aligned results from different
    trees may be added. The default aligns every external spin coherently.
    add_covariant_term enables both Chung boost factors and per-LS W^n at
    every vertex; this optional prescription requires integer-spin LS vertices.
    """
    nodes, order = chain["nodes"], _order(chain)
    if add_covariant_term:
        validate_covariant_chain(chain)
    letters = iter(string.ascii_lowercase + string.ascii_uppercase)
    batch = next(letters)
    labels = {n: next(letters) for n in order}
    rotations, lifted, momenta = frames(mom, chain)
    subs, ops = [], []
    for n in order:
        ds = nodes[n].get("daughters")
        if ds:
            subs.append(batch + labels[n] + labels[ds[0]] + labels[ds[1]])
            ops.append(node_amplitude(mom, chain, n, rotations[n], ls_map.get(n, []),
                                      (g_map or {}).get(n), add_covariant_term=add_covariant_term))
    out = batch + labels[chain["top"]]
    for axis in external_axes(chain)[1:]:
        n = axis["particle"]
        label = labels[n]
        if align:
            canonical = next(letters)
            w = SP.inverse(SP.canonical_boost(momenta[n])) @ lifted[n]
            subs.append(batch + canonical + label)
            ops.append(SP.representation(w, nodes[n]["J"]))
            label = canonical
        out += label
    return _B.einsum(",".join(subs) + "->" + out, *ops)


def intensity(amplitude, component_shape=None, density=None):
    """Trace final spins after coherent summation; average an unpolarized mother.

    Input is (N, n_mother, *final_spins), or (N,k) with component_shape from
    metadata. An optional mother density matrix has trace one and replaces
    the unpolarized average. It is expressed in the common top-rest basis.
    """
    a = xp.asarray(amplitude)
    if component_shape is not None:
        a = a.reshape((a.shape[0],) + tuple(component_shape))
    a = a.reshape(a.shape[0], a.shape[1], -1)
    if density is None:
        return xp.sum(a.real ** 2 + a.imag ** 2, axis=(1, 2)) / a.shape[1]
    return _B.einsum("eif,ij,ejf->e", a, xp.asarray(density), a.conj()).real
