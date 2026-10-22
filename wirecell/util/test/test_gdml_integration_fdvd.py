"""Integration test: ``fdvd`` gdml-to-wires for DUNE FD vertical drift.

Exercises the ``WireReadoutCRUGeom`` convention reproduced by the ``fdvd``
config: one single-face anode per CRU, planes U/V/Z = ident 0/1/2, every wire
segment 0 with its own channel, channels numbered hierarchically (a dense
running counter over CRU -> plane -> wire) with CRUs ordered by center
Z-ascending then Y-ascending.

No exact-coordinate reference exists for the v7 geometry in this tree (the
``wire-cell-data`` VD json files are different geometry revisions), so the
structural assertions here encode the convention.  The wire-ordering
comparator is additionally validated against a genuine ``WireReadoutCRUGeom``
output file when present.

    GDML: ../dunecore/dunecore/Geometry/gdml/dunevd10kt_3view_30deg_v7_refactored_1x8x14.gdml
    REF:  ../wire-cell-data/dunevd10kt-1x8x14-3view-wires-v1.json.bz2  (ordering only)

Tests skip automatically when the inputs are absent.
"""

import pathlib
import numpy as np
import pytest

from wirecell.util.gdml import load_config, convert
from wirecell.util.wires import persist
from wirecell.util.wires.gdml import _vdfd_wire_order
from wirecell.util.wires.geom import WireGeom, PlaneGeom

pytestmark = pytest.mark.integration

_HERE = pathlib.Path(__file__).parent


def _find(*relparts):
    """Resolve an input file across the two supported checkout layouts.

    Supports both the sibling-checkout layout (``dunecore``/``wire-cell-data``
    beside ``wire-cell-python``) and the xerosere ``reference/`` layout.
    Returns the first existing candidate, else the sibling-layout path (so the
    skip message is informative).
    """
    candidates = [
        _HERE.parents[3] / pathlib.Path(*relparts),          # sibling checkout
        _HERE.parents[4] / "reference" / pathlib.Path(*relparts),  # xerosere reference/
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


_GDML = _find("dunecore", "dunecore", "Geometry", "gdml",
              "dunevd10kt_3view_30deg_v7_refactored_1x8x14.gdml")
_REF = _find("wire-cell-data", "dunevd10kt-1x8x14-3view-wires-v1.json.bz2")


@pytest.fixture(scope="module")
def store():
    if not _GDML.exists():
        pytest.skip(f"GDML not found: {_GDML}")
    return convert(_GDML, load_config("fdvd"))


def test_counts(store):
    # 1x8x14 workspace = 112 CRUs, one single-face anode each.
    assert len(store.anodes) == 112
    assert len(store.faces) == 112
    assert len(store.planes) == 336
    assert len(store.wires) == 96768


def test_one_face_per_anode(store):
    assert all(len(a.faces) == 1 for a in store.anodes)


def test_all_segment_zero(store):
    assert all(w.segment == 0 for w in store.wires)


def test_channels_dense_and_unique(store):
    chans = [w.channel for w in store.wires]
    # Hierarchical, no sharing: one channel per wire, dense 0..N-1.
    assert len(set(chans)) == len(chans) == 96768
    assert min(chans) == 0 and max(chans) == 96767


def test_plane_views_contiguous_per_cru(store):
    # Within a CRU the channels run U then V then Z, contiguously.
    face = store.faces[0]
    idents = {store.planes[pi].ident for pi in face.planes}
    assert idents == {0, 1, 2}
    ranges = {}
    for pi in face.planes:
        pl = store.planes[pi]
        ch = [store.wires[wi].channel for wi in pl.wires]
        ranges[pl.ident] = (min(ch), max(ch))
    # U ends where V begins; V ends where Z begins.
    assert ranges[0][1] + 1 == ranges[1][0]
    assert ranges[1][1] + 1 == ranges[2][0]


def _face_center(store, fi):
    P = store.points
    pts = []
    for pi in store.faces[fi].planes:
        for wi in store.planes[pi].wires:
            w = store.wires[wi]
            t, h = P[w.tail], P[w.head]
            pts.append([(t.x + h.x) / 2, (t.y + h.y) / 2, (t.z + h.z) / 2])
    return np.mean(pts, axis=0)


def test_cru_order_z_then_y(store):
    # Channel base must increase with (Z asc, then Y asc) CRU order.
    keyed = []
    for fi in range(len(store.faces)):
        mc = min(store.wires[wi].channel
                 for pi in store.faces[fi].planes
                 for wi in store.planes[pi].wires)
        c = _face_center(store, fi)
        keyed.append((round(c[2]), round(c[1]), mc))
    # Sorting by (Z, Y) must yield strictly increasing base channel.
    bases = [mc for _, _, mc in sorted(keyed)]
    assert bases == sorted(bases)
    assert len(set(bases)) == len(bases)


def test_wire_sort_matches_larsoft_reference():
    """_vdfd_wire_order reproduces a real WireReadoutCRUGeom output's idents."""
    if not _REF.exists():
        pytest.skip(f"reference ordering file not found: {_REF}")
    s = persist.load(str(_REF))
    P = s.points

    def vec(pi):
        return np.array([P[pi].x, P[pi].y, P[pi].z], float)

    for fi in range(0, len(s.faces), 7):          # sample across the detector
        for spi in s.faces[fi].planes:
            pl = s.planes[spi]
            gws = []
            for wi in pl.wires:
                w = s.wires[wi]
                gw = WireGeom(name=str(w.ident), tail=vec(w.tail), head=vec(w.head),
                              radius=0.0, plane_name=f"volTPCPlane{'UVZ'[pl.ident]}")
                gw._stored = w.ident
                gws.append(gw)
            ordered = _vdfd_wire_order(PlaneGeom(name=f"volTPCPlane{'UVZ'[pl.ident]}",
                                                 wires=gws))
            assert [g._stored for g in ordered] == list(range(len(gws))), \
                f"wire order mismatch in face {fi} plane ident {pl.ident}"
