#!/usr/bin/env pytest
"""Tests for the 2D response map helpers in wirecell.sigproc.response.plots."""

import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")

from wirecell import units
from wirecell.sigproc.response import plots
from wirecell.sigproc.response.schema import (
    FieldResponse, PlaneResponse, PathResponse)


PERIOD = 100*units.ns
NT = 200


def make_fr():
    '''A tiny FR: paths at -1, -0.5 and 0 (on wire) pitch for plane 0,
    each with a distinct one-sample current so rows can be identified.'''
    pitch = 5*units.mm
    paths = list()
    for ind, frac in enumerate((-1.0, -0.5, 0.0)):
        cur = np.zeros(NT)
        cur[10+ind] = ind + 1.0
        paths.append(PathResponse(current=cur, pitchpos=frac*pitch))
    planes = [PlaneResponse(paths=paths, planeid=0, location=0, pitch=pitch)]
    return FieldResponse(planes=planes, axis=np.array([1.0, 0, 0]),
                         origin=10*units.cm, tstart=0, period=PERIOD,
                         speed=1.6*units.mm/units.us)


def test_plane_map_reflects_without_duplicates():
    fr = make_fr()
    pitches, cur = plots.plane_map(fr, 0, reflect=True)
    assert np.allclose(pitches/units.mm, [-5, -2.5, 0, 2.5, 5])
    # Reflected rows copy the path at -p.
    assert np.array_equal(cur[4], cur[0])
    assert np.array_equal(cur[3], cur[1])
    assert cur.shape == (5, NT)


def test_plane_map_no_reflect():
    pitches, cur = plots.plane_map(make_fr(), 0, reflect=False)
    assert np.allclose(pitches/units.mm, [-5, -2.5, 0])


def test_find_plane_missing():
    with pytest.raises(KeyError):
        plots.find_plane(make_fr(), 7)


@pytest.mark.parametrize("gain", [7.8, 14.0])
@pytest.mark.parametrize("shaping", [1.0, 2.0])
def test_convolve_electronics_peak_gain(gain, shaping):
    '''1 fC delivered in one tick must peak at the requested gain.'''
    period = 10*units.ns        # fine sampling to resolve the peak
    cur = np.zeros((1, 400))
    cur[0, 5] = 1*units.fC / period
    volts = plots.convolve_electronics(cur, period, gain*units.mV/units.fC,
                                       shaping*units.us)
    assert volts.shape[1] > cur.shape[1]
    # electronics() peak-gain calibration constants are good to ~0.3%.
    assert volts.max()/units.mV == pytest.approx(gain, rel=1e-2)


def test_convolve_electronics_linear_in_gain():
    cur = np.random.default_rng(1).normal(size=(3, NT))
    v1 = plots.convolve_electronics(cur, PERIOD, 7*units.mV/units.fC)
    v2 = plots.convolve_electronics(cur, PERIOD, 14*units.mV/units.fC)
    assert np.allclose(2*v1, v2)


def test_signed_log():
    out = plots.signed_log(np.array([-1e3, -1e-6, 0, 1e-6, 10.0]), eps=1e-3)
    assert np.allclose(out, [-6, 0, 0, 0, 4])


def test_bin_edges_nonuniform():
    edges = plots.bin_edges([0.0, 1.0, 3.0])
    assert np.allclose(edges, [-0.5, 0.5, 2.0, 4.0])


@pytest.mark.parametrize("scale", ["signedlog", "symlog", "linear"])
@pytest.mark.parametrize("elec", [True, False])
def test_plot_planes_2d_runs(scale, elec):
    fig = plots.plot_planes_2d(make_fr(), planeids=[0], scale=scale,
                               elec=elec, negate=True, pitch_unit="pitch",
                               title="{plane} {planeid} {gain:.1f} {shaping:g}",
                               suptitle="g={gain:.0f}",
                               trange=(0, 10*units.us), prange=(-1, 1))
    ax = fig.axes[0]
    assert ax.get_title() == "U 0 14.0 2"
    assert ax.get_xlim() == (0, 10)


def test_plot_planes_2d_zlabel():
    fr = make_fr()
    # default signedlog label reports eps = vmax*10^-decades in zunit
    fig = plots.plot_planes_2d(fr, planeids=[0], elec=False, vmax=2.0, decades=3)
    assert fig.axes[1].get_ylabel() == "sign(x) log10(|x|/0.002 pA)"
    fig = plots.plot_planes_2d(fr, planeids=[0], elec=False, vmax=2.0, decades=3,
                               zlabel="Current ({zunit}), eps={eps:g}, max={vmax:g}")
    assert fig.axes[1].get_ylabel() == "Current (pA), eps=0.002, max=2"
