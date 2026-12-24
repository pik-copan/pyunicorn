# This file is part of pyunicorn.
# Copyright (C) 2008--2026 Jonathan F. Donges and pyunicorn authors
# URL: <https://www.pik-potsdam.de/members/donges/software-2/software>
# License: BSD (3-clause)
#
# Please acknowledge and cite the use of this software and its authors
# when results are used in publications or published elsewhere.
#
# You can use the following reference:
# J.F. Donges, J. Heitzig, B. Beronov, M. Wiedermann, J. Runge, Q.-Y. Feng,
# L. Tupikina, V. Stolbova, R.V. Donner, N. Marwan, H.A. Dijkstra,
# and J. Kurths, "Unified functional network and nonlinear time series analysis
# for complex systems science: The pyunicorn package"
"""
Tests for the HavlinClimateNetwork class.
"""
import numpy as np
import pytest

from pyunicorn.climate import ClimateData, HavlinClimateNetwork
from pyunicorn.core import GeoGrid


def delayed_data(delay, n_time=256):
    """
    White noise at node 0, which arrives at node 1 after `delay` time steps.
    """
    rng = np.random.default_rng(0)
    noise = rng.normal(size=n_time + 40)
    observable = np.stack([noise[20:20 + n_time],
                           noise[20 - delay:20 - delay + n_time],
                           rng.normal(size=n_time)], axis=1)
    grid = GeoGrid(time_seq=np.arange(n_time), lat_seq=np.array([0, 10, 20]),
                   lon_seq=np.array([0, 10, 20]), silence_level=2)
    return ClimateData(observable=observable, grid=grid, time_cycle=1,
                       silence_level=2)


@pytest.mark.parametrize("delay", [-5, -2, -1, 0, 1, 2, 5])
def test_correlation_lag(delay):
    net = HavlinClimateNetwork(delayed_data(delay), max_delay=5,
                               threshold=1, silence_level=2)
    assert net.correlation_lag()[0, 1] == delay
    assert net.correlation_lag()[1, 0] == -delay


def test_data_unchanged():
    data = delayed_data(2)
    anomaly = data.anomaly().copy()
    net = HavlinClimateNetwork(data, max_delay=5, threshold=1,
                               silence_level=2)
    strength = net.correlation_strength().copy()
    assert np.array_equal(data.anomaly(), anomaly)

    net.set_max_delay(5)
    assert np.allclose(net.correlation_strength(), strength)
