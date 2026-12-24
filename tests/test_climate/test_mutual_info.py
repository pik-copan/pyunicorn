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
Tests for the MutualInfoClimateNetwork class.
"""
import numpy as np

from pyunicorn.climate import ClimateData, MutualInfoClimateNetwork


def create_network(data=None, **kwargs):
    return MutualInfoClimateNetwork(
        ClimateData.SmallTestData() if data is None else data,
        winter_only=False, silence_level=2, **kwargs)


def test_link_density():
    net = create_network(link_density=.5)
    threshold = net.threshold_from_link_density(.5)
    assert net.threshold() == threshold
    assert np.array_equal(net.adjacency,
                          create_network(threshold=threshold).adjacency)
    assert net.n_links > 0


def test_weighted_measures():
    net = create_network(threshold=0)
    weights = np.abs(net.similarity_measure())
    net.set_link_attribute("weight", weights)

    assert np.isclose(net.mutual_information_weighted_average_path_length(),
                      net.average_path_length("weight"))
    assert np.allclose(net.mutual_information_weighted_closeness(),
                       net.closeness("weight"))
    assert np.allclose(net.local_mutual_information_weighted_vulnerability(),
                       net.local_vulnerability("weight"))


def test_data_unchanged():
    data = ClimateData.SmallTestData()
    anomaly = data.anomaly().copy()
    create_network(data, threshold=.5)
    assert np.array_equal(data.anomaly(), anomaly)
