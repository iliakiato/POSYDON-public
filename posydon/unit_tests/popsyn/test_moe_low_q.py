"""Regression and distribution checks for the opt-in Moe joint extension."""

import ast
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid, quad

from posydon.binary_evol.flow_chart import initial_eccentricity_flow_chart
from posydon.popsyn import independent_sample
from posydon.popsyn.Moes_distributions import Moe_17_PsandQs
from posydon.popsyn.io import (
    binarypop_kwargs_from_ini, parse_inifile, simprop_kwargs_from_ini,
)


GRID = dict(n_M1=5, n_logP=60, n_q=91, n_e=40)


@pytest.fixture(scope='module')
def reference():
    return Moe_17_PsandQs(**GRID)


@pytest.fixture(scope='module')
def extended():
    return Moe_17_PsandQs(**GRID, moe_q_min=0.001)


def test_legacy_seed_regression():
    """Golden draws from upstream 89675fd3, q_min=.1, original occurrence."""
    model = Moe_17_PsandQs(n_M1=5, n_logP=10, n_q=10, n_e=20,
                          RNG=np.random.default_rng(42))
    m2, period, ecc, _ = model(np.full(5, 10.), all_binaries=False)
    np.testing.assert_allclose(m2, [np.nan, np.nan, 9.23048218,
                                   4.59864866, 2.43771421], rtol=1e-8)
    np.testing.assert_allclose(period, [np.nan, np.nan, 7.86577808,
                                      14.0726406, 27421.3261], rtol=1e-8)
    np.testing.assert_allclose(ecc, [np.nan, np.nan, .58806768,
                                   .28993961, .77200144], rtol=1e-8)


def test_original_upper_q_prescription_retained(reference, extended):
    """The original slopes and twins remain, with consistent integration."""
    np.testing.assert_array_equal(extended.gamma_small, reference.gamma_small)
    np.testing.assert_array_equal(extended.gamma_large, reference.gamma_large)
    np.testing.assert_array_equal(extended.twin_fraction, reference.twin_fraction)
    cut = np.searchsorted(extended.qv, 0.1)
    for i, j in [(0, 0), (2, 20), (4, 0), (4, 40)]:
        gs, gl = reference.gamma_small[j, i], reference.gamma_large[j, i]
        twin = reference.twin_fraction[j, i]
        high_norm = quad(lambda q: q**gl, .3, 1.)[0]

        def density(q):
            if q < .3:
                return (1-twin)*.3**gl/high_norm*(q/.3)**gs
            return (1-twin)*q**gl/high_norm + (twin/.05 if q >= .95 else 0)

        total = quad(density, .1, 1., points=[.3, .95])[0]
        cdf = extended.cumqdist[:, j, i]
        lower = cdf[cut]
        for q in [.15, .3, .6, .95, 1.]:
            points = [p for p in [.3, .95] if .1 < p < q]
            expected = quad(density, .1, q, points=points)[0]/total
            actual = (np.interp(q, extended.qv, cdf)-lower)/(1-lower)
            assert actual == pytest.approx(expected, abs=1e-11)


def test_tail_integrals_and_slopes(reference, extended):
    """Compare several M/P nodes with independent quadrature of the tail."""
    cut = np.searchsorted(extended.qv, .1)
    for i in [0, 2, 4]:
        for j in [0, 20, 40, 59]:
            gamma = reference.gamma_small[j, i]
            amplitude = extended.q_density_at_0p1[j, i]
            tail = quad(lambda q: amplitude*(q/.1)**gamma, .001, .1)[0]
            expected = tail/(tail+extended.q_integral_reference[j, i])
            assert extended.cumqdist[cut, j, i] == pytest.approx(expected, rel=1e-10)
            # Integrated probabilities in two disjoint low-q intervals
            # must have the ratio implied by this same local slope.
            cdf = extended.cumqdist[:, j, i]
            measured = ((np.interp(.01, extended.qv, cdf)
                         - np.interp(.003, extended.qv, cdf))
                        / (np.interp(.05, extended.qv, cdf)
                           - np.interp(.02, extended.qv, cdf)))
            expected_ratio = (quad(lambda q: q**gamma, .003, .01)[0]
                              / quad(lambda q: q**gamma, .02, .05)[0])
            assert measured == pytest.approx(expected_ratio, rel=.002)


def test_logarithmic_integral_limit():
    """The gamma=-1 case occurs at logP=4.6 for massive primaries."""
    model = Moe_17_PsandQs(n_M1=3, n_logP=5, n_q=91, n_e=40,
                          orbital_period_min=10**4.6,
                          orbital_period_max=10**6.6, moe_q_min=.001)
    i, j = 2, 0
    assert model.gamma_small[j, i] == pytest.approx(-1.)
    tail = model.q_density_at_0p1[j, i]*.1*np.log(100.)
    expected = tail/(tail+model.q_integral_reference[j, i])
    cut = np.searchsorted(model.qv, .1)
    assert model.cumqdist[cut, j, i] == pytest.approx(expected)


def test_joint_period_distribution_changes(reference, extended):
    """The low-q tail changes periods before global normalization."""
    i = 4
    actual = extended.cumPbindist[:, i]/extended.cumPbindist[-1, i]
    expected = cumulative_trapezoid(extended.flogP_sq[:, i]
                                    * extended.probbin[:, i],
                                    extended.logPv, initial=0)
    expected /= expected[-1]
    np.testing.assert_allclose(actual, expected)
    # More wide low-q systems means a lower cumulative probability at 1e4 d.
    old = reference.cumPbindist[:, i]/reference.cumPbindist[-1, i]
    assert np.interp(4., extended.logPv, actual) < np.interp(4., reference.logPv, old)
    assert np.all(np.diff(extended.cumqdist, axis=0) >= -1e-14)
    assert np.allclose(extended.cumqdist[0], 0)
    assert np.allclose(extended.cumqdist[-1], 1)


def test_secondary_bounds_condition_periods(extended):
    """Compare draws with independently truncated period and q CDFs."""
    extended.RNG = np.random.default_rng(810)
    # Use explicit mass bounds that cut both ends, at M1=40.
    extended.secondary_mass_min = 1.2
    extended.secondary_mass_max = 12.
    try:
        n = 16000
        m2, period, _, _ = extended(np.full(n, 40.), all_binaries=True)
        assert np.all((m2 >= 1.2-1e-12) & (m2 <= 12.+1e-12))
        i = 4
        cdf_low = np.array([np.interp(.03, extended.qv, cdf)
                            for cdf in extended.cumqdist[:, :, i].T])
        cdf_high = np.array([np.interp(.3, extended.qv, cdf)
                             for cdf in extended.cumqdist[:, :, i].T])
        weights = (extended.flogP_sq[:, i]*extended.probbin[:, i]
                   * (cdf_high-cdf_low))
        expected = cumulative_trapezoid(weights, extended.logPv, initial=0)
        expected /= expected[-1]
        for logP in [2., 3., 4., 5.]:
            observed = np.mean(np.log10(period) <= logP)
            assert observed == pytest.approx(np.interp(logP, extended.logPv,
                                                       expected), abs=.015)
        # The binaries below q=.1 must survive into the draw, too.
        assert np.any(m2/40. < .1)
    finally:
        extended.secondary_mass_min = None
        extended.secondary_mass_max = None


def test_all_binary_period_sampling_has_no_endpoint_pileup():
    """Regression: all_binaries=True must normalize the period CDF."""
    model = Moe_17_PsandQs(**GRID, RNG=np.random.default_rng(7))
    _, period, _, _ = model(np.full(2000, 1.), all_binaries=True)
    assert np.count_nonzero(period == 10**model.logPv[-1]) == 0


@pytest.mark.parametrize('qmin', [0., -.01, .11, np.nan, np.inf])
def test_invalid_lower_q(qmin):
    with pytest.raises(ValueError, match='moe_q_min'):
        Moe_17_PsandQs(**GRID, moe_q_min=qmin)


def test_empty_secondary_range(extended):
    with pytest.raises(ValueError, match='No allowed secondary'):
        extended(np.array([.04]), M_min=.08)


def test_no_inner_binary_support_is_explicit():
    """A wide-only interval can have zero support under upstream probbin."""
    with np.errstate(invalid='raise', divide='raise'):
        model = Moe_17_PsandQs(n_M1=3, n_logP=8, n_q=20, n_e=40,
                              orbital_period_min=1e6,
                              orbital_period_max=1e8, moe_q_min=.001)
    assert np.all(model.cumPbindist[:, -1] == 0)
    with pytest.raises(ValueError, match='Zero joint probability'):
        model(np.array([40.]), all_binaries=True)


def test_cached_sampler_settings_and_rng(monkeypatch):
    monkeypatch.setattr(independent_sample, '_gen_Moe_17_PsandQs', None)
    kwargs = dict(n_M1=3, n_logP=20, n_q=91, n_e=40,
                  primary_mass_min=12., primary_mass_max=40.,
                  secondary_mass_min=.5, secondary_mass_max=40.,
                  secondary_mass_scheme='Moe+17-PsandQs',
                  eccentricity_scheme='Moe+17-PsandQs',
                  moe_q_min=.001, moe_all_binaries=True,
                  number_of_binaries=100)
    first = independent_sample.generate_independent_samples(
        **kwargs, RNG=np.random.default_rng(92))
    cached = independent_sample._gen_Moe_17_PsandQs
    second = independent_sample.generate_independent_samples(
        **kwargs, RNG=np.random.default_rng(92))
    assert cached is independent_sample._gen_Moe_17_PsandQs
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    kwargs['moe_q_min'] = .05
    independent_sample.generate_independent_samples(
        **kwargs, RNG=np.random.default_rng(92))
    assert cached is not independent_sample._gen_Moe_17_PsandQs
    assert np.all(first[3] >= .5)
    assert np.all(np.isfinite(first[0]))
    # Keep the deliberately coarse eccentricity test grid away from the
    # upstream turnover's unresolved interval immediately above P=2 days.
    kwargs['orbital_period_min'] = 10.
    kwargs['orbital_period_max'] = 100.
    constrained = independent_sample.generate_independent_samples(
        **kwargs, RNG=np.random.default_rng(92))
    assert np.all(constrained[0] <= 100.)


def test_ini_overlay_and_detached_flow():
    folder = Path(__file__).resolve().parents[2]/'popsyn'
    paths = [str(folder/'population_params_default.ini'),
             str(folder/'population_params_moe_low_q.ini')]
    options = binarypop_kwargs_from_ini(paths)
    assert options['moe_q_min'] == .001
    assert options['moe_all_binaries'] is True
    assert options['secondary_mass_min'] == .5  # inherited, not overwritten
    parser = parse_inifile(paths)
    assert ast.literal_eval(parser['flow']['import'])[1] == 'initial_eccentricity_flow_chart'
    assert ast.literal_eval(parser['step_HMS_HMS_RLO']['import'])[1] == 'HMS_HMS_RLO_step'
    flow = initial_eccentricity_flow_chart()
    h = 'H-rich_Core_H_burning'
    assert flow[(h, h, 'detached', 'ZAMS')] == 'step_detached'
    assert flow[(h, h, 'RLO1', 'oRLO1')] == 'step_HMS_HMS_RLO'
    assert flow[(h, h, 'RLO2', 'oRLO2')] == 'step_HMS_HMS_RLO'
    step = simprop_kwargs_from_ini(paths, only='step_HMS_HMS_RLO')
    assert step['step_HMS_HMS_RLO'][0].__name__ == 'HMS_HMS_RLO_step'


def test_sampling_metadata_hdf_round_trip(tmp_path):
    """Use the production writer/reader so downstream parameters survive."""
    from posydon.popsyn.synthetic_population import PopulationIO
    model = PopulationIO()
    model.ini_params = {'moe_q_min': .001, 'moe_all_binaries': True}
    filename = str(tmp_path/'population_metadata.h5')
    model._save_ini_params(filename)
    restored = PopulationIO()
    restored._load_ini_params(filename)
    assert restored.ini_params['moe_q_min'] == .001
    assert bool(restored.ini_params['moe_all_binaries']) is True


def test_moe_normalization_fails_explicitly():
    from posydon.popsyn.norm_pop import get_mass_ratio_pdf
    with pytest.raises(NotImplementedError, match='correlated joint'):
        get_mass_ratio_pdf({'secondary_mass_scheme': 'Moe+17-PsandQs'})
