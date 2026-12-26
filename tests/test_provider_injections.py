import numpy as np
import pytest

from pyhough import inject, provider_injections as providers


@pytest.fixture
def context():
    return providers.InjContext(
        inject.Source(0.0, 0.0, 0.0, 0.0),
        np.ones(4),
        np.zeros(4),
        vs=np.array([[0.0, 0.0, 0.0], [1e-4, 0.0, 0.0]]),
    )


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("sinusoid", {"f0": 100.0, "h0": 1.0}),
        ("sinusoid_drift", {"f0": 100.0, "fdot": 0.02, "h0": 1.0}),
        ("cw", {"f0": 100.0, "fdot": 0.02, "alpha": 0.0, "delta": 0.0, "h0": 1.0}),
        ("power_law", {"f0": 100.0, "n": 11 / 3, "mc": 0.03, "h0": 1.0}),
        ("cbc", {"m1": 0.03, "m2": 0.03, "t_c": 1000.0, "h0": 1.0}),
    ],
)
def test_registry_metadata_and_bound_provider(context, name, kwargs):
    factory = providers.PROVIDER_REGISTRY[name]
    provider = factory(**kwargs)
    assert provider.provider_type == name
    for key, value in kwargs.items():
        assert provider.params[key] == value
    t = np.arange(0.0, 2.0, 0.25)
    bound = providers.Injection(provider, context)
    a, f = bound(t, 0)
    assert a.shape == f.shape == t.shape
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(f))
    a2, f2 = provider(t, 0, context)
    np.testing.assert_array_equal(a, a2)
    np.testing.assert_array_equal(f, f2)


def test_cw_uses_requested_sft_velocity(context):
    p = providers.Injection(providers.provider_cw(100.0, 0.0, 0.0, 0.0, 1.0), context)
    _, f0 = p(np.arange(3.0), 0)
    _, f1 = p(np.arange(3.0), 1)
    np.testing.assert_allclose(f1 / f0, 1.0001)


def test_missing_velocity_is_rejected(context):
    context.vs = None
    with pytest.raises(ValueError, match="ctx.vs"):
        providers.provider_cw(100.0, 0.0, 0.0, 0.0, 1.0)(np.arange(3.0), 0, context)


@pytest.mark.parametrize("kwargs", [{}, {"mc": 0.03, "k": 1e-9}])
def test_power_law_requires_exactly_one_k_or_mc(kwargs):
    with pytest.raises(ValueError, match="Exactly one"):
        providers.provider_power_law(100.0, 11 / 3, 1.0, **kwargs)


def test_cbc_absolute_vs_relative_time_are_equivalent(context):
    # A shift of both tt and tc must not change the signal.
    t = np.arange(8.0)
    p1 = providers.provider_cbc(0.03, 0.02, 100.0, 1.0)
    p2 = providers.provider_cbc(0.03, 0.02, 1_300_000_100.0, 1.0)
    np.testing.assert_allclose(
        p1(t, 0, context)[1], p2(t + 1_300_000_000.0, 0, context)[1]
    )
