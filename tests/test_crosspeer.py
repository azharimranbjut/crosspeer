"""pytest entry point: python -m pytest -q tests  (the smoke test runs with: python -m crosspeer selftest)."""
from crosspeer import selftest


def test_kernel_identity():
    selftest.test_kernel_identity()


def test_permutation():
    selftest.test_permutation()


def test_expectation():
    selftest.test_expectation()


def test_metrics():
    selftest.test_metrics()


def test_tail_model():
    selftest.test_tail_model()


def test_stream_causality():
    selftest.test_stream_causality()
