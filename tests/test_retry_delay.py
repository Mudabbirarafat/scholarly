import httpx
import pytest

from scholarly.http import RateLimitedClient


@pytest.mark.parametrize("header", ["NaN", "Infinity", "-1", "invalid"])
def test_invalid_retry_after_uses_default_backoff(header):
    response = httpx.Response(429, headers={"Retry-After": header})

    assert RateLimitedClient._retry_after(response) is None


@pytest.mark.parametrize(("header", "delay"), [("0", 0.0), ("1.5", 1.5)])
def test_retry_after_preserves_valid_delays(header, delay):
    response = httpx.Response(429, headers={"Retry-After": header})

    assert RateLimitedClient._retry_after(response) == delay
