import pytest
from unisupermimic_parkour.perception import build_depth_backend


def test_unilab_backend_does_not_silently_fallback():
    with pytest.raises(RuntimeError, match="refusing to fall back"):
        build_depth_backend("unilab", analytic=object())
