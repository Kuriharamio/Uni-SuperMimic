import pytest

from unisupermimic_g1.visual.perception import build_depth_backend


def test_unilab_backend_does_not_silently_fallback():
    with pytest.raises(RuntimeError, match="refusing to fall back"):
        build_depth_backend("unilab", analytic=object())
