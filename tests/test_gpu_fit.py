import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("gpu_fit", Path(__file__).parents[1] / "scripts" / "ops" / "gpu_fit.py")
gpu_fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpu_fit)


def test_fit_offloads_only_what_does_not_fit():
    # 19.2 GiB free, 3.5 headroom -> 15.7 budget; 15.3 + 2 + 4 = 21.3 needed -> offload 6 (rounded up)
    util, off = gpu_fit.fit(19.2, 47.26, weights=15.3, overhead=2.0, min_kv=4.0, headroom=3.5, max_offload=24)
    assert off == 6 and abs(util - 15.7 / 47.26) < 1e-3
    util, off = gpu_fit.fit(40.0, 47.26, weights=8.0, overhead=2.5, min_kv=4.0, headroom=3.5, max_offload=24)
    assert off == 0 and util * 47.26 <= 40.0 - 3.5 + 1e-6


def test_fit_refuses_when_offload_too_large_or_no_room():
    assert gpu_fit.fit(10.0, 47.26, weights=28.8, overhead=3.0, min_kv=2.0, headroom=3.5, max_offload=24) is None
    assert gpu_fit.fit(6.0, 47.26, weights=1.0, overhead=2.0, min_kv=2.0, headroom=3.5, max_offload=24) is None
