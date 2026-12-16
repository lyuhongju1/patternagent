

def test_pairs_screen_keeps_untestable_pair():
    import numpy as np
    import pandas as pd
    from patternagent.core.dependence import pairs_screen
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    b = np.full(200, np.nan)
    b[:10] = rng.normal(size=10)
    res = pairs_screen(pd.DataFrame({"a": a, "b": b, "c": rng.normal(size=200)}), n=19)
    bad = [r for r in res if "untestable" in r.extra]
    assert len(res) == 6 and bad and all(r.p == 1.0 for r in bad)
