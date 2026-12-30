import pytest

from espnet3.systems.transducer.benchmark_search import searches


@pytest.mark.parametrize("duration_head,count", [(False, 6), (True, 3)])
def test_searches_fit_the_model_type(duration_head, count):
    """Beam searches are offered only to models without a duration head."""
    names = [name for name, _, _ in searches(duration_head, [1, 4], beam_size=2)]

    assert len(names) == count
    assert any("beam" in name for name in names) is not duration_head
