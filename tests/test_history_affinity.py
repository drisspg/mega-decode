import pytest
import torch

from mega_decode.megakernel.history import Histories


def test_prefers_longest_saved_exact_prefix():
    histories = Histories(torch.device("cpu"), 4)
    view = torch.zeros(1)
    histories.park([1, 2, 3], [view], slot=2)
    histories.park([1, 2], [view], slot=1)

    assert histories.preferred_slot([1, 2, 3, 4], [0, 1, 2]) == 2
    assert histories.preferred_slot([1, 2, 9], [0, 1, 2]) == 1
    assert histories.preferred_slot([1, 2, 3], [0, 1, 2]) == 1
    assert histories.preferred_slot([1, 9], [0, 1, 2]) == 0
    assert histories.preferred_slot([1, 2, 3, 4], [0, 1]) == 0
    assert histories.preferred_slot([1, 2, 3, 4], [1]) == 1


def test_affinity_follows_snapshot_replacement_eviction_and_resume():
    histories = Histories(torch.device("cpu"), 2)
    view = torch.zeros(1)
    histories.park([1], [view], slot=2)
    histories.park([1], [view], slot=1)
    assert histories.preferred_slot([1, 2], [0, 1, 2]) == 1

    histories.park([3], [view], slot=2)
    histories.park([4], [view])
    assert histories.preferred_slot([1, 2], [0, 1, 2]) == 0
    assert histories.preferred_slot([4, 5], [0, 1, 2]) == 0

    assert histories.resume([3, 5], lambda _: [view]) == [3]
    assert histories.preferred_slot([3, 5], [0, 1, 2]) == 0


@pytest.mark.parametrize("capacity", [1, 2])
def test_shared_solo_swap_reserves_a_history_slot(capacity):
    histories = Histories(torch.device("cpu"), capacity)
    view = torch.tensor([1])
    histories.park([0], [view])
    histories.park([1], [view], shared=True)
    view.fill_(2)
    assert histories.resume([1, 3], lambda _: [view], current=[2]) == [1]
    assert view.item() == 1
    assert [h.ids for h in histories.saved] == [[1], [2]][:capacity]
