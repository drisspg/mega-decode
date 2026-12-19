import pytest
import torch

from mega_decode.megakernel.history import Histories


def test_prefers_longest_saved_exact_prefix():
    histories = Histories(torch.device("cpu"))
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
    histories = Histories(torch.device("cpu"))
    view = torch.zeros(1)
    histories.budget = 2 * view.nbytes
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
def test_shared_solo_swap_reserves_incoming_bytes(capacity):
    histories = Histories(torch.device("cpu"))
    view = torch.tensor([1])
    histories.budget = capacity * view.nbytes
    histories.park([0], [view])
    histories.park([1], [view], shared=True)
    view.fill_(2)
    assert histories.resume([1, 3], lambda _: [view], current=[2]) == [1]
    assert view.item() == 1
    assert [h.ids for h in histories.saved] == [[1], [2]][:capacity]


def test_oversized_outgoing_turn_does_not_evict_a_smaller_history_on_swap():
    histories = Histories(torch.device("cpu"))
    cache = torch.tensor([1, 2])
    histories.budget = 3 * cache.element_size()
    histories.park([1], [cache[:1]])
    histories.park([2, 3], [cache], shared=True)
    cache.fill_(4)
    assert histories.resume([2, 3, 5], lambda n: [cache[:n]], [4, 4]) == [2, 3]
    assert histories.resume([1, 6], lambda n: [cache[:n]]) == [1]


def test_replacement_releases_its_old_storage_before_allocating(monkeypatch):
    histories = Histories(torch.device("cpu"))
    view = torch.tensor([7])
    histories.budget = 2 * view.nbytes
    histories.park([1], [view])
    histories.park([2], [view])
    clone = torch.Tensor.clone

    def limited(tensor):
        if len(histories.saved) == 2:
            raise torch.OutOfMemoryError
        return clone(tensor)

    monkeypatch.setattr(torch.Tensor, "clone", limited)
    view.fill_(9)
    histories.park([2], [view])
    view.zero_()
    assert histories.resume([2, 3], lambda _: [view]) == [2] and view.item() == 9
    assert histories.resume([1, 3], lambda _: [view]) == [1] and view.item() == 7


def test_park_retries_only_the_failed_plane_under_pressure(monkeypatch):
    histories = Histories(torch.device("cpu"))
    a, b = torch.tensor([7]), torch.tensor([8])
    histories.park([1], [a])
    histories.park([2], [b])
    clone = torch.Tensor.clone
    copies = []

    def limited(tensor):
        copies.append(tensor.item())
        if tensor is b and len(histories.saved) == 2:
            raise torch.OutOfMemoryError
        return clone(tensor)

    monkeypatch.setattr(torch.Tensor, "clone", limited)
    histories.park([3], [a, b])
    assert copies == [7, 8, 8]
    assert [h.ids for h in histories.saved] == [[3], [2]]
    a.zero_()
    b.zero_()
    assert histories.resume([3, 4], lambda _: [a, b]) == [3]
    assert (a.item(), b.item()) == (7, 8)
