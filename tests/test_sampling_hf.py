"""CPU oracle for the filtering law; no tokenizer, checkpoint or model class is needed."""

import pytest
import torch

from mega_decode.megakernel.sampling import probabilities

warpers = pytest.importorskip("transformers.generation.logits_process")


def transformers_probabilities(
    logits: torch.Tensor, temperature: float, k: int, p: float
) -> torch.Tensor:
    input_ids = torch.tensor([[0]], device="cpu")  # Warpers use only the scores.
    scores = warpers.TemperatureLogitsWarper(temperature)(input_ids, logits.unsqueeze(0))
    if k:
        scores = warpers.TopKLogitsWarper(k)(input_ids, scores)
    scores = warpers.TopPLogitsWarper(p)(input_ids, scores)
    return scores.softmax(-1).squeeze(0)


@pytest.mark.parametrize(
    "scores,temperature,k,p",
    [
        # Nucleus after temperature and k keeps two tokens. Moving either after p keeps three.
        pytest.param([0.0, 0.6, 0.3, 0.75, 0.15, 0.45], 0.4, 4, 0.65, id="filter-order"),
        pytest.param([1.0, 2.0, -9.0, 1.0, 1.0, 0.1], 0.7, 2, 1.0, id="all-kth-ties"),
        pytest.param([1.1, -1.2, 2.3, 0.02], 1.6, 0, 0.88, id="nucleus-without-k"),
    ],
)
def test_filtered_probabilities_match_transformers(scores, temperature, k, p):
    logits = torch.tensor(scores, device="cpu")
    expected = transformers_probabilities(logits, temperature, k, p)
    actual = probabilities(logits, temperature, k, p)
    torch.testing.assert_close(actual, expected, atol=0, rtol=2e-6)


@pytest.mark.parametrize("k", [0, 3], ids=["full-vocab", "kth-tie"])
def test_split_nucleus_tie_prefers_lower_ids(k):
    logits = torch.tensor([2.0, 3.0, 2.0, -1.0, 2.0, 1.0], device="cpu")
    expected = transformers_probabilities(logits, 1.0, k, 0.7)
    actual = probabilities(logits, 1.0, k, 0.7)

    # HF doesn't specify which equal logits survive a split nucleus tie. We keep the lowest
    # IDs (0 and 2, not 4). Compare the HF masses up to permutation *only within that tie*.
    assert actual.nonzero().flatten().tolist() == [0, 1, 2]
    ties = logits == 2.0
    torch.testing.assert_close(actual[~ties], expected[~ties], atol=0, rtol=2e-6)
    torch.testing.assert_close(
        actual[ties].sort().values, expected[ties].sort().values, atol=0, rtol=2e-6
    )
