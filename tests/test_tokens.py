import pytest

from videoanalyser.config import SchedulerConfig, TokenModel
from videoanalyser.tokens import estimate_visual_tokens, max_frames_in_budget, request_cost, tokens_per_frame


@pytest.mark.parametrize("side,tokens,frames", [(448, 1024, 4), (224, 256, 16), (112, 64, 64)])
def test_study_table(side, tokens, frames):
    assert estimate_visual_tokens(side, side, 14) == tokens
    assert max_frames_in_budget(4096, side, side, 14) == frames


def test_partial_patches_round_up_and_merge():
    assert estimate_visual_tokens(126, 224, 14) == 9 * 16
    assert estimate_visual_tokens(130, 224, 14) == 10 * 16
    assert estimate_visual_tokens(224, 224, 14, merge=2) == 64


def test_override_and_cost():
    assert tokens_per_frame(224, 224, TokenModel(tokens_per_frame_override=99)) == 99
    s = SchedulerConfig(prompt_tokens_estimate=20, max_output_tokens=8)
    assert request_cost(3, 100, s) == 328


def test_invalid():
    with pytest.raises(ValueError):
        estimate_visual_tokens(0, 10)
