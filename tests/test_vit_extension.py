"""ViT extension checks that need only PyTorch (no timm, weights or data)."""
import pytest
import torch

from splitnet.analysis.compute_cost import vgg_costs, vit_costs, vit_param_total
from splitnet.models.vit import BUDGETS, EMBED_DIM, decode, encode, merge_to_budget, merge_tokens, payload_bytes, wire_roundtrip


def tokens(batch=2, seed=0):
    torch.manual_seed(seed)
    return torch.randn(batch, 197, EMBED_DIM)


def test_payload_bytes_match_original_run():
    assert [payload_bytes(k) for k in (196, 147, 98)] == [75_648, 56_832, 38_016]
    assert payload_bytes(49) == 19_200


@pytest.mark.parametrize("keep", BUDGETS)
def test_merge_shapes_and_cls_preserved(keep):
    x = tokens()
    out = merge_to_budget(x, keep)
    assert out.shape == (2, keep + 1, EMBED_DIM)
    torch.testing.assert_close(out[:, 0], x[:, 0])


def test_single_step_rungs_are_the_original_merger():
    x = tokens(seed=1)
    for keep in (196, 147, 98):
        torch.testing.assert_close(merge_to_budget(x, keep), merge_tokens(x, keep))


def test_49_is_two_identical_steps():
    x = tokens(seed=2)
    torch.testing.assert_close(merge_to_budget(x, 49), merge_tokens(merge_tokens(x, 98), 49))
    with pytest.raises(ValueError):
        merge_to_budget(x, 48)
    with pytest.raises(ValueError):
        merge_tokens(x, 49)  # one step cannot remove more than half


def test_wire_encoding_roundtrip_and_length_check():
    x = merge_to_budget(tokens(batch=1, seed=3), 98)
    body = encode(x)
    assert len(body) == payload_bytes(98)
    torch.testing.assert_close(decode(body, 99), wire_roundtrip(x))
    with pytest.raises(ValueError):
        decode(body[:-2], 99)


def test_vit_parameter_count_matches_timm_reference():
    # timm reports 5,717,416 parameters for deit_tiny_patch16_224 with its 1,000-class head.
    assert vit_param_total(classes=1000) == 5_717_416
    assert vit_param_total(classes=10) == 5_526_346


def test_cost_tables_are_consistent():
    vgg, total = vgg_costs()
    assert total == 28_149_514
    assert all(r["edge_params"] + r["cloud_params"] == total for r in vgg)
    assert [r["edge_macs_pct"] for r in vgg] == sorted(r["edge_macs_pct"] for r in vgg)
    vit = vit_costs()
    assert len({(r["edge_params"], r["edge_mmacs"]) for r in vit}) == 1  # edge cost does not depend on budget
    assert [r["cloud_mmacs"] for r in vit] == sorted((r["cloud_mmacs"] for r in vit), reverse=True)


def test_deit_lite_matches_timm_exactly():
    timm = pytest.importorskip("timm")
    from splitnet.models.deit_lite import DeiTTiny

    torch.manual_seed(0)
    reference = timm.create_model("deit_tiny_patch16_224.fb_in1k", pretrained=False, num_classes=0).eval()
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.normal_(0, 0.05)
    lite = DeiTTiny().eval()
    lite.load_state_dict(reference.state_dict(), strict=True)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        torch.testing.assert_close(lite(x), reference(x), rtol=0, atol=1e-6)
