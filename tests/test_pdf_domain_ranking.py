import numpy as np
import torch

from paperlens.pdf_domain.matching import EvidencePanel
from paperlens.pdf_domain.ranking import calibrated, score_vectors
from paperlens.rank_v2.features import build_features
from paperlens.rank_v2.model import ResidualRanker
from paperlens.ranking.features import Paragraph, order


def test_calibration_zero_preserves_cosines_ties_and_bounds():
    raw = np.array([.5, .5, .2], dtype=np.float32)
    frozen = np.array([-.08, .08, .07], dtype=np.float32)
    zero, scores = calibrated(raw, frozen, .08, 0)
    assert np.array_equal(scores, raw) and not zero.any()
    assert order(["b", "a", "c"], scores) == [1, 0, 2]
    quarter, improved = calibrated(raw, frozen, .08, .02)
    assert np.max(np.abs(quarter)) <= .02
    np.testing.assert_array_equal(improved, raw + quarter)


def test_shared_train_serving_uses_same_scalars_interaction_and_score():
    papers = [Paragraph("b", "First source text", ("Test",), "s"),
              Paragraph("a", "Other different evidence", ("Test",), "s")]
    rng = np.random.default_rng(8)
    generated = rng.normal(size=(3, 1024)).astype(np.float32)
    generated /= np.linalg.norm(generated, axis=1, keepdims=True)
    q, p = generated[0], generated[1:]
    model = ResidualRanker(variant="b", alpha=.08, width=16, projection=8).eval()
    with torch.no_grad():
        model.output.weight.fill_(.02)
    expect = build_features("First evidence", papers, q, p)
    captures = []
    hook = model.hidden[0].register_forward_pre_hook(lambda _m, args: captures.append(args[0].detach()))
    (raw, corr, final), features = score_vectors(model, "First evidence", papers, q, p)
    hook.remove()
    np.testing.assert_array_equal(features, expect)
    with torch.inference_mode():
        qp = model.projection(torch.from_numpy(q)) * 32
        pp = model.projection(torch.from_numpy(p)) * 32
        interaction = torch.cat((qp * pp, (qp - pp).abs()), dim=1)
        torch.testing.assert_close(captures[0][:, 7:], interaction)
    np.testing.assert_array_equal(raw + corr, final)
    assert np.max(np.abs(corr)) <= .08


def test_matching_respects_source_budget_and_unique_gold():
    def region(page):
        return {"page_index": page, "bbox": [0.1, 0.2, 0.7, 0.4]}
    evidence = [{"id": "g", "text": "alpha beta gamma delta epsilon zeta",
                 "mapping_status": "matched", "locations": [region(0), region(1)]}]
    rows = [{"paragraph_id": "wrong", "text": evidence[0]["text"], "sources": [region(2)]},
            {"paragraph_id": "left", "text": "alpha beta gamma", "sources": [region(0)]},
            {"paragraph_id": "right", "text": "gamma delta epsilon zeta", "sources": [region(1)]}]
    panel = EvidencePanel(evidence, rows)
    measure, used = panel.rank([0, 1, 1, 2], [12, 12, 12])
    assert measure["first_rank"] == 4 and measure["recall_at_30"] == 1
    assert measure["hit_at_3"] == 0
    assert not panel.coverage()[0]["single_paragraph_recovered"] and panel.coverage()[0]["localized"]
    measure, used = panel.rank([0, 1, 2], [12, 12, 4000])
    assert used == [0, 1] and measure["mrr_at_30"] == 0
