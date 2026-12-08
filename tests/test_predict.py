import numpy as np
import torch

from chseed.retrieval.predict import combine, softmax, zscore


def test_combine_and_softmax_sum_to_one():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 20)) * 3
    inl = rng.integers(0, 50, size=(5, 20)).astype(float)
    for beta in (0.0, 0.5, 2.0):
        f = combine(logits, inl, beta)
        for T in (0.3, 1.0, 4.0):
            p = softmax(f / T)
            assert np.allclose(p.sum(-1), 1.0)
            # top-3 sorteret efter sandsynlighed
            top3 = np.argsort(-p, -1)[:, :3]
            pt = np.take_along_axis(p, top3, -1)
            assert (np.diff(pt, axis=-1) <= 1e-12).all()


def test_zscore_standardizes_over_candidates():
    z = zscore(np.array([[1.0, 2.0, 3.0, 4.0]]))
    assert abs(z.mean()) < 1e-9 and abs(z.std() - 1) < 1e-5


def test_inliers_raise_candidate():
    logits = np.array([5.0, 4.9, 1.0])
    inl = np.array([0.0, 200.0, 0.0])
    assert np.argmax(combine(logits, inl, 1.0)) == 1
    assert np.argmax(combine(logits, inl, 0.0)) == 0


class _FakeHead(torch.nn.Module):
    s = 30.0

    def cosine(self, emb):
        return emb


class _FakeModel(torch.nn.Module):
    """'Embedding' = gennemsnitlig farve af venstre/højre halvdel → asymmetrisk under flip."""

    def forward(self, x):
        x = x.float()
        w = x.shape[-1]
        return torch.stack([x[..., : w // 2].mean((1, 2, 3)), x[..., w // 2:].mean((1, 2, 3))], 1) / 255


def test_flip_tta_takes_max():
    from chseed.retrieval.predict import Specialist
    p = Specialist.__new__(Specialist)
    p.model, p.head, p.device = _FakeModel(), _FakeHead(), torch.device("cpu")
    img = np.zeros((1, 8, 8, 3), np.uint8)
    img[:, :, :4] = 255  # venstre halvdel hvid
    p.tta = False
    no = p.logits(img)
    p.tta = True
    yes = p.logits(img)
    assert np.allclose(no[0], [30.0, 0.0])
    assert np.allclose(yes[0], [30.0, 30.0])  # max over original og spejlet
