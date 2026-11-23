"""Infill donor bank on the real cache (SPEC §3): NORM-only train donors, deterministic, never the record itself."""

import numpy as np
import pytest
import torch

from ecgxai.leads import limb_residual_uv

pytestmark = pytest.mark.data


def test_donor_bank_train_norm_only_and_infill() -> None:
    from ecgxai.data.cache import PROCESSED, load_meta, load_segments, load_signals, rows_of
    from ecgxai.data.normalization import Normalizer, ids_sha256
    from ecgxai.data.splits import make_splits
    from ecgxai.perturb import donor_bank, replace_groups, rr_features

    meta, seg, sig = load_meta(), load_segments(), load_signals()
    s = make_splits(meta)
    bank = donor_bank(s["train"], meta, seg, sig, seed=0)
    with pytest.raises(ValueError, match="train ids only"):
        donor_bank(s["val_a"], meta, seg, sig)
    assert set(bank.ids) <= set(s["train"]) and len(bank.ids) > 1000
    sel = meta.loc[bank.ids]
    assert sel["y_NORM"].all() and not sel[["y_MI", "y_STTC", "y_CD", "y_HYP"]].any(axis=None)

    ids = np.concatenate([s["train"][:3], s["val_a"][:3]])  # includes possible donors themselves
    feats = [rr_features(seg["rpeaks"][r]) for r in rows_of(meta, ids)]
    rr, fr = np.array([f[0] for f in feats]), np.array([f[1] for f in feats])
    d1 = bank.donors(rr, fr, exclude_ids=ids)
    d2 = bank.donors(rr, fr, exclude_ids=ids)
    assert torch.equal(d1, d2) and d1.shape == (6, 12, 1000)
    for k, i in enumerate(ids):
        r = int(meta.loc[i, "row"])
        assert not np.array_equal(d1[k].numpy(), np.asarray(sig[r]))  # never its own donor

    x = torch.from_numpy(np.asarray(sig[rows_of(meta, ids)], dtype=np.float32))
    mg = torch.zeros(6, 7, 1000, dtype=torch.bool)
    mg[:, :, 300:400] = True
    norm = Normalizer.load(PROCESSED / "normalizer.json")
    assert norm.fitted_on == ids_sha256(s["train"])
    mu = torch.from_numpy(norm.mu).float()
    out = replace_groups(x, mg, "infill", train_mean_mv=mu, donor=d1)
    a, b = limb_residual_uv(x.double().numpy()), limb_residual_uv(out.double().numpy())
    for lead in a:
        np.testing.assert_allclose(b[lead], a[lead], rtol=1e-4, atol=0.05)
