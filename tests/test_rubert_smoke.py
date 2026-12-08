import pandas as pd
import pytest

from src.rubert_smoke import balanced_subset


def test_balanced_reproducible_subset():
    frame = pd.DataFrame({'id':range(20),'label':[0]*10+[1]*10})
    one = balanced_subset(frame, 8)
    assert one['label'].value_counts().to_dict() == {0:4,1:4}
    assert one['id'].is_unique
    pd.testing.assert_frame_equal(one, balanced_subset(frame, 8))


def test_odd_subset_rejected():
    with pytest.raises(ValueError):
        balanced_subset(pd.DataFrame({'label':[0,1]}), 3)
