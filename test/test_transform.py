"""Chart data transforms: date parts, window ops per group, share/rank, filters, and error messages."""

from datetime import datetime, timezone

import pytest

from util.profile import frame_from_rows
from util.transform import Transform, TransformError, apply_transforms

COUNTS = [17, 18, 25, 30, 28, 35, 40, 38, 45, 50, 60, 70, 65, 72, 80]  # 2025-01 .. 2026-03


def monthly(shuffle: bool = False):
    rows = [{"month": datetime(2025 + i // 12, i % 12 + 1, 1, tzinfo=timezone.utc), "orders": c}
            for i, c in enumerate(COUNTS)]
    return frame_from_rows(["month", "orders"], list(reversed(rows)) if shuffle else rows)


def run(*transforms: Transform, df=None):
    return apply_transforms(monthly() if df is None else df, list(transforms), max_transforms=6)[0]


def test_date_parts_for_year_over_year():
    out = run(Transform(op="year", column="month", name="year"), Transform(op="month", column="month", name="m"))
    assert out["year"].tolist()[:1] == ["2025"] and out["year"].tolist()[-1] == "2026"
    assert out["m"].tolist()[:3] == [1, 2, 3] and out["m"].tolist()[-1] == 3


def test_quarter_and_weekday():
    out = run(Transform(op="quarter", column="month"), Transform(op="weekday", column="month"))
    assert out["month_quarter"].iloc[0] == "Q1" and out["month_weekday"].iloc[0] == 3  # 2025-01-01 is a Wednesday


def test_cumsum_follows_date_order_and_restarts_per_group():
    out = run(Transform(op="year", column="month", name="year"),
              Transform(op="cumsum", column="orders", name="ytd", by=["year"]), df=monthly(shuffle=True))
    by_month = out.sort_values("month")
    assert by_month["ytd"].iloc[1] == 17 + 18
    assert by_month["ytd"].iloc[11] == sum(COUNTS[:12]) and by_month["ytd"].iloc[12] == 65  # restarts in 2026


def test_pct_change_and_rolling_mean():
    out = run(Transform(op="pct_change", column="orders", name="growth"),
              Transform(op="rolling_mean", column="orders", name="avg3", window=3))
    assert out["growth"].iloc[1] == pytest.approx((18 - 17) / 17 * 100)
    assert out["avg3"].iloc[2] == pytest.approx((17 + 18 + 25) / 3)


def test_share_and_rank():
    out = run(Transform(op="share", column="orders", name="pct"), Transform(op="rank", column="orders", name="r"))
    assert out["pct"].sum() == pytest.approx(100)
    assert out.loc[out["orders"].idxmax(), "r"] == 1


def test_filter_on_dates():
    out = run(Transform(op="filter", column="month", cmp="between", value=["2026-01-01", "2026-12-31"]))
    assert out["orders"].tolist() == [65, 72, 80]


@pytest.mark.parametrize("transform, problem", [
    (Transform(op="year", column="orders"), "'year' needs a date column"),
    (Transform(op="cumsum", column="month"), "'cumsum' needs a numeric column"),
    (Transform(op="year", column="nope"), "unknown column(s) ['nope']"),
    (Transform(op="year", column="month", name="orders"), "column 'orders' already exists"),
    (Transform(op="rolling_mean", column="orders"), "rolling_mean needs `window`"),
    (Transform(op="filter", column="orders"), "filter needs `cmp`"),
])
def test_errors_name_the_step_and_the_fix(transform, problem):
    with pytest.raises(TransformError) as e:
        run(Transform(op="month", column="month", name="m"), transform)
    assert str(e.value).startswith("transform 2 (") and problem in str(e.value)


def test_transform_count_is_capped():
    with pytest.raises(TransformError, match="at most 1 transforms"):
        apply_transforms(monthly(), [Transform(op="year", column="month")] * 2, max_transforms=1)


def test_applied_transforms_are_returned_without_noise():
    _, applied = apply_transforms(monthly(), [Transform(op="cumsum", column="orders", by=["month"], window=9,
                                                        cmp="=", value=1)], max_transforms=6)
    assert applied[0].by == [] and applied[0].window is None and applied[0].cmp is None


def test_fields_of_other_ops_are_ignored():
    # What a small model emits under constrained decoding: every field filled, mostly with noise.
    noisy = Transform(op="cumsum", column="orders", name="total", by=["month"], order_by="month", window=100,
                      cmp="between", value=[2025, 2026])
    out = run(noisy)
    assert out["total"].iloc[-1] == sum(COUNTS)  # one running total, not restarted per month
    year = run(Transform(op="year", column="month", name="y", by=["orders"], cmp="=", value=1))
    assert len(year) == len(COUNTS)  # a date part never filters


def test_meaningful_group_is_kept():
    out = run(Transform(op="year", column="month", name="year"),
              Transform(op="share", column="orders", name="pct", by=["year", "month"]))
    assert out.groupby("year")["pct"].sum().tolist() == pytest.approx([100, 100])
