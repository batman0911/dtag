"""Query plan validator: measure rules, against an in-memory policy and schema (no DB)."""

from base.metadata import Column, SchemaMetadata
from security.policy import parse_policy
from security.principal import Principal
from util.query_plan import Column as PlanColumn, Dimension, Measure, OrderBy, QueryPlan, with_default_order
from util.validator import repair_plan, validate_plan

POLICY = parse_policy({
    "limits": {"max_rows": 500, "max_joins": 3, "max_in_values": 50},
    "time_grains": ["month", "year"],
    "metrics": {"order_count": {"description": "Orders.", "sql": "COUNT(DISTINCT orders.order_id)",
                                "tables": ["orders"]}},
    "roles": {"admin": {"tables": {"orders": ["*"], "customers": ["*"]}}},
})
META = SchemaMetadata(tables={
    "orders": {"order_id": Column("order_id", "number"), "order_date": Column("order_date", "date")},
    "customers": {"customer_id": Column("customer_id", "number")},
})
ADMIN = Principal(user_id=1, role="admin")
BY_MONTH = [Dimension(table="orders", column="order_date", time_grain="month")]


def check(*measures: Measure):
    return validate_plan(QueryPlan(dimensions=BY_MONTH, measures=list(measures)), ADMIN, POLICY, META)


def test_metric_with_its_own_table_is_accepted():
    res = check(Measure(metric="order_count", table="orders"))
    assert res.errors == [] and res.violations == []


def test_metric_with_another_table_is_rejected():
    res = check(Measure(metric="order_count", table="customers"))
    assert res.errors == ["measure 'order_count' is computed from orders; remove 'table' ('customers')"]


def test_metric_with_func_is_rejected():
    assert "not both" in check(Measure(metric="order_count", func="count", column="order_id")).errors[0]


def test_incomplete_aggregate_names_what_is_missing_and_the_metrics():
    error = check(Measure(func="count", table="orders")).errors[0]
    assert error.startswith("measure is missing column") and "['order_count']" in error


def test_repair_keeps_the_metric_when_func_and_column_are_also_given():
    plan = QueryPlan(dimensions=BY_MONTH, measures=[
        Measure(metric="order_count", func="count", table="orders", column="order_id", alias="total")])
    repaired, repairs = repair_plan(plan, POLICY)
    assert repaired.measures == [Measure(metric="order_count", alias="total")]
    assert len(repairs) == 1
    assert validate_plan(repaired, ADMIN, POLICY, META).ok


def test_repair_leaves_unknown_metrics_and_plain_aggregates_alone():
    plan = QueryPlan(dimensions=BY_MONTH, measures=[Measure(metric="nope", func="count", column="order_id"),
                                                    Measure(func="count", table="orders", column="order_id")])
    assert repair_plan(plan, POLICY) == (plan, [])


def test_time_grouping_defaults_to_chronological_order():
    region = Dimension(table="orders", column="region")
    plan = QueryPlan(dimensions=[region, *BY_MONTH], measures=[Measure(metric="order_count")])
    assert [(o.key, o.direction) for o in with_default_order(plan).order_by] == \
        [("order_date_month", "asc"), ("region", "asc")]


def test_non_time_grouping_and_top_n_default_to_largest_first():
    by_region = QueryPlan(dimensions=[Dimension(table="orders", column="region")],
                          measures=[Measure(metric="order_count", alias="orders")])
    top_months = QueryPlan(dimensions=BY_MONTH, measures=[Measure(metric="order_count")], limit=3)
    assert [(o.key, o.direction) for o in with_default_order(by_region).order_by] == [("orders", "desc")]
    assert [(o.key, o.direction) for o in with_default_order(top_months).order_by] == [("order_count", "desc")]


def test_explicit_order_and_row_listings_are_kept():
    explicit = QueryPlan(dimensions=BY_MONTH, measures=[Measure(metric="order_count")],
                         order_by=[OrderBy(key="order_count", direction="asc")])
    listing = QueryPlan(columns=[PlanColumn(table="orders", column="order_id")])
    assert with_default_order(explicit) == explicit
    assert with_default_order(listing) == listing
