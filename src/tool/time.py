"""resolve_time tool: turn relative/natural date phrases into exact date ranges, deterministically.

LLMs are unreliable at calendar math ("last quarter", "last 3 months") and tend to ask for
clarification. This tool does the arithmetic in code and returns concrete dates.
Weeks run Monday-Sunday. Ranges are inclusive. "Today" is injected by the runtime (the `clock`),
never supplied by the model.
"""

import calendar
import re
from collections.abc import Callable
from datetime import date, timedelta
from typing import Literal

from dateutil.relativedelta import relativedelta
from langchain_core.tools import BaseTool, ToolException, tool
from pydantic import BaseModel, Field, model_validator

from tool.base import ToolResult

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
MONTHS["sept"] = 9
NUMBER_WORDS = {w: i for i, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve".split(), start=1)}


class TimeRef(BaseModel, frozen=True):
    phrase: str
    start: date
    end: date

    def as_filter(self) -> list[str]:
        return [self.start.isoformat(), self.end.isoformat()]


def _month_range(year: int, month: int) -> tuple[date, date]:
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])


def _quarter_range(year: int, q: int) -> tuple[date, date]:
    return date(year, 3 * q - 2, 1), _month_range(year, 3 * q)[1]


def _week_start(d: date) -> date:
    return d - timedelta(days=d.weekday())


def _period(unit: str, today: date, offset: int) -> tuple[date, date]:
    """Calendar period containing `today` shifted by `offset` units (0 = current, -1 = previous)."""
    if unit == "week":
        start = _week_start(today) + timedelta(weeks=offset)
        return start, start + timedelta(days=6)
    if unit == "month":
        first = today.replace(day=1) + relativedelta(months=offset)
        return _month_range(first.year, first.month)
    if unit == "quarter":
        first = date(today.year, 3 * ((today.month - 1) // 3) + 1, 1) + relativedelta(months=3 * offset)
        return _quarter_range(first.year, (first.month - 1) // 3 + 1)
    return date(today.year + offset, 1, 1), date(today.year + offset, 12, 31)  # year


def _number(token: str) -> int:
    return int(token) if token.isdigit() else NUMBER_WORDS[token.lower()]


_NUM = r"(\d{1,3}|" + "|".join(NUMBER_WORDS) + r")"
_UNIT = r"(day|week|month|quarter|year)s?"
_MONTH_NAMES = "|".join(sorted(MONTHS, key=len, reverse=True))

# (regex, handler(match, today) -> (start, end)). Order matters: more specific first.
RULES: list[tuple[re.Pattern, callable]] = []


def rule(pattern: str):
    def deco(fn):
        RULES.append((re.compile(pattern, re.IGNORECASE), fn))
        return fn

    return deco


def _rolling(n: int, unit: str, today: date) -> tuple[date, date]:
    """The last `n` units, ending today (inclusive)."""
    if unit == "day":
        return today - timedelta(days=n - 1), today
    delta = {"week": relativedelta(weeks=n), "month": relativedelta(months=n),
             "quarter": relativedelta(months=3 * n), "year": relativedelta(years=n)}[unit]
    return today - delta + timedelta(days=1), today


def _month_default_year(month: int, today: date) -> int:
    return today.year if month <= today.month else today.year - 1  # a future month means last year's


@rule(r"\b(?:last|past|previous)\s+" + _NUM + r"\s+" + _UNIT + r"\b")
def _last_n(m, today):
    return _rolling(_number(m.group(1)), m.group(2).lower(), today)


@rule(r"\b(month|quarter|year)[\s-]to[\s-]date\b|\b(mtd|qtd|ytd)\b")
def _to_date(m, today):
    unit = (m.group(1) or {"mtd": "month", "qtd": "quarter", "ytd": "year"}[m.group(2).lower()]).lower()
    return _period(unit, today, 0)[0], today


@rule(r"\b(this|current|last|previous|prior)\s+(week|month|quarter|year)\b")
def _relative_period(m, today):
    offset = 0 if m.group(1).lower() in ("this", "current") else -1
    return _period(m.group(2).lower(), today, offset)


@rule(r"\b(?:q([1-4])\s*(?:of\s*)?(\d{4})?|(\d{4})\s*q([1-4]))\b")
def _quarter_of_year(m, today):
    q = int(m.group(1) or m.group(4))
    year = int(m.group(2) or m.group(3) or today.year)
    return _quarter_range(year, q)


@rule(r"\b(" + _MONTH_NAMES + r")\.?,?\s+(\d{4})\b")
def _month_year(m, today):
    return _month_range(int(m.group(2)), MONTHS[m.group(1).lower()])


@rule(r"\b(?:in|during|for|of)\s+(" + _MONTH_NAMES + r")\b(?!\s+\d)")
def _bare_month(m, today):
    month = MONTHS[m.group(1).lower()]
    return _month_range(_month_default_year(month, today), month)


@rule(r"\b(?:in|during|for|of|since)?\s*\b(20\d{2}|19\d{2})\b(?!\s*q[1-4])")
def _year(m, today):
    y = int(m.group(1))
    return date(y, 1, 1), date(y, 12, 31)


@rule(r"\b(yesterday|today)\b")
def _day(m, today):
    d = today - timedelta(days=1) if m.group(1).lower() == "yesterday" else today
    return d, d


def resolve_time_references(question: str, today: date | None = None) -> list[TimeRef]:
    """Find every recognizable time phrase in `question` and resolve it relative to `today`."""
    today = today or date.today()
    taken: list[tuple[int, int]] = []
    found: list[tuple[int, TimeRef]] = []
    for pattern, handler in RULES:
        for m in pattern.finditer(question):
            span = m.span()
            if any(span[0] < e and s < span[1] for s, e in taken):  # overlaps a more specific match
                continue
            taken.append(span)
            start, end = handler(m, today)
            found.append((span[0], TimeRef(phrase=m.group(0).strip(), start=start, end=end)))
    return [ref for _, ref in sorted(found, key=lambda x: x[0])]


Unit = Literal["day", "week", "month", "quarter", "year"]


class TimeSpec(BaseModel):
    """A time phrase in ANY language, translated by the LLM into a structured spec. The LLM never computes
    dates: `resolve_spec` does, from today's date. Fields needed per kind:
      rolling   n + unit      "last 3 months", "3 tháng gần đây"  (n units ending today)
      calendar  unit [offset] a whole calendar unit; offset 0 = current, -1 = previous ("last quarter")
      to_date   unit          unit-to-date ("ytd", "mtd")
      month     month [year]  "March", "T10/2025" (year omitted = most recent such month)
      quarter   quarter [year]
      year      year
      range     start [end]   explicit ISO dates; no end = up to today ("since March 2025", "from 2025 to now")
    `shift_months` moves the resolved range back (negative) or forward, e.g. -12 for "same period last year".
    """

    # Only echoed back so the caller can match each range to its words; small models often leave it out.
    phrase: str = Field("", description="The words in the question this spec was derived from.")
    kind: Literal["rolling", "calendar", "to_date", "month", "quarter", "year", "range"]
    unit: Unit | None = None
    n: int | None = Field(None, ge=1, le=1000)
    offset: int | None = Field(None, ge=-1000, le=1000)
    month: int | None = Field(None, ge=1, le=12)
    quarter: int | None = Field(None, ge=1, le=4)
    year: int | None = Field(None, ge=1900, le=2200)
    start: date | None = None
    end: date | None = None
    shift_months: int = Field(0, ge=-1200, le=1200)

    @model_validator(mode="after")
    def _check(self):
        need = {"rolling": ("n", "unit"), "calendar": ("unit",), "to_date": ("unit",), "month": ("month",),
                "quarter": ("quarter",), "year": ("year",), "range": ("start",)}[self.kind]
        missing = [f for f in need if getattr(self, f) is None]
        if missing:
            raise ValueError(f"kind '{self.kind}' needs {', '.join(missing)}")
        if self.kind == "to_date" and self.unit == "day":
            raise ValueError("to_date needs unit week, month, quarter or year")
        if self.kind == "range" and self.end is not None and self.start > self.end:
            raise ValueError("start must not be after end")
        return self


def resolve_spec(spec: TimeSpec, today: date) -> TimeRef:
    """Deterministically turn one spec into an inclusive date range."""
    k = spec.kind
    if k == "rolling":
        start, end = _rolling(spec.n, spec.unit, today)
    elif k == "calendar":
        off = spec.offset or 0
        start, end = ((today + timedelta(days=off),) * 2 if spec.unit == "day" else _period(spec.unit, today, off))
    elif k == "to_date":
        start, end = _period(spec.unit, today, 0)[0], today
    elif k == "month":
        start, end = _month_range(spec.year or _month_default_year(spec.month, today), spec.month)
    elif k == "quarter":
        start, end = _quarter_range(spec.year or today.year, spec.quarter)
    elif k == "year":
        start, end = date(spec.year, 1, 1), date(spec.year, 12, 31)
    else:  # range; an open end is today, which only the clock knows
        start, end = spec.start, spec.end or today
        if start > end:
            raise ValueError(f"range start {start} is after its end {end} (today, as no end was given)")
    if spec.shift_months:
        month_end = end.day == calendar.monthrange(end.year, end.month)[1]
        start, end = start + relativedelta(months=spec.shift_months), end + relativedelta(months=spec.shift_months)
        if month_end:
            end = _month_range(end.year, end.month)[1]
    return TimeRef(phrase=spec.phrase.strip(), start=start, end=end)


class ResolveTimeArgs(BaseModel):
    specs: list[TimeSpec] = Field(default_factory=list, description=(
        "Time phrases already translated into structured specs (any language). Preferred input."))
    text: str = Field("", description="Fallback when no specs are given: raw English text scanned with "
                                      "patterns for phrases such as 'last quarter', 'last 3 months', 'ytd'.")


class ResolveTimeResult(ToolResult):
    today: date
    weekday: str
    month_start: date
    month_end: date
    ranges: list[TimeRef]  # one per recognized phrase, in order of appearance; empty if none


def resolve_time(args: ResolveTimeArgs, today: date) -> ResolveTimeResult:
    """Date ranges for the phrases in `args` (structured specs preferred, else patterns in `text`) plus today's date."""
    month_start, month_end = _period("month", today, 0)
    ranges = [resolve_spec(sp, today) for sp in args.specs] if args.specs else resolve_time_references(args.text, today)
    return ResolveTimeResult(today=today, weekday=f"{today:%A}", month_start=month_start, month_end=month_end,
                             ranges=ranges)


def build_time_tool(clock: Callable[[], date] = date.today) -> BaseTool:
    """LangChain tool for any agent. "Today" comes from `clock` (injectable for tests), never from the model."""

    @tool("resolve_time", args_schema=ResolveTimeArgs)
    def resolve_time_tool(specs: list[TimeSpec] | None = None, text: str = "") -> ResolveTimeResult:
        """Resolve time phrases into exact inclusive date ranges (plus today's date and the current month).

        Call this whenever the user's text mentions a time period or relative date, in any language
        ("last quarter", "3 tháng gần đây", "March 2025", "ytd", "same period last year").
        Pass every phrase as a structured spec in `specs`; never compute dates yourself. For a period that
        runs up to now ("since March 2025", "from 2025 to the present") use kind "range" with only `start`.
        Do not call it when the text contains no time reference.
        """
        try:
            return resolve_time(ResolveTimeArgs(specs=specs or [], text=text), clock())
        except ValueError as e:  # e.g. an open range starting after today: the model can fix its spec
            raise ToolException(str(e)) from e

    # Report a ToolException to the model as the tool's result instead of failing the whole agent run.
    resolve_time_tool.handle_tool_error = True
    return resolve_time_tool


resolve_time_tool = build_time_tool()
