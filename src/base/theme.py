"""Chart theme: colours, fonts and layout read from an external YAML file (see `theme/chart.yaml`).

Loaded once in the composition root and injected into the chart agent, so designers can change the
look without touching code, and tests can pass a theme built in memory.
"""

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, Field, StringConstraints

HexColor = Annotated[str, StringConstraints(pattern=r"^#(?:[0-9a-fA-F]{3}){1,2}$")]


class FontTheme(BaseModel):
    family: str = "Arial, sans-serif"
    size: int = Field(13, ge=6, le=48)
    color: HexColor = "#1F2937"


class MarginTheme(BaseModel):
    l: int = Field(60, ge=0)
    r: int = Field(30, ge=0)
    t: int = Field(70, ge=0)
    b: int = Field(60, ge=0)


class ChartTheme(BaseModel):
    template: str = "plotly_white"
    colorway: list[HexColor] = Field(min_length=1, description="Categorical series colours, in order.")
    sequential: list[HexColor] = Field(min_length=2, description="Continuous colour scale, low -> high.")
    font: FontTheme = FontTheme()
    title_font_size: int = Field(18, ge=6, le=64)
    paper_bgcolor: HexColor = "#FFFFFF"
    plot_bgcolor: HexColor = "#FFFFFF"
    grid_color: HexColor = "#E5E7EB"
    axis_line_color: HexColor = "#9CA3AF"
    height: int = Field(450, ge=100, le=4000)
    margin: MarginTheme = MarginTheme()


class ThemeError(ValueError):
    pass


def load_chart_theme(path: Path) -> ChartTheme:
    """Read and validate the theme file; raises ThemeError with the path on any problem."""
    try:
        data = yaml.safe_load(path.read_text())
        return ChartTheme.model_validate(data)
    except FileNotFoundError as e:
        raise ThemeError(f"chart theme file not found: {path}") from e
    except (yaml.YAMLError, ValueError) as e:
        raise ThemeError(f"invalid chart theme {path}: {e}") from e
