from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class MetricItem(BaseModel):
    key: str
    label: str
    value: str
    unit: str = ""
    highlight: Literal["default", "info", "success", "warning", "danger"] = "default"


class VerdictInfo(BaseModel):
    label: str
    level: Literal["info", "success", "warning", "danger"] = "info"
    score: float | None = None
    detail: str = ""


class StepResult(BaseModel):
    id: str
    title: str
    description: str
    duration_ms: float
    image: str
    meta: dict[str, Any] = Field(default_factory=dict)


class AlgorithmResult(BaseModel):
    demo_id: str
    status: Literal["ok", "warning", "error"] = "ok"
    summary: str
    verdict: VerdictInfo | None = None
    metrics: list[MetricItem] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
    output_image: str
    input_preview: str | None = None
    steps: list[StepResult] = Field(default_factory=list)
    total_duration_ms: float
    warnings: list[str] = Field(default_factory=list)


class ParamOption(BaseModel):
    value: str
    label: str


class ParamSpec(BaseModel):
    name: str
    label: str
    type: Literal["slider", "select", "toggle"]
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: list[ParamOption] = Field(default_factory=list)
    description: str = ""


class SampleItem(BaseModel):
    id: str
    label: str
    description: str
    image_url: str
    image2_url: str | None = None
    filename: str
    filename2: str | None = None


class DemoMetadata(BaseModel):
    id: str
    title: str
    subtitle: str
    category: Literal["geometry", "forensics", "deep_learning"]
    category_label: str
    runtime: Literal["backend_rest", "backend_ws", "browser_wasm"]
    runtime_badge: str
    description: str
    tags: list[str]
    dual_input: bool = False
    supports_webcam: bool = False
    interactive_mode: str | None = None
    thumbnail_url: str
    samples: list[SampleItem]
    params: list[ParamSpec]


class SourceCodeResponse(BaseModel):
    demo_id: str
    filename: str
    relative_path: str
    language: str
    line_count: int
    code: str
    math_notes: str
