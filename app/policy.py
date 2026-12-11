from pathlib import Path

import yaml
from pydantic import BaseModel

from .guards.base import Guard
from .guards.injection_rules import RuleInjectionGuard
from .guards.pii_regex import RegexPIIGuard
from .pipeline import Pipeline

DEFAULT_POLICY = Path(__file__).resolve().parent.parent / "config" / "policy.yaml"


class GuardConfig(BaseModel):
    guard: str
    enabled: bool = True
    threshold: float | None = None


class PipelineConfig(BaseModel):
    short_circuit: bool = True


class Policy(BaseModel):
    pipeline: PipelineConfig = PipelineConfig()
    input: list[GuardConfig] = []
    output: list[GuardConfig] = []


def _build_guard(cfg: GuardConfig) -> Guard:
    kwargs = {} if cfg.threshold is None else {"threshold": cfg.threshold}

    if cfg.guard == "pii_regex":
        return RegexPIIGuard()
    if cfg.guard == "injection_rules":
        return RuleInjectionGuard(**kwargs)
    # Heavy imports stay inside the branches so they only load when enabled.
    if cfg.guard == "injection_classifier":
        from .guards.injection_classifier import ClassifierInjectionGuard
        return ClassifierInjectionGuard(**kwargs)
    if cfg.guard == "injection_judge":
        from .guards.injection_judge import JudgeInjectionGuard
        return JudgeInjectionGuard()
    if cfg.guard == "injection_judge_local":
        from .guards.injection_judge_local import LocalJudgeGuard
        return LocalJudgeGuard()
    if cfg.guard == "toxicity":
        from .guards.toxicity import ToxicityGuard
        return ToxicityGuard(**kwargs)
    raise ValueError(f"Unknown guard in policy: {cfg.guard}")


def _load_policy(path) -> Policy:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return Policy(**data)


def load_pipeline(path=DEFAULT_POLICY) -> Pipeline:
    policy = _load_policy(path)
    guards = [_build_guard(g) for g in policy.input if g.enabled]
    return Pipeline(guards, short_circuit=policy.pipeline.short_circuit)


def load_output_pipeline(path=DEFAULT_POLICY) -> Pipeline:
    policy = _load_policy(path)
    guards = [_build_guard(g) for g in policy.output if g.enabled]
    return Pipeline(guards, short_circuit=policy.pipeline.short_circuit)