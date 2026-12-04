import pytest

from triage.pipeline import TriagePipeline
from triage.schemas import TriageResult


def test_pipeline_returns_contract():
    result = TriagePipeline().run("My internet is slow")
    assert isinstance(result, TriageResult)
    assert result.route.queue


def test_pipeline_rejects_empty():
    with pytest.raises(ValueError):
        TriagePipeline().run("   ")
