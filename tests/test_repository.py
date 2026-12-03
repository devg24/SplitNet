"""Saved evidence and supported workflows must remain usable from a checkout."""
from splitnet.tools.validate_repository import (
    check_compose, check_imports, check_evidence, check_notebooks,
)


def test_evidence_matches_manifest():
    assert check_evidence() > 300


def test_internal_imports_and_embedded_notebook_sources_resolve():
    assert check_imports() > 50
    assert check_notebooks() == 2


def test_compose_binds_the_checkout_in_both_containers():
    assert check_compose() == 2
