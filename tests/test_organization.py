"""Repository moves must preserve scientific evidence and runnable entry points."""
from pathlib import Path

from splitnet._paths import PROJECT_ROOT
from splitnet.tools.validate_organization import (
    check_compose, check_imports, check_migration, check_notebooks, resolve_previous_path,
)


def test_frozen_evidence_and_archives_survive_relocation():
    entries, protected = check_migration()
    assert entries >= 500 and protected >= 390
    assert resolve_previous_path('results/week4/accuracy_sweep.csv') == (
        PROJECT_ROOT/'results/vgg/main/accuracy_sweep.csv'
    )


def test_internal_imports_and_embedded_notebook_sources_resolve():
    assert check_imports() > 50
    assert check_notebooks() == 2


def test_compose_binds_the_checkout_in_both_containers():
    assert check_compose() == 2
