"""Release checks use synthetic paths and the two public templates only."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "name, fields",
    [
        (".env.example", {"DEEPSEEK_API_KEY", "LLM_MODEL", "LLM_BASE_URL"}),
        ("local.env.example", {"LLM_MODEL", "LLM_BASE_URL"}),
    ],
)
def test_blank_templates(name, fields):
    path = ROOT / name
    if path.is_symlink():
        pytest.fail(f"Refusing a linked template: {name}", pytrace=False)
    assignments = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    # Keep values out of assertion diagnostics, even for a malformed template.
    if sorted(assignments) != sorted(field + "=" for field in fields):
        pytest.fail(f"Only blank, documented fields are allowed in {name}", pytrace=False)


def test_local_files_stay_ignored(tmp_path):
    git = shutil.which("git")
    if not git:
        pytest.skip("Git is required to exercise ignore rules")
    shutil.copyfile(ROOT / ".gitignore", tmp_path / ".gitignore")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    subprocess.run([git, "init", "-q"], cwd=tmp_path, env=env, check=True)
    local = [
        ".env",
        ".env.local",
        "config/service.env",
        "config/service.env.backup",
        "config/.env.example",
        ".streamlit/secrets.toml",
        "private/example.json",
        "artifacts/example.joblib",
        "runs/example.jsonl",
        "backup.bundle",
    ]
    public = [".env.example", "local.env.example"]
    result = subprocess.run(
        [git, "-c", "core.excludesFile=", "check-ignore", "--no-index", "--stdin"],
        cwd=tmp_path,
        env=env,
        input="\n".join(local + public) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.splitlines() == local
