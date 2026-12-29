"""Guards on the published numbers."""

import json
import re

import pytest

from scripts import final_test
from triage.paths import RESULTS, ROOT


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def test_the_final_test_refuses_to_run_again(monkeypatch):
    monkeypatch.setattr("sys.argv", ["final_test.py"])
    monkeypatch.setattr(final_test, "load_test", lambda: pytest.fail("opened the test set"))
    with pytest.raises(SystemExit, match="used once"):
        final_test.main()


def test_the_site_uses_the_model_and_cutoff_that_were_tested():
    site = json.loads((ROOT / "web" / "src" / "model.json").read_text())
    rule, final = read("cutoff"), read("final_test")
    assert (site["cutoff"], site["temperature"]) == (rule["cutoff"], rule["temperature"])
    assert site["cutoff"] == final["browser"]["cutoff"] and not site["cutoffIsProvisional"]
    assert (site["run"], site["bits"]) == (final["run"], final["bits"]) == (rule["run"], rule["bits"])


@pytest.mark.parametrize("page", ["README.md", "huggingface/README.md"])
def test_published_tables_show_the_measured_numbers(page):
    final = read("final_test")
    readme = (ROOT / page).read_text(encoding="utf-8")
    rows = {"Accuracy": "accuracy", "Macro F1": "macro_f1", "Sent to a human": "human_share",
            "Accuracy on messages handled alone": "auto_accuracy"}
    for title, key in rows.items():
        cells = re.search(rf"^\| {title} \|(.+)\|$", readme, re.M).group(1).replace("*", "").split("|")
        assert [c.strip() for c in cells] == [f"{final[m][key]:.1%}" for m in ("baseline", "browser")], title
