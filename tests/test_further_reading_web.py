"""Further reading (components/FurtherReading.js): every topic the component can be given has an entry or
is listed as having none yet, and every link is https and comes from the References data
(mepd/web/references.py)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

import mepd.web  # noqa: E402
from mepd.web.app import create_app  # noqa: E402
from mepd.web.operations import OPERATIONS  # noqa: E402
from mepd.web.references import (  # noqa: E402
    FURTHER_READING, FURTHER_READING_NONE_YET, STACKS_CHANNELS, further_reading, references,
)

JS = Path(mepd.web.__file__).resolve().parent / "static" / "js"   # (the installed package's, as in the image)


def _tool_topics() -> set[str]:
    """Home and the tools (tools.js TOOL_KEYS): the topics the tool pages pass."""
    keys = re.search(r"TOOL_KEYS = \[([^\]]*)\]", (JS / "tools.js").read_text()).group(1)
    return {"home", *re.findall(r"'([a-z-]+)'", keys)}


def _component_tab_topics() -> dict[str, str]:
    """FurtherReading.js TAB_TOPIC: the tabs it maps to a tool's topic."""
    src = (JS / "components" / "FurtherReading.js").read_text()
    block = re.search(r"TAB_TOPIC = \{(.*?)\};", src, re.S).group(1)
    return dict(re.findall(r"'?([a-z-]+)'?: '([a-z-]+)'", block))


def _topics() -> set[str]:
    """Every topic: home and the tools, each workbench tab app.js renders, Analyze's views, a calculation per op."""
    tabs = set(re.findall(r"view\.tab === '([a-z-]+)' && ", (JS / "app.js").read_text()))
    assert {"welcome", "analyze", "job", "channels-setup", "reactor-setup", "sandbox", "networks"} <= tabs
    tabs.add("graph")   # Explore is drawn outside those lines (always mounted, hidden elsewhere)
    tab_topic = _component_tab_topics()
    shell = (JS / "components" / "Shell.js").read_text()
    views = set(re.findall(r"\['(reactions|kinetics|landscape)', ", shell))
    assert views == {"reactions", "kinetics", "landscape"}
    tool_ops = {"channels", "nanoreactor", "graph-enumeration", "network-mixture"}   # tools.js jobTool
    return (_tool_topics() | {tab_topic.get(t, t) for t in tabs if t not in ("analyze", "job")}
            | {f"analyze:{v}" for v in views} | {f"job:{op}" for op in OPERATIONS if op not in tool_ops})


def test_component_topic_keys_match_the_data():
    data = set(FURTHER_READING)
    assert _tool_topics() <= data, _tool_topics() - data
    assert set(_component_tab_topics().values()) <= data
    assert set(further_reading()["topics"]) == data


def test_every_topic_has_further_reading_or_none_yet():
    topics = _topics()
    missing = topics - set(FURTHER_READING) - set(FURTHER_READING_NONE_YET)
    assert not missing, f"topics with no further reading and not listed as none yet: {sorted(missing)}"
    assert not set(FURTHER_READING) & set(FURTHER_READING_NONE_YET)
    stale = (set(FURTHER_READING) | set(FURTHER_READING_NONE_YET)) - topics
    assert not stale, f"entries for topics nothing shows: {sorted(stale)}"


def test_links_are_https_and_from_the_references():
    sections = {g["feature"] for g in references()}
    for topic, entry in further_reading()["topics"].items():
        assert entry["links"], topic
        assert entry["refs"] is None or entry["refs"] in sections, (topic, entry["refs"])
        for link in entry["links"]:
            for url in [link.get("url")] + [p["url"] for p in link.get("pubs", [])]:
                assert url is None or url.startswith("https://"), (topic, url)
            if "pubs" not in link:
                assert link["url"] and link["label"] and link["title"], (topic, link)


def test_nanoreactor_and_channels_entries():
    topics = further_reading()["topics"]
    [link] = topics["nanoreactor"]["links"]
    assert link["url"] == "https://doi.org/10.1038/nchem.2099"
    assert link["label"] == "Wang et al., Nat. Chem. 2014"
    assert link["title"] == "Discovering chemistry with an ab initio nanoreactor"
    assert topics["channels"]["links"] == [STACKS_CHANNELS]
    assert len(STACKS_CHANNELS["pubs"]) == 8
    assert STACKS_CHANNELS["pubs"][0]["title"].startswith("Searching for the lowest transition state")


def test_route(tmp_path):
    with TestClient(create_app(tmp_path / "ws")) as c:
        r = c.get("/api/further-reading")
    assert r.status_code == 200
    assert r.json()["topics"]["channels"]["refs"] == "Reaction channels"
