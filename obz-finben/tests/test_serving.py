"""Serving benchmark and re-scoring, with fake backends (no GPU, no AWS calls)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import serving_bench, serving_rescore
from scripts.serving_bench import Bedrock, accuracy, run, sweep_sample
from scripts.serving_rescore import cost_per_1k, first_word

ROWS = [
    {"task": "fpb", "id": "fpb1", "query": "Q1 Answer:", "gold": 0, "choices": ["positive", "neutral", "negative"],
     "label_type": None},
    {"task": "fpb", "id": "fpb2", "query": "Q2 Answer:", "gold": 2, "choices": ["positive", "neutral", "negative"],
     "label_type": None},
    {"task": "fiqasa", "id": "fiq1", "query": "Q3 Answer:", "gold": 1, "choices": ["negative", "neutral", "positive"],
     "label_type": None},
    {"task": "headlines", "id": "h1", "query": "Q4 Answer:", "gold": 0, "choices": ["Yes", "No"], "label_type": "A"},
    {"task": "headlines", "id": "h2", "query": "Q5 Answer:", "gold": 1, "choices": ["Yes", "No"], "label_type": "A"},
]
ANSWERS = {"Q1 Answer:": "positive", "Q2 Answer:": "negative", "Q3 Answer:": "neutral",
           "Q4 Answer:": "Yes", "Q5 Answer:": "No"}


def oracle(prompt: str, max_tokens: int) -> dict:
    return {"output": " " + ANSWERS[prompt], "in_tokens": 10, "out_tokens": 2, "server_ms": None}


def chatty(prompt: str, max_tokens: int) -> dict:
    """Answers like a chat model: right label in markdown, then an explanation."""
    return {"output": f"**{ANSWERS[prompt]}**\n\nBecause the text says so.", "in_tokens": 12, "out_tokens": 9}


def test_run_records_every_request_and_errors(tmp_path: Path) -> None:
    calls = {"n": 0}

    def flaky(prompt: str, max_tokens: int) -> dict:
        calls["n"] += 1
        if prompt == "Q2 Answer:":
            raise TimeoutError("simulated")
        return oracle(prompt, max_tokens)

    res = run(flaky, ROWS, concurrency=3, path=tmp_path / "x.jsonl")
    assert calls["n"] == len(ROWS)
    assert res["n"] == 5 and res["errors"] == 1
    assert res["in_tokens"] == 40 and res["out_tokens"] == 8  # successful requests only
    assert res["latency_p50_s"] is not None and res["requests_per_s"] > 0
    lines = [json.loads(x) for x in (tmp_path / "x.jsonl").read_text().splitlines()]
    assert [x["id"] for x in lines] == [r["id"] for r in ROWS]  # input order kept
    assert lines[1]["ok"] is False and "TimeoutError" in lines[1]["error"]


def test_accuracy_strict_scoring() -> None:
    perfect = accuracy(ROWS, run(oracle, ROWS, 2, None)["results"])
    assert perfect["fpb"]["f1"] == perfect["fiqasa"]["f1"] == perfect["headlines"]["avg_f1"] == 1.0
    # FinBen's Headlines parser needs exactly "Yes": the markdown answer counts as "No"
    chat = accuracy(ROWS, run(chatty, ROWS, 2, None)["results"])
    assert chat["fpb"]["f1"] == 1.0  # substring match still finds the label
    assert chat["headlines"]["acc"] == 0.5


def test_sweep_sample_is_seeded_and_balanced() -> None:
    rows = [{"task": t, "id": f"{t}{i}"} for t in serving_bench.TASKS for i in range(50)]
    a, b = sweep_sample(rows, 30), sweep_sample(rows, 30)
    assert [r["id"] for r in a] == [r["id"] for r in b]
    per_task = {t: sum(r["task"] == t for r in a) for t in serving_bench.TASKS}
    assert per_task == {"fpb": 10, "fiqasa": 10, "headlines": 10}


class FakeBedrockClient:
    def __init__(self) -> None:
        self.kwargs: dict = {}

    def converse(self, **kwargs: object) -> dict:
        self.kwargs = kwargs
        return {"output": {"message": {"content": [{"text": "Positive"}]}},
                "usage": {"inputTokens": 80, "outputTokens": 3}, "metrics": {"latencyMs": 400},
                "stopReason": "end_turn"}


@pytest.mark.parametrize(("thinking", "extra"), [("disabled", {"thinking": {"type": "disabled"}}),
                                                  ("between_tools", {"thinking": {"type": "between_tools"}}),
                                                  ("model-default", None)])
def test_bedrock_request_shape(thinking: str, extra: dict | None) -> None:
    b = object.__new__(Bedrock)  # skip __init__: no boto3 session
    b.client, b.model = FakeBedrockClient(), "us.anthropic.claude-haiku-5-5"
    b.extra = None if thinking == "model-default" else {"thinking": {"type": thinking}}
    out = b("Q Answer:", 32)
    kw = b.client.kwargs
    assert kw["messages"] == [{"role": "user", "content": [{"text": "Q Answer:"}]}]  # prompt unchanged
    assert kw["inferenceConfig"] == {"maxTokens": 32}
    assert kw.get("additionalModelRequestFields") == extra
    assert out == {"output": "Positive", "in_tokens": 80, "out_tokens": 3, "server_ms": 400, "stop": "end_turn"}


@pytest.mark.parametrize(("text", "expected"), [("**Positive**\n\nThe statement", "Positive"), ("Yes.", "Yes"),
                                                 (" negative", "negative"), ("# No", "No"), ("", ""), (None, "")])
def test_first_word(text: str | None, expected: str) -> None:
    assert first_word(text) == expected


def test_cost_per_1k() -> None:
    api = cost_per_1k({}, 100, 10, {"usd_per_mtok_in": 1.0, "usd_per_mtok_out": 5.0})
    assert api["usd_per_1k_requests"] == pytest.approx(1000 * (100 * 1 + 10 * 5) / 1e6)
    summary = {"sweep": [{"concurrency": 1, "requests_per_s": 10.0}], "full": {"requests_per_s": 100.0}}
    gpu = cost_per_1k(summary, 0, 0, {"usd_per_hour": 3.6})
    assert gpu == pytest.approx({"usd_per_1k_requests_at_1_parallel": 0.1, "usd_per_1k_requests_full_run": 0.01})
    assert cost_per_1k(summary, 0, 0, {}) == {}


def test_rescore_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """serving_bench output folders -> serving_rescore -> comparison.json."""
    monkeypatch.setattr(serving_rescore, "load_rows", lambda: ROWS)
    for name, backend in (("ours", oracle), ("chat", chatty)):
        d = tmp_path / name
        d.mkdir()
        sweep = run(backend, ROWS, 1, d / "sweep_c1.jsonl")
        full = run(backend, ROWS, 2, d / "full_c32.jsonl")
        summary = {"model": name, "region": None, "thinking": None,
                   "sweep": [{k: v for k, v in sweep.items() if k != "results"}],
                   "full": {k: v for k, v in full.items() if k != "results"}}
        (d / "summary.json").write_text(json.dumps(summary))
    prices = {"ours": {"usd_per_hour": 2.0}, "chat": {"usd_per_mtok_in": 1.0, "usd_per_mtok_out": 5.0}}
    out = serving_rescore.main(tmp_path, prices)
    assert json.loads((tmp_path / "comparison.json").read_text()) == json.loads(json.dumps(out))
    assert out["ours"]["accuracy"]["headlines"] == {"strict": 1.0, "first_word": 1.0, "n": 2}
    assert out["chat"]["accuracy"]["headlines"]["strict"] < 1.0
    assert out["chat"]["accuracy"]["headlines"]["first_word"] == 1.0
    assert out["chat"]["tokens_per_request"] == {"in": 12, "out": 9}
    assert set(out["ours"]["cost"]) == {"usd_per_1k_requests_at_1_parallel", "usd_per_1k_requests_full_run"}


@pytest.mark.data
@pytest.mark.usefixtures("finben_available")
def test_cli_against_fake_vllm_server(tmp_path: Path) -> None:
    """`python -m scripts.serving_bench --backend vllm` end to end, against a local stand-in for vLLM's
    /v1/completions that always answers ' positive'."""
    import subprocess
    import sys
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            reply = json.dumps({"choices": [{"text": " positive"}],
                                "usage": {"prompt_tokens": 50, "completion_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        root = Path(__file__).resolve().parents[1]
        subprocess.run([sys.executable, "-m", "scripts.serving_bench", "--backend", "vllm", "--model", "finben",
                        "--base-url", f"http://127.0.0.1:{server.server_port}", "--concurrency", "1", "4",
                        "--limit", "9", "--out", str(tmp_path)], cwd=root, check=True, capture_output=True)
    finally:
        server.shutdown()
    s = json.loads((tmp_path / "summary.json").read_text())
    assert [x["concurrency"] for x in s["sweep"]] == [1, 4]
    assert s["full"]["n"] == 9 and s["full"]["errors"] == 0
    assert s["region"] is None and s["thinking"] is None
    assert set(s["full"]["accuracy"]) == {"fpb", "fiqasa", "headlines"}
    assert {(b["model"], b["temperature"]) for b in seen} == {("finben", 0)}
    assert {b["max_tokens"] for b in seen} == {1024, 32}  # FinBen's per-task limits
    assert (tmp_path / "sweep_c1.jsonl").exists() and (tmp_path / "full_c32.jsonl").exists()
