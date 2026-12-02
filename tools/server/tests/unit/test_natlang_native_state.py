import hashlib
import json
import os
import re
import struct
from pathlib import Path

import pytest
import requests
from utils import *

# Native states on a natlang GGUF (its native identity, role markers and producer adapter: natlang's export/native_gguf.py).
NATLANG_GGUF = os.environ.get("LLAMA_NATLANG_GGUF")
pytestmark = pytest.mark.skipif(not NATLANG_GGUF, reason="set LLAMA_NATLANG_GGUF to a natlang GGUF export")
server = ServerPreset.tinyllama2()

# A produce span is stored with producer_kind "span" (natlang model/state_block.py), and a state of this server's identity
# with producer_kind "text" or "span" (no adapter binding, no derivation) is read as its own tokens inline where the part
# stands, with no consume markers: receipt mode in-context-text, recorded by the RL capture as tokens (natlang
# serve/engine.py reads_in_context). NATLANG_NEURALESE_SPAN_IN_CONTEXT=0 splices it as stored. A request's
# x_natlang_producer_kind "capture" stores its span as a capture (a reply captured in its own context), which splices
# as stored unless NATLANG_NEURALESE_CAPTURE_IN_CONTEXT=1.


@pytest.fixture(autouse=True)
def create_server(monkeypatch):
    global server
    monkeypatch.delenv("NATLANG_NEURALESE_SPAN_IN_CONTEXT", raising=False)
    monkeypatch.delenv("NATLANG_NEURALESE_TEXT_IN_CONTEXT", raising=False)
    monkeypatch.delenv("NATLANG_NEURALESE_CAPTURE_IN_CONTEXT", raising=False)
    monkeypatch.delenv("NATLANG_LLAMA_NATIVE_WRITE", raising=False)
    monkeypatch.delenv("NATLANG_CAPTURE_SELECT_IN_REASONING", raising=False)
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = NATLANG_GGUF
    server.jinja = True
    server.n_ctx = 2048
    server.n_slots = 1


def produce(**extra):
    info = server.make_request("GET", "/v1/neuralese/info")
    assert info.status_code == 200, info.body
    assert "in-context-text" in info.body["native_state"]["consumption_modes"]
    assert "native.producer-kind.capture" in info.body["capabilities"]
    po, pc = info.body["native_state"]["role_marker_ids"][:2]
    grammar = f'root ::= "Billing: " <[{po}]> " refund request for order 4411" <[{pc}]> " done"'
    res = server.make_request("POST", "/v1/chat/completions", data={
        "messages": [{"role": "user", "content": "Summarize the ticket."}], "max_tokens": 40, "temperature": 0,
        "grammar": grammar, **extra})
    assert res.status_code == 200, res.body
    return res.body["native_state"]["blocks"][0]["id"], info.body["native_state"]["role_marker_ids"]


def stored_token_ids(sid):
    body = requests.get(server.make_url(f"/v1/neuralese/native-states/{sid}")).content
    (size,) = struct.unpack("<Q", body[:8])
    header = json.loads(body[8:8 + size])
    start, end = header["token_ids"]["data_offsets"]
    data = body[8 + size + start:8 + size + end]
    return list(struct.unpack(f"<{len(data) // 8}q", data))


def consume(sid, **extra):
    return server.make_request("POST", "/v1/chat/completions", data={
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Which order is this about? "},
                                                  {"type": "native_state", "id": sid}]}],
        "max_tokens": 4, "temperature": 1.0, "seed": 7, **extra})


def test_a_produce_span_carries_producer_kind_span():
    server.start()
    sid, _ = produce()
    meta = server.make_request("GET", f"/v1/neuralese/native-states/{sid}/meta")
    assert meta.status_code == 200, meta.body
    assert meta.body["producer_kind"] == "span"
    assert "derivation" not in meta.body and "adapter_binding" not in meta.body


def test_a_produce_span_is_read_in_context():
    server.start()
    sid, markers = produce()
    ids = stored_token_ids(sid)
    assert ids
    res = consume(sid, x_natlang_rl_capture=True, top_p=0.95)
    assert res.status_code == 200, res.body
    imports = res.body["native_state"]["imports"]
    assert imports == [{"id": sid, "mode": "in-context-text", "observed_native_state_id": sid}]
    prompt = res.body["x_natlang_rl_capture"]["prompt"]
    assert all(segment["kind"] == "tokens" for segment in prompt)
    tokens = [t for segment in prompt for t in segment["token_ids"]]
    assert not set(markers[2:]) & set(tokens), "no consume markers around an in-context read"
    assert any(tokens[i:i + len(ids)] == ids for i in range(len(tokens))), "the state's own tokens inline"


def test_the_span_opt_out_splices_as_stored(monkeypatch):
    monkeypatch.setenv("NATLANG_NEURALESE_SPAN_IN_CONTEXT", "0")
    server.start()
    sid, _ = produce()
    res = consume(sid, x_natlang_rl_capture=True, top_p=0.95)
    assert res.status_code == 200, res.body
    assert [item["mode"] for item in res.body["native_state"]["imports"]] == ["exact-native-state"]
    prompt = res.body["x_natlang_rl_capture"]["prompt"]
    assert [segment["id"] for segment in prompt if segment["kind"] == "native_state"] == [sid]


def test_the_text_opt_out_leaves_spans_in_context(monkeypatch):
    monkeypatch.setenv("NATLANG_NEURALESE_TEXT_IN_CONTEXT", "0")
    server.start()
    sid, _ = produce()
    res = consume(sid)
    assert res.status_code == 200, res.body
    assert [item["mode"] for item in res.body["native_state"]["imports"]] == ["in-context-text"]


def test_a_capture_request_stores_producer_kind_capture_and_splices_it():
    server.start()
    sid, _ = produce(x_natlang_producer_kind="capture")
    meta = server.make_request("GET", f"/v1/neuralese/native-states/{sid}/meta")
    assert meta.status_code == 200, meta.body
    assert meta.body["producer_kind"] == "capture"
    span_id, _ = produce()
    assert span_id != sid, "the kind is part of the content id"
    res = consume(sid, x_natlang_rl_capture=True, top_p=0.95)
    assert res.status_code == 200, res.body
    assert [item["mode"] for item in res.body["native_state"]["imports"]] == ["exact-native-state"]
    prompt = res.body["x_natlang_rl_capture"]["prompt"]
    assert [segment["id"] for segment in prompt if segment["kind"] == "native_state"] == [sid]


def test_the_capture_opt_in_reads_it_in_context(monkeypatch):
    monkeypatch.setenv("NATLANG_NEURALESE_CAPTURE_IN_CONTEXT", "1")
    server.start()
    sid, _ = produce(x_natlang_producer_kind="capture")
    res = consume(sid)
    assert res.status_code == 200, res.body
    assert [item["mode"] for item in res.body["native_state"]["imports"]] == ["in-context-text"]


def test_an_unknown_producer_kind_is_refused():
    server.start()
    res = server.make_request("POST", "/v1/chat/completions", data={
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "x_natlang_producer_kind": "text"})
    assert res.status_code == 400, res.body


STATE_ID_RE = re.compile(r"^nzs1_[a-z2-7]{52}$")


def tokenize(text, special=False):
    res = server.make_request("POST", "/tokenize", data={"content": text, "add_special": False, "parse_special": special})
    assert res.status_code == 200, res.body
    return [t["id"] if isinstance(t, dict) else t for t in res.body["tokens"]]


def apply_template(messages, **extra):
    res = server.make_request("POST", "/apply-template", data={"messages": messages, **extra})
    assert res.status_code == 200, res.body
    return res.body["prompt"]


def validate_source_capture(result, expected_text, markers):
    sid = result["id"]
    assert STATE_ID_RE.fullmatch(sid), sid
    assert result["source_text"] == expected_text
    assert result["source_text_sha256"] == hashlib.sha256(expected_text.encode("utf-8")).hexdigest()
    sc = result["source_capture"]
    assert sc["adapter_binding"] is None
    meta = result["native_state"]
    for key in ("architecture", "checkpoint_sha256", "tokenizer_fingerprint", "embedding_weight_sha256"):
        assert sc["policy"][key] == meta[key]
    own, roles = [], []
    for seg in sc["segments"]:
        if seg["kind"] == "tokens":
            assert len(seg["token_ids"]) == len(seg["producing"])
            own.extend(seg["token_ids"])
            roles.extend(seg["producing"])
        else:
            assert seg["kind"] == "native_state"
            assert STATE_ID_RE.fullmatch(seg["id"])
            assert "token_count" in seg and "native_identity" in seg
    start, stop = sc["payload_start"], sc["payload_stop"]
    ids = stored_token_ids(sid)
    assert stop - start == len(ids)
    # When no native_state imports exist, own indices match positions directly (ts-host native-state-client.ts validateSource)
    if all(seg["kind"] == "tokens" for seg in sc["segments"]):
        assert own[start - 1] == markers[0] and roles[start - 1] is False
        assert own[stop] == markers[1] and roles[stop] is False
        assert own[start:stop] == ids
        assert all(roles[start:stop])


def test_info_advertises_native_write_and_capture_capabilities():
    server.start()
    info = server.make_request("GET", "/v1/neuralese/info")
    assert info.status_code == 200, info.body
    caps = info.body["capabilities"]
    assert "native.text-write" in caps
    assert "native.text-write.context" in caps
    assert "native.capture" in caps


def test_native_write_opt_out_disables_capabilities_and_endpoints(monkeypatch):
    monkeypatch.setenv("NATLANG_LLAMA_NATIVE_WRITE", "0")
    server.start()
    info = server.make_request("GET", "/v1/neuralese/info")
    assert info.status_code == 200, info.body
    caps = info.body["capabilities"]
    assert "native.text-write" not in caps
    assert "native.text-write.context" not in caps
    assert "native.capture" not in caps
    res_w = server.make_request("POST", "/v1/neuralese/native-states/write-text", data={"text": "hello"})
    assert res_w.status_code == 400, res_w.body
    assert "neuralese-native-write-unavailable" in res_w.body["error"]["message"]
    res_c = server.make_request("POST", "/v1/neuralese/native-states/capture", data={
        "prompt_token_ids": [1], "reply_token_ids": [2]})
    assert res_c.status_code == 400, res_c.body
    assert "neuralese-native-write-unavailable" in res_c.body["error"]["message"]


def test_write_text_program_guidance_and_memetic_binding_roundtrip(tmp_path):
    server.start()
    info = server.make_request("GET", "/v1/neuralese/info")
    assert info.status_code == 200, info.body
    markers = info.body["native_state"]["role_marker_ids"]

    text = "Always inspect the repository tests before editing code."
    res = server.make_request("POST", "/v1/neuralese/native-states/write-text", data={
        "text": text,
        "type": "Neuralese<ProgramGuidance>",
    })
    assert res.status_code == 201, res.body
    validate_source_capture(res.body, text, markers)
    assert res.body["native_state"]["producer_kind"] == "span"
    assert res.body["native_state"]["type"] == "Neuralese<ProgramGuidance>"

    sid = res.body["id"]
    meta = server.make_request("GET", f"/v1/neuralese/native-states/{sid}/meta")
    assert meta.status_code == 200, meta.body
    assert meta.body["id"] == sid
    assert meta.body["text"] == text
    assert meta.body["producer_kind"] == "span"

    # Download bytes (as memetic_workspace.guidance_binding does) and verify PUT round-trip + chat consumption
    raw = requests.get(server.make_url(f"/v1/neuralese/native-states/{sid}")).content
    assert len(raw) > 64
    put_res = requests.put(server.make_url(f"/v1/neuralese/native-states/{sid}"), data=raw,
                           headers={"content-type": "application/octet-stream"})
    assert put_res.status_code == 201, put_res.text

    chat = consume(sid, x_natlang_rl_capture=True, top_p=0.95)
    assert chat.status_code == 200, chat.body
    assert chat.body["native_state"]["imports"] == [{"id": sid, "mode": "in-context-text", "observed_native_state_id": sid}]

    # Verify exact memetic_workspace.guidance_binding flow directly if natlang is available on PYTHONPATH or via HTTP contract
    out_file = tmp_path / "states" / f"{sid}.safetensors"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_bytes(raw)
    assert out_file.stat().st_size == len(raw)


def test_write_text_empty_string_produces_valid_empty_state():
    server.start()
    info = server.make_request("GET", "/v1/neuralese/info")
    markers = info.body["native_state"]["role_marker_ids"]

    res = server.make_request("POST", "/v1/neuralese/native-states/write-text", data={"text": ""})
    assert res.status_code == 201, res.body
    validate_source_capture(res.body, "", markers)
    assert stored_token_ids(res.body["id"]) == []
    assert res.body["source_capture"]["payload_start"] == res.body["source_capture"]["payload_stop"]


def test_write_text_with_producing_context_and_think_close():
    server.start()
    info = server.make_request("GET", "/v1/neuralese/info")
    markers = info.body["native_state"]["role_marker_ids"]

    # 1) With messages + chat_template_kwargs
    res_msg = server.make_request("POST", "/v1/neuralese/native-states/write-text", data={
        "text": "Order 4411 approved",
        "messages": [{"role": "user", "content": "Process order 4411."}],
        "chat_template_kwargs": {"enable_thinking": False},
    })
    assert res_msg.status_code == 201, res_msg.body
    validate_source_capture(res_msg.body, "Order 4411 approved", markers)

    # 2) With prompt_token_ids ending in <think> and unclosed reply -> closes </think> before produce_open
    think_open = tokenize("<think>", special=True)[0]
    think_close = tokenize("</think>", special=True)[0]
    prompt_text = apply_template([{"role": "user", "content": "Think about 4411."}],
                                 chat_template_kwargs={"enable_thinking": True})
    prompt_ids = tokenize(prompt_text, special=True)
    if prompt_ids[-1] != think_open:
        prompt_ids.append(think_open)
    reply_ids = tokenize("checking order", special=False)
    res_ctx = server.make_request("POST", "/v1/neuralese/native-states/write-text", data={
        "text": "Order 4411 verified",
        "prompt_token_ids": prompt_ids,
        "reply_token_ids": reply_ids,
    })
    assert res_ctx.status_code == 201, res_ctx.body
    validate_source_capture(res_ctx.body, "Order 4411 verified", markers)
    prefix_tokens = res_ctx.body["source_capture"]["segments"][0]["token_ids"]
    assert prefix_tokens[-2:] == [think_close, markers[0]]


def test_write_text_context_overflow_falls_back_to_default_frame():
    server.start()
    info = server.make_request("GET", "/v1/neuralese/info")
    markers = info.body["native_state"]["role_marker_ids"]
    # Oversized prompt_token_ids (> n_ctx=2048) falls back to text_producer_messages(text)
    res = server.make_request("POST", "/v1/neuralese/native-states/write-text", data={
        "text": "Fallback guidance note",
        "prompt_token_ids": [1] * 2100,
        "reply_token_ids": [],
    })
    assert res.status_code == 201, res.body
    validate_source_capture(res.body, "Fallback guidance note", markers)


def test_capture_reply_select_and_prompt_segments():
    server.start()
    info = server.make_request("GET", "/v1/neuralese/info")
    markers = info.body["native_state"]["role_marker_ids"]
    co, cc = markers[2], markers[3]
    think_open = tokenize("<think>", special=True)[0]
    think_close = tokenize("</think>", special=True)[0]
    im_end = tokenize("<|im_end|>", special=True)[0]

    prompt_text = apply_template([{"role": "user", "content": "Summarize ticket 4411."}],
                                 chat_template_kwargs={"enable_thinking": True})
    prompt_ids = tokenize(prompt_text, special=True)
    reasoning_ids = tokenize("Draft: order 4411 needs refund.", special=False)
    answer_ids = tokenize('{"note":"order 4411 needs refund"}', special=False)
    reply_ids = reasoning_ids + [think_close] + answer_ids + [im_end]

    # 1) Full content capture (after </think>, before <|im_end|>)
    res_full = server.make_request("POST", "/v1/neuralese/native-states/capture", data={
        "prompt_token_ids": prompt_ids,
        "reply_token_ids": reply_ids,
        "type": "Neuralese<Summary>",
    })
    assert res_full.status_code == 201, res_full.body
    validate_source_capture(res_full.body, '{"note":"order 4411 needs refund"}', markers)
    assert res_full.body["native_state"]["producer_kind"] == "capture"
    assert res_full.body["native_state"]["type"] == "Neuralese<Summary>"
    cap_id = res_full.body["id"]

    # Captured state splices as exact-native-state in chat completions
    chat = consume(cap_id, x_natlang_rl_capture=True, top_p=0.95)
    assert chat.status_code == 200, chat.body
    assert [item["mode"] for item in chat.body["native_state"]["imports"]] == ["exact-native-state"]

    # 2) Selected span: ignores duplicate "order 4411 needs refund" inside <think>
    res_sel = server.make_request("POST", "/v1/neuralese/native-states/capture", data={
        "prompt_token_ids": prompt_ids,
        "reply_token_ids": reply_ids,
        "select": "order 4411 needs refund",
    })
    assert res_sel.status_code == 201, res_sel.body
    assert "order 4411 needs refund" in res_sel.body["source_text"]
    assert res_sel.body["native_state"]["producer_kind"] == "capture"
    validate_source_capture(res_sel.body, res_sel.body["source_text"], markers)

    # 3) Capture with prompt_segments importing cap_id between consume_open and consume_close
    seg_prompt = [
        {"kind": "tokens", "token_ids": prompt_ids[:4] + [co]},
        {"kind": "native_state", "id": cap_id},
        {"kind": "tokens", "token_ids": [cc] + prompt_ids[4:]},
    ]
    res_seg = server.make_request("POST", "/v1/neuralese/native-states/capture", data={
        "prompt_segments": seg_prompt,
        "reply_token_ids": reply_ids,
    })
    assert res_seg.status_code == 201, res_seg.body
    assert res_seg.body["native_state"]["producer_kind"] == "capture"
    segs = res_seg.body["source_capture"]["segments"]
    assert [s["id"] for s in segs if s["kind"] == "native_state"] == [cap_id]
    assert res_seg.body["source_capture"]["payload_stop"] - res_seg.body["source_capture"]["payload_start"] == len(answer_ids)

    # 4) Validation errors
    unclosed_prompt = prompt_ids if prompt_ids[-1] == think_open else prompt_ids + [think_open]
    res_unclosed = server.make_request("POST", "/v1/neuralese/native-states/capture", data={
        "prompt_token_ids": unclosed_prompt,
        "reply_token_ids": reasoning_ids,
    })
    assert res_unclosed.status_code == 400, res_unclosed.body
    assert "reasoning" in res_unclosed.body["error"]["message"]

    res_missing_sel = server.make_request("POST", "/v1/neuralese/native-states/capture", data={
        "prompt_token_ids": prompt_ids,
        "reply_token_ids": reply_ids,
        "select": "not present anywhere",
    })
    assert res_missing_sel.status_code == 400, res_missing_sel.body

    res_bad_write = server.make_request("POST", "/v1/neuralese/native-states/write-text", data={"text": 123})
    assert res_bad_write.status_code == 400, res_bad_write.body

    res_bad_adapters = server.make_request("POST", "/v1/neuralese/native-states/write-text", data={
        "text": "hi", "adapters": ["nnt1_abc"]})
    assert res_bad_adapters.status_code == 400, res_bad_adapters.body


def test_capture_from_messages_text_reasoning_without_token_ids():
    server.start()
    info = server.make_request("GET", "/v1/neuralese/info")
    assert info.status_code == 200, info.body
    markers = info.body["native_state"]["role_marker_ids"]
    think_close = tokenize("</think>", special=True)[0]

    messages = [{"role": "user", "content": "Summarize ticket 4411."}]
    reasoning = "Draft: order 4411 needs refund."
    text = '{"note":"order 4411 needs refund"}'

    # 1) Full content capture from messages + reasoning + text (no token IDs)
    res_full = server.make_request("POST", "/v1/neuralese/native-states/capture", data={
        "messages": messages,
        "reasoning": reasoning,
        "text": text,
        "chat_template_kwargs": {"enable_thinking": True},
        "type": "Neuralese<Summary>",
    })
    assert res_full.status_code == 201, res_full.body
    validate_source_capture(res_full.body, text, markers)
    assert res_full.body["native_state"]["producer_kind"] == "capture"
    assert res_full.body["native_state"]["type"] == "Neuralese<Summary>"
    prefix_tokens = res_full.body["source_capture"]["segments"][0]["token_ids"]
    assert prefix_tokens[res_full.body["source_capture"]["payload_start"] - 2] == think_close

    # 2) Selected span from messages + reasoning + text + select (ignores duplicate in reasoning)
    res_sel = server.make_request("POST", "/v1/neuralese/native-states/capture", data={
        "messages": messages,
        "reasoning": reasoning,
        "text": text,
        "chat_template_kwargs": {"enable_thinking": True},
        "select": "order 4411 needs refund",
    })
    assert res_sel.status_code == 201, res_sel.body
    assert "order 4411 needs refund" in res_sel.body["source_text"]
    assert res_sel.body["native_state"]["producer_kind"] == "capture"
    validate_source_capture(res_sel.body, res_sel.body["source_text"], markers)

    # 3) enable_thinking: False -> tokenizes text alone without inserting a second </think>
    nothink_prompt = tokenize(apply_template(messages, chat_template_kwargs={"enable_thinking": False}), special=True)
    res_nothink = server.make_request("POST", "/v1/neuralese/native-states/capture", data={
        "messages": messages,
        "text": "Order 4411 summary",
        "chat_template_kwargs": {"enable_thinking": False},
    })
    assert res_nothink.status_code == 201, res_nothink.body
    validate_source_capture(res_nothink.body, "Order 4411 summary", markers)
    assert res_nothink.body["native_state"]["producer_kind"] == "capture"
    nothink_tokens = res_nothink.body["source_capture"]["segments"][0]["token_ids"]
    assert nothink_tokens.count(think_close) == nothink_prompt.count(think_close)
    assert nothink_tokens[-3:-1] != [think_close, think_close]

    # 4) messages + text without reasoning on a thinking prompt -> closes </think> automatically
    res_no_reason = server.make_request("POST", "/v1/neuralese/native-states/capture", data={
        "messages": messages,
        "text": "Order 4411 concise summary",
        "chat_template_kwargs": {"enable_thinking": True},
    })
    assert res_no_reason.status_code == 201, res_no_reason.body
    validate_source_capture(res_no_reason.body, "Order 4411 concise summary", markers)
    assert res_no_reason.body["native_state"]["producer_kind"] == "capture"

    # 5) Fail fast with 400 when neither token IDs nor messages+text are provided
    for bad_body in [
        {},
        {"messages": messages},
        {"text": "only text"},
        {"messages": [], "text": "empty messages"},
    ]:
        res_bad = server.make_request("POST", "/v1/neuralese/native-states/capture", data=bad_body)
        assert res_bad.status_code == 400, (bad_body, res_bad.body)
        assert "neuralese-native-capture" in res_bad.body["error"]["message"]

