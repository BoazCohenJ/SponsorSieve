from sponsorsieve.cli import fmt, keep_ranges
from sponsorsieve.transcribe import sentences


class W:
    def __init__(self, word, start, end):
        self.word, self.start, self.end = word, start, end


def test_keep_ranges_cuts_ads_and_keeps_the_tail():
    ads = [{"start": 60, "end": 90}, {"start": 0, "end": 10}, {"start": 85, "end": 120}]
    assert keep_ranges(ads) == [(10, 60), (120, None)]
    assert keep_ranges([]) == [(0.0, None)]


def test_fmt():
    assert fmt(75) == "1:15" and fmt(3725) == "1:02:05"


def test_sentences_split_on_punctuation_and_gaps():
    words = [W(" Hi", 0, 0.3), W(" out", 0.3, 0.6), W(" there.", 0.6, 1), W(" Ok.", 1.1, 1.2),
             W(" Next", 1.3, 1.5), W(" one", 5, 5.5)]
    segs = sentences(words)
    assert [s["text"] for s in segs] == ["Hi out there.", "Ok. Next", "one"]  # 3+ words per sentence
    assert segs[0]["start"] == 0 and segs[0]["end"] == 1


def test_detect_returns_segment_ids():
    from sponsorsieve.detector import Detector

    det = Detector.__new__(Detector)  # skip model loading; probabilities are passed in
    segs = [{"id": 10 + i, "start": i * 10.0, "end": i * 10.0 + 10, "text": "x"} for i in range(8)]
    probs = [[1, 0, 0]] * 2 + [[0, 1, 0]] * 4 + [[1, 0, 0]] * 2
    ads = det.detect(segs, probs=probs)
    assert [(a["start"], a["end"], a["segment_ids"]) for a in ads] == [(20.0, 60.0, [12, 13, 14, 15])]
    plain = det.detect([{k: v for k, v in s.items() if k != "id"} for s in segs], probs=probs)
    assert "segment_ids" not in plain[0]


def test_load_segments_with_bom_unsorted_and_bad_files(tmp_path):
    import json

    import pytest

    from sponsorsieve.cli import load_segments

    p = tmp_path / "t.json"
    p.write_text(json.dumps({"segments": [{"start": 5, "end": 9, "text": "b"}, {"start": 0, "end": 5, "text": "a"}]}),
                 encoding="utf-8-sig")
    assert [s["text"] for s in load_segments(p, "x")] == ["a", "b"]
    for bad in ("{}", "[1]", "nope", '{"segments": null}'):
        p.write_text(bad)
        with pytest.raises(SystemExit):
            load_segments(p, "x")


def test_clean_checks_before_transcribing(tmp_path, monkeypatch):
    import pytest

    from sponsorsieve import cli

    monkeypatch.setattr(cli, "load_segments", lambda *a: pytest.fail("transcribed first"))
    src = tmp_path / "e.mp3"
    src.write_bytes(b"x")
    for out in (tmp_path / "missing" / "o.mp3", src, tmp_path / "noext"):
        with pytest.raises(SystemExit):
            cli.main(["clean", str(src), "-o", str(out)])
    with pytest.raises(SystemExit):
        cli.main(["detect", str(tmp_path / "gone.mp3")])


def test_cut_drops_stale_chapters(tmp_path):
    import json
    import shutil
    import subprocess

    import pytest

    from sponsorsieve.cli import cut

    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("needs ffmpeg")
    meta = tmp_path / "m.txt"
    meta.write_text(";FFMETADATA1\ntitle=Ep\n[CHAPTER]\nTIMEBASE=1/1\nSTART=0\nEND=10\ntitle=A\n"
                    "[CHAPTER]\nTIMEBASE=1/1\nSTART=10\nEND=30\ntitle=B\n")
    src, dst = tmp_path / "s.mp3", tmp_path / "d.mp3"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=duration=30", "-i", str(meta),
                    "-map_metadata", "1", str(src)], check=True)
    cut(src, dst, [{"start": 5, "end": 15}])
    out = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_chapters", "-show_format", "-of", "json", str(dst)],
                                    check=True, capture_output=True, text=True).stdout)
    assert out["chapters"] == [] and out["format"]["tags"]["title"] == "Ep"
    assert abs(float(out["format"]["duration"]) - 20) < 0.3


def test_server_answers_bad_input_and_model_errors():
    import http.client
    import json
    import socket
    import threading
    import time

    from sponsorsieve.server import serve

    class Det:
        def segment_probs(self, segs):
            if segs and segs[0]["text"] == "boom":
                raise RuntimeError("boom")
            return [[1.0, 0.0, 0.0] for _ in segs]

        def detect(self, segs, **k):
            return []

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    threading.Thread(target=serve, args=(Det(), "127.0.0.1", port), daemon=True).start()
    time.sleep(0.5)

    def post(body, **headers):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("POST", "/v1/detect", body, headers)
        return c.getresponse().status

    seg = {"start": 0, "end": 1, "text": "hi"}
    assert post(json.dumps({"segments": [seg]})) == 200
    assert post(json.dumps({"segments": [{**seg, "text": "boom"}]})) == 500
    assert post(json.dumps({"segments": [{**seg, "start": float("nan")}]})) == 400
    assert post("[]") == 400
    assert post("{}", **{"Content-Length": "abc"}) == 400
