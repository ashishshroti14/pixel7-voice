from score_eval import normalize_for_wer, punctuation_f1, score_run, select_winner


def test_normalize_and_punctuation():
    assert normalize_for_wer("Hello, World! Test-123.") == "hello world test 123"
    assert punctuation_f1("Hello, world.", "Hello, world.") == 1.0
    assert punctuation_f1("Hello, world.", "Hello world") == 0.0


def test_gate_and_exception_selection():
    manifest = [
        {"id": "h1", "bucket": "human_clean", "reference": "The quick brown fox jumps."},
        {"id": "i1", "bucket": "indian_en", "reference": "Please check the server logs."},
        {"id": "t1", "bucket": "tech_tts", "reference": "Run pytest on the module."},
        {"id": "s1", "bucket": "silence", "reference": ""},
    ]

    moonshine = {
        "model": "moonshine-v2-medium",
        "backend": "ort-int8",
        "is_streaming": True,
        "has_punctuation": True,
        "clips": [
            {"id": "h1", "text": "The quick brown fox jumps."},
            {"id": "i1", "text": "Please check the server log."},  # 1 error / 5 words
            {"id": "t1", "text": "Run pytest on the module."},
            {"id": "s1", "text": ""},
        ],
        "summary": {
            "ttfw_p50_ms": 140.0,
            "chunk_p50_ms": 38.0,
            "chunk_p95_ms": 62.0,
            "finalization_p50_ms": 95.0,
            "rtf": 0.14,
            "peak_rss_mb": 290.0,
            "thermal_slowdown_pct": 4.2,
        },
    }

    parakeet_heavy = {
        "model": "parakeet-tdt-0.6b-v2",
        "backend": "ort-int8",
        "is_streaming": False,
        "has_punctuation": True,
        "clips": [
            {"id": "h1", "text": "The quick brown fox jumps."},
            {"id": "i1", "text": "Please check the server logs."},  # 0 errors -> 10% better on human+indian
            {"id": "t1", "text": "Run pytest on the module."},
            {"id": "s1", "text": ""},
        ],
        "summary": {
            "ttfw_p50_ms": 220.0,
            "chunk_p50_ms": 180.0,
            "chunk_p95_ms": 210.0,
            "finalization_p50_ms": 210.0,
            "rtf": 0.12,
            "peak_rss_mb": 640.0,  # in 450-700MB exception band
            "thermal_slowdown_pct": 6.0,
        },
    }

    s_moon = score_run(manifest, moonshine)
    s_para = score_run(manifest, parakeet_heavy)
    assert s_moon["gates"]["passes_primary"] is True
    assert s_para["gates"]["ram_primary_ok"] is False
    assert s_para["gates"]["ram_exception_eligible"] is True
    # Parakeet beats Moonshine by 10% (>1.5%) on human+Indian -> wins exception rule
    assert select_winner([s_moon, s_para])["model"] == "parakeet-tdt-0.6b-v2"

    # If Moonshine has 0 errors too, Moonshine wins primary cleanly
    moonshine["clips"][1]["text"] = "Please check the server logs."
    s_moon2 = score_run(manifest, moonshine)
    assert select_winner([s_moon2, s_para])["model"] == "moonshine-v2-medium"


def test_silence_hallucination_fails_gate():
    manifest = [{"id": "s1", "bucket": "silence", "reference": ""}]
    run = {
        "model": "hallucinator",
        "backend": "ort",
        "is_streaming": True,
        "has_punctuation": True,
        "clips": [{"id": "s1", "text": "Thank you for watching."}],
        "summary": {"chunk_p95_ms": 50.0, "rtf": 0.1, "peak_rss_mb": 200.0, "thermal_slowdown_pct": 1.0},
    }
    scored = score_run(manifest, run)
    assert scored["gates"]["silence_ok"] is False
    assert scored["gates"]["passes_primary"] is False
