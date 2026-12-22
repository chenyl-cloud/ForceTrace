import pytest


def test_blind_packet_hides_ids_and_omits_untrusted_notes():
    from scripts.review_packet import page_data

    rec = {
        "user_input": "检查 EX10",
        "answer": {
            "summary": "请复核 EX10。",
            "assessments": [],
            "limitation": "原因不确定。",
            "next_step": "检查原始记录。",
        },
        "calls": [
            {
                "tool": "read_window",
                "success": True,
                "code": "ok",
                "output_summary": {
                    "event_id": "EX10",
                    "points": 5,
                    "quality": "complete",
                    "fetched_points": 5,
                    "untrusted_note": "hidden",
                    "window_ref": "sensitive",
                    "summary": {"Fx": {"min": 0, "max": 1, "delta": 1}},
                },
            }
        ],
        "source": "forbidden",
        "drafts": [],
    }
    item = page_data([rec])
    for text in ("EX10", "hidden", "sensitive", "forbidden"):
        assert text not in str(item)
    assert len(item["claims"]) == 3
    with pytest.raises(ValueError):
        page_data([{**rec, "answer": None}])
