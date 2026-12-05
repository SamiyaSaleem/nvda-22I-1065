import json
import pytest
from nvda.contract import PREDICTION_KEYS, prediction_payload, validate_prediction_payload

META = {"version": "nvda-v2", "model_sha256": "a" * 64, "trained_through": "2025-03-05"}


def make(prob, **kw):
    args = dict(roll_no="22I-1065", session_id="demo-01", event_id="evt-0007", as_of="2025-03-06",
                target_date="2025-03-07", probability_up=prob, model_meta=META, data_sha256="b" * 64,
                drift_detected=False)
    args.update(kw)
    return prediction_payload(**args)


def test_predicted_envelope_has_exact_keys_and_valid_values():
    p = make(0.63)
    assert list(p) == PREDICTION_KEYS
    assert p["status"] == "PREDICTED" and p["direction"] == "UP" and p["reason_code"] == "OK"
    assert p["schema_version"] == "1.0" and p["symbol"] == "NVDA" and p["roll_no"] == "22I-1065"
    assert validate_prediction_payload(p) == []
    json.dumps(p, allow_nan=False)


@pytest.mark.parametrize("prob,direction", [(0.30, "DOWN"), (0.5, "DOWN"), (0.500001, "UP"), (0.0, "DOWN"),
                                            (1.0, "UP")])
def test_direction_rule(prob, direction):
    assert make(prob)["direction"] == direction


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_probability_rejected(bad):
    with pytest.raises(ValueError):
        make(bad)


def test_abstention_envelope():
    p = make(None, reason_code="INVALID_DATA", data_sha256=None, model_meta=None)
    assert p["status"] == "ABSTAINED" and p["direction"] is None and p["probability_up"] is None
    assert isinstance(p["drift_detected"], bool)
    assert validate_prediction_payload(p) == []
    with pytest.raises(ValueError):
        make(None, reason_code="UNCERTAIN")       

def test_null_data_hash_only_for_invalid_data():
    p = make(None, reason_code="INSUFFICIENT_DATA", data_sha256=None)
    assert "data_sha256 may be null only for INVALID_DATA" in validate_prediction_payload(p)


def test_trained_through_after_as_of_is_refused():
    with pytest.raises(ValueError):
        make(0.6, model_meta={**META, "trained_through": "2025-03-07"})


def test_roll_number_kept_as_string_with_leading_zeros():
    assert make(0.6, roll_no="0012")["roll_no"] == "0012"
