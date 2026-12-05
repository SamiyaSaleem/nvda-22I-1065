import pytest
from nvda.config import ConfigError, load_settings
from nvda.policy import DEFAULT_POLICY, load_policy

def test_offline_needs_no_credentials():
    s = load_settings({"ROLL_NO": "22I-1065", "DATA_MODE": "offline"})
    assert s.data_mode == "offline" and s.market_api_token == ""


@pytest.mark.parametrize("missing", ["MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"])
def test_replay_rejects_missing_credentials(missing):
    env = {"ROLL_NO": "22I-1065", "DATA_MODE": "replay", "MARKET_API_URL": "https://x", "MARKET_API_TOKEN": "t",
           "SESSION_ID": "s"}
    env.pop(missing)
    with pytest.raises(ConfigError, match=missing):
        load_settings(env)


@pytest.mark.parametrize("env,msg", [({"ROLL_NO": ""}, "ROLL_NO"), ({"BARS_LIMIT": "5000"}, "BARS_LIMIT"),
                                     ({"POLL_SECONDS": "-1"}, "POLL_SECONDS"), ({"DATA_MODE": "live"}, "DATA_MODE")])
def test_invalid_values_fail_fast(env, msg):
    base = {"ROLL_NO": "22I-1065"}
    base.update(env)
    with pytest.raises(ConfigError, match=msg):
        load_settings(base)


def test_policy_frozen_in_replay():
    assert load_policy("replay", {"DRIFT_PSI_THRESHOLD": "9"}) == DEFAULT_POLICY
    assert load_policy("offline", {"DRIFT_PSI_THRESHOLD": "0.3"}).psi_threshold == 0.3


def test_redacted_settings_hide_token():
    s = load_settings({"ROLL_NO": "1", "DATA_MODE": "replay", "MARKET_API_URL": "https://x",
                       "MARKET_API_TOKEN": "super-secret", "SESSION_ID": "s"})
    assert "super-secret" not in str(s.redacted())
