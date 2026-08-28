from turboquant_mlx.plugins.cache_plugin import (
    _is_mistral_repo,
    _looks_like_mistral_tool_prefix,
    _parse_mistral_tool_text,
    _resolve_mistral_tool_name,
)


def test_parse_mistral_tool_text_with_args_token():
    parsed = _parse_mistral_tool_text(
        'sessions_spawn[ARGS]{"task": "review PR 107", "label": "review"}'
    )
    assert parsed is not None
    assert parsed[0]["name"] == "sessions_spawn"
    assert parsed[0]["arguments"]["task"] == "review PR 107"


def test_parse_mistral_tool_text_without_args_token():
    parsed = _parse_mistral_tool_text('exec{"command": "gh pr diff 107"}')
    assert parsed is not None
    assert parsed[0]["name"] == "exec"
    assert parsed[0]["arguments"]["command"] == "gh pr diff 107"


def test_parse_mistral_tool_text_rejects_plain_prose():
    assert _parse_mistral_tool_text("Here is the review for PR 107.") is None
    assert _parse_mistral_tool_text("sessions_spawn without json") is None


def test_parse_mistral_tool_text_remaps_truncated_hyphen_name():
    tools = [
        {
            "type": "function",
            "function": {"name": "mcp-email-server__list_emails_metadata"},
        }
    ]
    parsed = _parse_mistral_tool_text(
        'server__list_emails_metadata{"limit": 5}',
        tools,
    )
    assert parsed[0]["name"] == "mcp-email-server__list_emails_metadata"
    assert _resolve_mistral_tool_name("reviewer", ["github-code-reviewer"]) == (
        "github-code-reviewer"
    )


def test_looks_like_mistral_tool_prefix():
    assert _looks_like_mistral_tool_prefix("sessions_spawn")
    assert _looks_like_mistral_tool_prefix("sessions_spawn[ARGS]")
    assert _looks_like_mistral_tool_prefix('sessions_spawn[ARGS]{"task":')
    assert _looks_like_mistral_tool_prefix("exec{")
    assert not _looks_like_mistral_tool_prefix("Hello, here is a review.")
    assert not _looks_like_mistral_tool_prefix("")


def test_mistral_repo_gate_skips_nemotron():
    assert _is_mistral_repo(
        "mlx-community/mistralai_Devstral-Small-2-24B-Instruct-2512-MLX-4Bit"
    )
    assert not _is_mistral_repo(
        "mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit"
    )
