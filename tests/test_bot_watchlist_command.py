"""Feishu watchlist setup and access checks through the bot dispatcher."""

import asyncio
import os
from unittest.mock import patch

import pytest

from bot.commands.watchlist import GitHubActionsClient, WatchlistCommand
from bot.dispatcher import CommandDispatcher
from bot.models import BotMessage, ChatType


def _message(content="/自选"):
    return BotMessage(
        platform="feishu",
        message_id="m1",
        user_id="ou_caller",
        user_name="tester",
        chat_id="c1",
        chat_type=ChatType.PRIVATE,
        content=content,
    )


@pytest.fixture
def dispatcher(monkeypatch):
    for key in ("WATCHLIST_GITHUB_TOKEN", "GITHUB_PAT", "GITHUB_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("STOCK_LIST", "LOCAL_ONLY")
    dispatcher = CommandDispatcher()
    dispatcher.register(WatchlistCommand())
    return dispatcher


def test_first_run_shows_caller_id_and_both_setup_steps(dispatcher):
    with patch.object(GitHubActionsClient, "from_env") as get_client:
        reply = dispatcher.dispatch(_message())

    assert "ou_caller" in reply.text
    assert "BOT_ADMIN_USERS" in reply.text
    assert "WATCHLIST_GITHUB_TOKEN" in reply.text
    assert "LOCAL_ONLY" not in reply.text
    get_client.assert_not_called()


@pytest.mark.parametrize(
    "content",
    [
        "/自选", "/自选股 查看", "/watchlist set AAPL", "/自选 AAPL",
        "关注 添加 AAPL", "/watch remove AAPL", "/自选 run", "/自选 分析",
    ],
)
def test_non_admin_cannot_access_watchlist_or_dispatch_workflow(dispatcher, monkeypatch, content):
    dispatcher.add_admin("ou_other_admin")
    monkeypatch.setenv("WATCHLIST_GITHUB_TOKEN", "test-secret")
    with (
        patch.object(GitHubActionsClient, "from_env") as get_client,
        patch("bot.commands.watchlist.resolve_name_to_code") as resolve,
    ):
        reply = dispatcher.dispatch(_message(content))

    assert "管理员权限" in reply.text
    assert "ou_caller" in reply.text
    assert "ou_other_admin" not in reply.text
    assert "test-secret" not in reply.text
    assert "WATCHLIST_GITHUB_TOKEN" not in reply.text
    assert os.environ["STOCK_LIST"] == "LOCAL_ONLY"
    get_client.assert_not_called()
    resolve.assert_not_called()


@pytest.mark.parametrize("content", ["/自选", "/自选 add BTC", "/自选 run"])
def test_admin_missing_token_gets_setup_instead_of_local_fallback(dispatcher, monkeypatch, content):
    dispatcher.add_admin("ou_caller")
    monkeypatch.setenv("WATCHLIST_GITHUB_TOKEN", "  ")
    with patch.object(GitHubActionsClient, "from_env", wraps=GitHubActionsClient.from_env) as get_client:
        reply = asyncio.run(dispatcher.dispatch_async(_message(content)))

    assert "ou_caller" in reply.text
    assert "WATCHLIST_GITHUB_TOKEN" in reply.text
    assert "BOT_ADMIN_USERS" not in reply.text
    assert "LOCAL_ONLY" not in reply.text
    get_client.assert_not_called()


@pytest.mark.parametrize("token_key", ["WATCHLIST_GITHUB_TOKEN", "GITHUB_PAT", "GITHUB_TOKEN"])
def test_admin_can_list_add_and_run_with_supported_token(dispatcher, monkeypatch, token_key):
    dispatcher.add_admin("ou_caller")
    monkeypatch.setenv("WATCHLIST_GITHUB_TOKEN", "  ")
    monkeypatch.setenv(token_key, "test-secret")
    with (
        patch.object(GitHubActionsClient, "get_variable", return_value="BTC"),
        patch.object(GitHubActionsClient, "set_variable") as save,
        patch.object(GitHubActionsClient, "dispatch_daily_monitor", return_value="main") as run,
        patch("src.config.get_config"),
    ):
        assert "BTC" in dispatcher.dispatch(_message()).text
        dispatcher.dispatch(_message("/自选 add ETH"))
        dispatcher.dispatch(_message("/自选 run"))

    save.assert_called_once_with("STOCK_LIST", "BTC,ETH")
    assert os.environ["STOCK_LIST"] == "BTC,ETH"
    run.assert_called_once_with()
