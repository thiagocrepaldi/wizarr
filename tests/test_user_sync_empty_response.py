"""An empty remote user list must not delete every local user.

list_users() runs automatically when the Users page loads (admin/users.html has a
hidden hx-get with hx-trigger="load"). It guards against the request raising, but
a successful response that yields no users was treated as "the admin unshared
everyone" and pruned every local row.
"""

from contextlib import contextmanager
from unittest.mock import MagicMock, Mock, PropertyMock, patch

import pytest

from app.models import MediaServer, User
from app.services.media.audiobookshelf import AudiobookshelfClient
from app.services.media.drop import DropClient
from app.services.media.emby import EmbyClient
from app.services.media.jellyfin import JellyfinClient
from app.services.media.kavita import KavitaClient
from app.services.media.komga import KomgaClient
from app.services.media.navidrome import NavidromeClient
from app.services.media.plex import PlexClient
from app.services.media.romm import RommClient


def _make_server(session, server_type):
    server = MediaServer(
        name=server_type,
        server_type=server_type,
        url="http://media.local",
        api_key="token",
    )
    session.add(server)
    session.commit()
    return server


def _seed(session, server, names):
    for name in names:
        session.add(
            User(
                token=name,
                username=name,
                email=f"{name}@example.com",
                code="empty",
                server_id=server.id,
            )
        )
    session.commit()


def _client(cls, server):
    """Build a client without running __init__ (no network/credentials)."""
    client = cls.__new__(cls)
    client.server_id = server.id
    return client


def _usernames(server):
    return {u.username for u in User.query.filter_by(server_id=server.id).all()}


@contextmanager
def _plex_remote(remote, owner=None):
    """Patch the Plex API. The server is shared with ``remote`` (email -> user)."""
    # spec'd deliberately: a bare Mock auto-creates any attribute, which hides
    # typos like self.server.name (PlexServer exposes friendlyName, not name)
    fake_server = Mock(spec=["machineIdentifier", "friendlyName"])
    fake_server.machineIdentifier = "mid"
    with (
        patch.object(PlexClient, "admin", new_callable=PropertyMock) as admin,
        patch.object(
            PlexClient, "server", new_callable=PropertyMock, return_value=fake_server
        ),
        patch.object(PlexClient, "_filter_users_for_server", return_value=remote),
        patch.object(PlexClient, "_sync_user_permissions", return_value=None),
    ):
        admin.return_value = owner or MagicMock(email=None)
        admin.return_value.users.return_value = list(remote.values())
        yield admin.return_value


def test_empty_remote_list_does_not_delete_local_users(session):
    """The reported failure: a successful response with zero users wiped the table."""
    server = _make_server(session, "plex")
    _seed(session, server, ["a", "b"])

    with _plex_remote({}):
        _client(PlexClient, server).list_users()

    assert _usernames(server) == {"a", "b"}


def test_genuine_removal_still_prunes(session):
    """A non-empty remote set must still drop users that are no longer shared."""
    server = _make_server(session, "plex")
    _seed(session, server, ["keep", "gone"])

    with _plex_remote({"keep@example.com": Mock(title="keep")}):
        _client(PlexClient, server).list_users()

    assert _usernames(server) == {"keep"}


def _owner():
    return MagicMock(
        email="owner@example.com", title="owner", thumb="https://plex.tv/o"
    )


def test_plex_owner_is_listed_with_everything(session):
    """Plex lists only the people the server is shared with, not its owner."""
    server = _make_server(session, "plex")
    friends = {"keep@example.com": Mock(title="keep")}

    for _ in range(2):  # the second sync must not add or remove the owner
        with _plex_remote(dict(friends), _owner()):
            _client(PlexClient, server).list_users()

    owners = User.query.filter_by(email="owner@example.com").all()
    assert len(owners) == 1
    assert owners[0].username == "owner"
    assert owners[0].photo == "https://plex.tv/o"
    assert owners[0].is_admin
    assert owners[0].allow_downloads
    assert owners[0].allow_live_tv
    assert owners[0].accessible_libraries is None  # all of them
    assert User.query.filter_by(server_id=server.id).count() == 2


def test_plex_owner_does_not_turn_an_empty_answer_into_a_removal(session):
    """An empty list means "no answer", also when the owner is known."""
    server = _make_server(session, "plex")
    _seed(session, server, ["a", "b"])

    with _plex_remote({}, _owner()):
        _client(PlexClient, server).list_users()

    assert _usernames(server) == {"a", "b"}


def test_deleting_the_plex_owner_changes_nothing_in_plex(session):
    server = _make_server(session, "plex")
    friend = Mock(title="keep", email="keep@example.com", username="keep", id=7)

    with _plex_remote({"keep@example.com": friend}, _owner()) as admin:
        _client(PlexClient, server).delete_user("owner@example.com")

    admin.removeFriend.assert_not_called()
    admin.removeHomeUser.assert_not_called()


# ─── The same bug was latent in every other backend ─────────────────────────
#
# They all share one shape: build a dict of remote users, then prune every local
# user whose key is absent from it. A successful-but-empty fetch made that dict
# empty and deleted everyone. The base-class guard (_skip_prune_on_empty_remote)
# now covers them all; these tests drive each real list_users with an empty
# remote set and assert the local rows survive.


class _EmptyResp:
    """A successful HTTP response whose body is an empty user list."""

    status_code = 200
    text = "[]"

    def json(self):
        return []

    def raise_for_status(self):
        return None


@pytest.mark.parametrize(
    ("cls", "server_type"),
    [
        (JellyfinClient, "jellyfin"),
        (EmbyClient, "emby"),
        (AudiobookshelfClient, "audiobookshelf"),
        (KomgaClient, "komga"),
        (KavitaClient, "kavita"),
        (RommClient, "romm"),
        (DropClient, "drop"),
    ],
)
def test_empty_remote_preserves_local_users(session, cls, server_type):
    """A successful but empty user fetch must not wipe the local rows."""
    server = _make_server(session, server_type)
    _seed(session, server, ["alice", "bob"])
    client = _client(cls, server)
    client.get = lambda *args, **kwargs: _EmptyResp()

    client.list_users()

    assert _usernames(server) == {"alice", "bob"}


def test_empty_remote_preserves_local_users_navidrome(session):
    """Navidrome fetches over Subsonic rather than .get(), but the guard still applies."""
    server = _make_server(session, "navidrome")
    _seed(session, server, ["alice", "bob"])
    client = _client(NavidromeClient, server)

    with patch.object(
        NavidromeClient, "_subsonic_request", return_value={"users": {"user": []}}
    ):
        client.list_users()

    assert _usernames(server) == {"alice", "bob"}


def test_skip_prune_helper_decision(session):
    """The guard skips only when the remote set is empty AND local users exist."""
    server = _make_server(session, "jellyfin")
    client = _client(JellyfinClient, server)
    present = [Mock()]

    assert client._skip_prune_on_empty_remote(True, present) is True
    assert client._skip_prune_on_empty_remote(False, present) is False
    assert client._skip_prune_on_empty_remote(True, []) is False
