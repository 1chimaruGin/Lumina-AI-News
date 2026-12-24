from datetime import UTC, datetime

from radar.sources import feeds


class FakeFetcher:
    def __init__(self, xml):
        self.xml = xml

    def text(self, url):
        return self.xml


def _rss(n):
    items = "".join(
        f"<item><title>Post {i}</title><link>https://example.com/{i}</link>"
        f"<pubDate>Wed, {10 + i:02d} Dec 2026 10:00:00 +0000</pubDate></item>"
        for i in range(n)
    )
    return f"<rss><channel>{items}</channel></rss>"


def test_each_feed_keeps_only_its_newest_posts():
    now = datetime(2026, 12, 24, tzinfo=UTC)
    got = feeds.collect(FakeFetcher(_rss(10)), [{"name": "News", "url": "u", "limit": 3}], new_days=30, now=now)
    assert [i.title for i in got] == ["Post 9", "Post 8", "Post 7"]


def test_default_limit_is_eight():
    now = datetime(2026, 12, 24, tzinfo=UTC)
    got = feeds.collect(FakeFetcher(_rss(12)), [{"name": "News", "url": "u"}], new_days=30, now=now)
    assert len(got) == 8
