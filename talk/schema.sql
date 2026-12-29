-- Likes and comments for Lumina AI News. Kept small on purpose: no email, no raw IP.
CREATE TABLE IF NOT EXISTS likes (
  story   TEXT NOT NULL,
  reader  TEXT NOT NULL,          -- random id the reader's browser made; not linked to a person
  created INTEGER NOT NULL,
  PRIMARY KEY (story, reader)
);
CREATE TABLE IF NOT EXISTS comments (
  id      INTEGER PRIMARY KEY AUTOINCREMENT,
  story   TEXT NOT NULL,
  parent  INTEGER,                -- null for a comment, the comment's id for a reply
  name    TEXT NOT NULL,
  body    TEXT NOT NULL,          -- plain text only, shown as text, never as HTML
  owner   INTEGER NOT NULL DEFAULT 0,
  hidden  INTEGER NOT NULL DEFAULT 0,
  created INTEGER NOT NULL,
  who     TEXT NOT NULL           -- hash of IP + a salt replaced daily; cleared after a day
);
CREATE INDEX IF NOT EXISTS comments_story ON comments (story, created);
CREATE INDEX IF NOT EXISTS comments_recent ON comments (created);
CREATE TABLE IF NOT EXISTS hits (  -- short-lived rate-limit counters
  k   TEXT PRIMARY KEY,
  n   INTEGER NOT NULL,
  exp INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL);
