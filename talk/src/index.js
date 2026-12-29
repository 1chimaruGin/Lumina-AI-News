// Lumina talk: likes, comments and replies for Lumina AI News.
// Runs as a Cloudflare Worker with one D1 database. Collects as little as it can:
// a name the reader types, their words, a random id their browser made (for one like
// per story), and a hash of their IP with a random salt that is replaced every day
// (for rate limits and the repeat check). Old salts are deleted and the hash is cleared
// from comments after a day, so it can't be matched back to an IP later.
// No email, no raw IP, no cookies.

const MAX_NAME = 32;
const MAX_BODY = 600;
const MAX_LINES = 8;
const MAX_LINKS = 1;
const MIN_FORM_MS = 2500;           // a person takes a moment to type
const LIMITS = {
  comment10m: 5,                   // per person, per 10 minutes
  commentDay: 40,                  // per person, per day
  storyDay: 300,                   // per story, per day (flood guard)
  like1h: 150,                     // likes and unlikes per person, per hour
};
// Names only the owner may use (compared without spaces, dots, dashes or case).
// The brand and the owner's own handles are blocked anywhere in a name; common words only
// when they are the whole name, so real names like Mahmod or Claudette still work.
const RESERVED_ANYWHERE = ["luminaai", "luminanews", "1chimarugin", "chimarugin", "kyitharhein"];
const RESERVED_WHOLE = ["lumina", "admin", "administrator", "owner", "siteowner", "moderator",
  "mod", "official", "staff", "support", "anthropic", "claude", "system"];
const OWNER_TRIES = 8;              // wrong owner keys per person, per hour

const now = () => Date.now();
const json = (data, status, cors) => new Response(JSON.stringify(data), {
  status: status || 200,
  headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store", ...cors },
});

function corsFor(req, env) {
  const origin = req.headers.get("origin") || "";
  const allow = (env.ALLOW_ORIGIN || "").split(",").map(s => s.trim()).filter(Boolean);
  if (!allow.includes(origin)) return null;
  return {
    "access-control-allow-origin": origin,
    "access-control-allow-methods": "GET, POST, OPTIONS",
    "access-control-allow-headers": "content-type, x-owner-key",
    "access-control-max-age": "86400",
    "vary": "origin",
  };
}

async function sha(text) {
  const d = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(d)].slice(0, 12).map(b => b.toString(16).padStart(2, "0")).join("");
}

const today = () => new Date().toISOString().slice(0, 10);

// A random salt for today only. Yesterday's is deleted by the daily clean-up.
async function dailySalt(env) {
  const k = "salt:" + today();
  const row = await env.DB.prepare("SELECT v FROM meta WHERE k=?").bind(k).first();
  if (row) return row.v;
  const v = [...crypto.getRandomValues(new Uint8Array(24))].map(b => b.toString(16).padStart(2, "0")).join("");
  await env.DB.prepare("INSERT OR IGNORE INTO meta (k, v) VALUES (?, ?)").bind(k, v).run();
  return (await env.DB.prepare("SELECT v FROM meta WHERE k=?").bind(k).first()).v;
}

// Who is this, for rate limits and the repeat check only. Changes every day.
async function whoHash(req, env) {
  const ip = req.headers.get("cf-connecting-ip") || "0";
  return sha((await dailySalt(env)) + "|" + ip);
}

// Counts one hit and says whether it is still under the limit.
async function underLimit(env, key, limit, windowMs) {
  const t = now();
  const row = await env.DB.prepare(
    "INSERT INTO hits (k, n, exp) VALUES (?1, 1, ?2) " +
    "ON CONFLICT(k) DO UPDATE SET n = CASE WHEN exp < ?3 THEN 1 ELSE n + 1 END, " +
    "exp = CASE WHEN exp < ?3 THEN ?2 ELSE exp END RETURNING n"
  ).bind(key, t + windowMs, t).first();
  return row.n <= limit;
}

function isOwner(req, env) {
  const key = req.headers.get("x-owner-key") || "";
  const real = env.OWNER_KEY || "";
  if (!real || key.length !== real.length) return false;
  let diff = 0;
  for (let i = 0; i < key.length; i++) diff |= key.charCodeAt(i) ^ real.charCodeAt(i);
  return diff === 0;
}

// Comments keep zero-width spaces and joiners (Burmese line breaks, emoji); names drop them.
// Both drop control characters and the marks that flip text direction.
const cleanText = (s, keepLines) => String(s || "")
  .normalize("NFC")
  .replace(/[\u0000-\u0009\u000B-\u001F\u007F\u200E\u200F\u202A-\u202E\u2066-\u2069]/g, "")
  .replace(keepLines ? /[\uFEFF]/g : /[\u200B-\u200D\u2060\uFEFF]/g, "")
  .replace(keepLines ? /[ \t]+/g : /\s+/g, " ")
  .replace(/\n{3,}/g, "\n\n")
  .trim();

const squash = s => s.toLowerCase().replace(/[\s._\-·•'’"()]+/g, "");
const linkCount = s => (s.match(/(https?:\/\/|www\.|\b[a-z0-9-]+\.(com|net|org|io|xyz|ru|cn|top|link|click|shop)\b)/gi) || []).length;
const validStory = s => typeof s === "string" && /^[A-Za-z0-9._:\-]{1,120}$/.test(s);
const validReader = r => typeof r === "string" && /^[a-z0-9]{16,40}$/.test(r);

async function readJson(req) {
  const text = await req.text();
  if (text.length > 4000) return null;
  try { return JSON.parse(text); } catch { return null; }
}

async function storyView(env, story, reader, owner) {
  const [likes, liked, rows] = await Promise.all([
    env.DB.prepare("SELECT COUNT(*) AS n FROM likes WHERE story=?").bind(story).first(),
    validReader(reader)
      ? env.DB.prepare("SELECT 1 AS y FROM likes WHERE story=? AND reader=?").bind(story, reader).first()
      : null,
    env.DB.prepare(
      "SELECT id, parent, name, body, owner, hidden, created FROM comments WHERE story=? " +
      (owner ? "" : "AND hidden=0 ") + "ORDER BY created ASC LIMIT 500"
    ).bind(story).all(),
  ]);
  return { likes: likes.n, liked: !!liked, comments: rows.results };
}

export default {
  async fetch(req, env) {
    const cors = corsFor(req, env);
    const url = new URL(req.url);
    if (req.method === "OPTIONS") return new Response(null, { status: cors ? 204 : 403, headers: cors || {} });
    if (url.pathname === "/" || url.pathname === "/health") return json({ ok: true, service: "lumina-talk" }, 200, cors || {});
    if (!cors) return json({ error: "origin" }, 403, {});

    let parts;
    try { parts = url.pathname.split("/").filter(Boolean).map(decodeURIComponent); } // v1, s, <story>, like|comment
    catch { return json({ error: "bad" }, 400, cors); }
    // Owner key: a few wrong guesses per person per hour, then it stops checking.
    let owner = false;
    if (req.headers.get("x-owner-key")) {
      const who = await whoHash(req, env);
      const tries = await env.DB.prepare("SELECT n FROM hits WHERE k=? AND exp>?").bind("ok:" + who, now()).first();
      if (tries && tries.n >= OWNER_TRIES) return json({ error: "slow" }, 429, cors);
      owner = isOwner(req, env);
      if (!owner) await underLimit(env, "ok:" + who, OWNER_TRIES, 3600e3);
    }
    try {
      // Counts for many stories at once (for cards).
      if (req.method === "GET" && parts[0] === "v1" && parts[1] === "counts") {
        const ids = (url.searchParams.get("ids") || "").split(",").filter(validStory).slice(0, 60);
        if (!ids.length) return json({}, 200, cors);
        const qs = ids.map(() => "?").join(",");
        const [l, c] = await Promise.all([
          env.DB.prepare(`SELECT story, COUNT(*) AS n FROM likes WHERE story IN (${qs}) GROUP BY story`).bind(...ids).all(),
          env.DB.prepare(`SELECT story, COUNT(*) AS n FROM comments WHERE hidden=0 AND story IN (${qs}) GROUP BY story`).bind(...ids).all(),
        ]);
        const out = {};
        for (const r of l.results) (out[r.story] = out[r.story] || { l: 0, c: 0 }).l = r.n;
        for (const r of c.results) (out[r.story] = out[r.story] || { l: 0, c: 0 }).c = r.n;
        return json(out, 200, cors);
      }

      if (parts[0] === "v1" && parts[1] === "s" && validStory(parts[2])) {
        const story = parts[2];
        if (req.method === "GET" && parts.length === 3) {
          return json(await storyView(env, story, url.searchParams.get("r"), owner), 200, cors);
        }
        if (req.method === "POST" && parts[3] === "like") {
          const body = await readJson(req);
          if (!body || !validReader(body.r)) return json({ error: "bad" }, 400, cors);
          const who = await whoHash(req, env);
          if (!(await underLimit(env, "l1h:" + who, LIMITS.like1h, 3600e3))) return json({ error: "slow" }, 429, cors);
          const had = await env.DB.prepare("SELECT 1 AS y FROM likes WHERE story=? AND reader=?").bind(story, body.r).first();
          const want = body.on === undefined ? !had : !!body.on;
          if (want && !had) await env.DB.prepare("INSERT OR IGNORE INTO likes (story, reader, created) VALUES (?, ?, ?)").bind(story, body.r, now()).run();
          if (!want && had) await env.DB.prepare("DELETE FROM likes WHERE story=? AND reader=?").bind(story, body.r).run();
          const n = await env.DB.prepare("SELECT COUNT(*) AS n FROM likes WHERE story=?").bind(story).first();
          return json({ likes: n.n, liked: want }, 200, cors);
        }
        if (req.method === "POST" && parts[3] === "comment") {
          const body = await readJson(req);
          if (!body) return json({ error: "bad" }, 400, cors);
          if (body.hp) return json({ error: "bad" }, 400, cors);                       // hidden field a person never fills
          if (!owner && !(Number(body.t) >= MIN_FORM_MS)) return json({ error: "fast" }, 400, cors);
          let name = cleanText(body.name, false).slice(0, MAX_NAME);
          const text = cleanText(body.body, true);
          if (owner) name = name || "Lumina";
          if (!name) return json({ error: "name" }, 400, cors);
          if (!text) return json({ error: "empty" }, 400, cors);
          if (text.length > MAX_BODY) return json({ error: "long", max: MAX_BODY }, 400, cors);
          if (text.split("\n").length > MAX_LINES) return json({ error: "lines" }, 400, cors);
          if (!owner && (RESERVED_ANYWHERE.some(r => squash(name).includes(r)) || RESERVED_WHOLE.includes(squash(name)) || /(^|[^a-z])lumina([^a-z]|$)/i.test(name))) return json({ error: "reserved" }, 400, cors);
          if (!owner && linkCount(text) > MAX_LINKS) return json({ error: "links" }, 400, cors);
          let parent = null;
          if (body.parent != null) {
            const p = await env.DB.prepare("SELECT id, parent FROM comments WHERE id=? AND story=? AND hidden=0").bind(Number(body.parent), story).first();
            if (!p) return json({ error: "parent" }, 400, cors);
            parent = p.parent || p.id;                                                  // replies stay one level deep
          }
          const who = await whoHash(req, env);
          if (!owner) {
            if (!(await underLimit(env, "c10:" + who, LIMITS.comment10m, 600e3))) return json({ error: "slow" }, 429, cors);
            if (!(await underLimit(env, "cd:" + who, LIMITS.commentDay, 86400e3))) return json({ error: "slow" }, 429, cors);
            if (!(await underLimit(env, "sd:" + story, LIMITS.storyDay, 86400e3))) return json({ error: "busy" }, 429, cors);
            const dup = await env.DB.prepare("SELECT 1 AS y FROM comments WHERE story=? AND who=? AND body=? AND created>?").bind(story, who, text, now() - 86400e3).first();
            if (dup) return json({ error: "dup" }, 400, cors);
          }
          const row = await env.DB.prepare(
            "INSERT INTO comments (story, parent, name, body, owner, hidden, created, who) VALUES (?, ?, ?, ?, ?, 0, ?, ?) " +
            "RETURNING id, parent, name, body, owner, hidden, created"
          ).bind(story, parent, name, text, owner ? 1 : 0, now(), who).first();
          return json({ comment: row }, 200, cors);
        }
      }

      // Owner tools: hide, show or delete a comment, and see the newest comments everywhere.
      if (parts[0] === "v1" && parts[1] === "owner") {
        if (!owner) return json({ error: "owner" }, 401, cors);
        if (req.method === "GET" && parts[2] === "check") return json({ ok: true }, 200, cors);
        if (req.method === "GET" && parts[2] === "recent") {
          const rows = await env.DB.prepare("SELECT id, story, parent, name, body, owner, hidden, created FROM comments ORDER BY created DESC LIMIT 100").all();
          return json({ comments: rows.results }, 200, cors);
        }
        if (req.method === "POST" && (parts[2] === "hide" || parts[2] === "show" || parts[2] === "delete")) {
          const body = await readJson(req);
          const id = Number(body && body.id);
          if (!id) return json({ error: "bad" }, 400, cors);
          if (parts[2] === "delete") {
            await env.DB.batch([
              env.DB.prepare("DELETE FROM comments WHERE parent=?").bind(id),
              env.DB.prepare("DELETE FROM comments WHERE id=?").bind(id),
            ]);
          } else {
            await env.DB.prepare("UPDATE comments SET hidden=? WHERE id=?").bind(parts[2] === "hide" ? 1 : 0, id).run();
          }
          return json({ ok: true }, 200, cors);
        }
      }
      return json({ error: "not found" }, 404, cors);
    } catch (e) {
      return json({ error: "server" }, 500, cors);
    }
  },

  // Once a day: drop expired counters, old salts, and the hash on comments older than a day.
  async scheduled(event, env) {
    await env.DB.batch([
      env.DB.prepare("DELETE FROM hits WHERE exp < ?").bind(now()),
      env.DB.prepare("DELETE FROM meta WHERE k LIKE 'salt:%' AND k <> ?").bind("salt:" + today()),
      env.DB.prepare("UPDATE comments SET who='' WHERE who <> '' AND created < ?").bind(now() - 86400e3),
    ]);
  },
};
