// Test-only stand-in for the likes and comments service, used when the page address has
// ?talkmock=1. Lets the layout be checked before the real service is live. Nothing is saved.
const t = Date.now();
const db = { likes: 12, liked: false, next: 10, comments: [
  { id: 1, parent: null, name: "Aung Ko", body: "Does the 4-bit file really fit in 16 GB with a long clip? I have the same card.", owner: 0, hidden: 0, created: t - 3 * 3600e3 },
  { id: 2, parent: 1, name: "Lumina", body: "Short clips fit. For 5 seconds and more it spills into system RAM, so it gets slower.", owner: 1, hidden: 0, created: t - 2 * 3600e3 },
  { id: 3, parent: 1, name: "Su Myat", body: "ကျွန်မလည်း စမ်းကြည့်ချင်ပါတယ်။ ကျေးဇူးပါ။", owner: 0, hidden: 0, created: t - 50 * 60e3 },
  { id: 4, parent: null, name: "Kenji", body: "Nice summary. The comparison with the older model was useful.", owner: 0, hidden: 0, created: t - 8 * 60e3 },
] };
window.TALK_MOCK = async (path, opt, headers) => {
  await new Promise(r => setTimeout(r, 120));
  const owner = !!headers["x-owner-key"];
  const ok = data => ({ ok: true, status: 200, data });
  if (/^\/v1\/s\/[^/]+\?/.test(path) || /^\/v1\/s\/[^/?]+$/.test(path))
    return ok({ likes: db.likes, liked: db.liked, comments: db.comments.filter(c => owner || !c.hidden) });
  if (path.endsWith("/like")) { const on = opt.body.on; if (on !== db.liked) { db.liked = on; db.likes += on ? 1 : -1; } return ok({ likes: db.likes, liked: db.liked }); }
  if (path.endsWith("/comment")) {
    const b = opt.body;
    if (!owner && /lumina|1chimarugin|admin/i.test(b.name.replace(/\s/g, ""))) return { ok: false, status: 400, data: { error: "reserved" } };
    const p = b.parent ? db.comments.find(c => c.id === b.parent) : null;
    const c = { id: db.next++, parent: p ? (p.parent || p.id) : null, name: b.name || "Lumina", body: b.body, owner: owner ? 1 : 0, hidden: 0, created: Date.now() };
    db.comments.push(c); return ok({ comment: c });
  }
  if (path === "/v1/owner/check") return owner ? ok({ ok: true }) : { ok: false, status: 401, data: {} };
  if (path === "/v1/owner/recent") return ok({ comments: [...db.comments].reverse().map(c => ({ ...c, story: "x" })) });
  return { ok: false, status: 404, data: {} };
};
