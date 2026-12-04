"""
杨磊的个人推荐页：召回 → 排序 → 打散/探索 → 反馈学习（抖音思路的单人简化版）
无需任何 API key。GitHub Actions 每天跑一次，生成 recs/index.html。

python recs/recommend.py run             # 抓取 + 推荐
python recs/recommend.py like <id>       # 喜欢
python recs/recommend.py skip <id>       # 不感兴趣
"""
import json, math, random, re, sys, time, hashlib, html, urllib.request, urllib.parse
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone, timedelta
from pathlib import Path

DIR = Path(__file__).parent
CFG = json.loads((DIR / "config.json").read_text(encoding="utf-8"))
STATE = DIR / "state.json"
REPO = "yanglei-985/yanglei-985.github.io"
UA = {"User-Agent": "Mozilla/5.0 (personal recs; github.com/yanglei-985)"}
A = "{http://www.w3.org/2005/Atom}"

def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=25).read()

def ts(s):
    if not s: return None
    try: return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception: pass
    try: return parsedate_to_datetime(s).timestamp()
    except Exception: return None

def clean(s, n=220):
    s = re.sub(r"<[^>]+>", " ", s or ""); s = html.unescape(re.sub(r"\s+", " ", s)).strip()
    return s[:n]

def parse_feed(raw, source, channel):
    root, out = ET.fromstring(raw), []
    for e in root.iter(f"{A}entry"):
        link = e.find(f"{A}link")
        desc = e.findtext("{http://search.yahoo.com/mrss/}group/{http://search.yahoo.com/mrss/}description") \
               or e.findtext(f"{A}summary") or e.findtext(f"{A}content")
        out.append(dict(source=source, channel=channel, title=e.findtext(f"{A}title"),
                        url=link.get("href") if link is not None else "",
                        t=ts(e.findtext(f"{A}published") or e.findtext(f"{A}updated")), desc=clean(desc)))
    for e in root.iter("item"):
        out.append(dict(source=source, channel=channel, title=e.findtext("title"), url=e.findtext("link"),
                        t=ts(e.findtext("pubDate")), desc=clean(e.findtext("description"))))
    return out

# ---------- 1. 多路召回 ----------
def recall():
    items, log, S = [], [], CFG["sources"]
    def safe(name, fn):
        try:
            got = fn(); items.extend(got); log.append(f"{name}: {len(got)}")
        except Exception as err:
            log.append(f"{name}: 失败 {type(err).__name__}")
    for name, cid in S.get("youtube", {}).items():
        safe("YT " + name, lambda cid=cid, name=name: parse_feed(
            get(f"https://www.youtube.com/feeds/videos.xml?channel_id={cid}"), "youtube", name))
    for name, url in S.get("rss", {}).items():
        safe("RSS " + name, lambda url=url, name=name: parse_feed(get(url), "blog", name))
    for q in S.get("hackernews", []):
        def hn(q=q):
            since = int(time.time() - 7 * 86400)
            u = "https://hn.algolia.com/api/v1/search?" + urllib.parse.urlencode(
                {"query": q, "tags": "story", "numericFilters": f"points>40,created_at_i>{since}"})
            hits = json.loads(get(u))["hits"]
            return [dict(source="hackernews", channel=f"HN · {h['points']}分", title=h["title"],
                         url=h.get("url") or f"https://news.ycombinator.com/item?id={h['objectID']}",
                         t=h["created_at_i"], desc="", pop=h["points"]) for h in hits]
        safe("HN " + q, hn)
    for sub in S.get("reddit", []):
        safe("Reddit " + sub, lambda sub=sub: parse_feed(
            get(f"https://www.reddit.com/r/{sub}/top/.rss?t=week"), "reddit", "r/" + sub))
        time.sleep(2)
    uniq = {}
    for it in items:
        if not it.get("url") or not it.get("title"): continue
        it["id"] = hashlib.md5(it["url"].encode()).hexdigest()[:8]
        uniq.setdefault(it["id"], it)
    return list(uniq.values()), log

# ---------- 2. 特征 ----------
def features(it):
    text = f"{it['title']} {it.get('desc','')[:120]}".lower()
    toks = re.findall(r"[a-zà-ÿ0-9]+", text)
    zh = "".join(re.findall(r"[\u4e00-\u9fff]", text))
    toks += [zh[i:i+2] for i in range(len(zh) - 1)]
    toks += [" ".join(p) for p in zip(toks, toks[1:])]
    toks += ["src:" + it["source"], "ch:" + it["channel"]]
    return set(toks)

# ---------- 3. 排序 ----------
def load_state():
    if STATE.exists(): return json.loads(STATE.read_text(encoding="utf-8"))
    return {"w": dict(CFG["seed_interests"]), "bias": -1.5, "seen": {}, "lr": 0.3, "history": []}

def predict(st, f):
    z = st["bias"] + sum(st["w"].get(x, 0.0) for x in f)
    return 1 / (1 + math.exp(-max(min(z, 30), -30)))

def score(st, it):
    age = (time.time() - it["t"]) / 86400 if it.get("t") else 14
    fresh = 0.5 ** (max(age, 0) / CFG["half_life_days"])
    pop = min(math.log1p(it.get("pop", 0)) / 7, 1)
    return 0.7 * predict(st, features(it)) + 0.2 * fresh + 0.1 * pop

# ---------- 4. 打散 + 探索 ----------
def rerank(st, items):
    k, explore = CFG["per_day"], CFG["explore"]
    pool = [i for i in items if i["id"] not in st["seen"]]
    for i in pool: i["score"] = score(st, i)
    pool.sort(key=lambda i: i["score"], reverse=True)
    out, used, per_ch = [], set(), {}
    for it in pool:
        if len(out) >= round(k * (1 - explore)): break
        f = features(it)
        if per_ch.get(it["channel"], 0) >= 3: continue           # 同一来源最多 3 条
        if len(f & used) / max(len(f), 1) > 0.5: continue          # 太像的跳过
        out.append(it); used |= f; per_ch[it["channel"]] = per_ch.get(it["channel"], 0) + 1
    rest = [i for i in pool[:120] if i not in out]
    for it in random.sample(rest, min(len(rest), k - len(out))):
        it["explore"] = True; out.append(it)
    return out

# ---------- 5. 反馈学习 ----------
def feedback(st, iid, liked):
    it = st["seen"].get(iid)
    if not it: print("找不到", iid); return
    f = features(it); err = (1.0 if liked else 0.0) - predict(st, f)
    for x in f: st["w"][x] = round(st["w"].get(x, 0.0) + st["lr"] * err, 4)
    st["bias"] += st["lr"] * err * 0.05
    it["label"] = int(liked)
    print(("喜欢" if liked else "跳过"), it["title"], "err=%.2f" % err)

# ---------- 页面 ----------
ICON = {"youtube": "▶", "blog": "✎", "hackernews": "Y", "reddit": "●"}
def render(st, picks, log):
    now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    top = sorted(((v, k) for k, v in st["w"].items() if not k.startswith(("src:", "ch:")) and " " not in k), reverse=True)[:12]
    labeled = [v for v in st["seen"].values() if "label" in v]
    cards = []
    for it in picks:
        q = lambda a: f"https://github.com/{REPO}/issues/new?" + urllib.parse.urlencode(
            {"title": f"{a}:{it['id']}", "body": f"{it['title']}\n\n（直接点 Submit 就行，Actions 会自动学习并关闭这个 issue）"})
        cards.append(f"""<article class="c{' ex' if it.get('explore') else ''}">
<div class="meta"><span class="src {it['source']}">{ICON.get(it['source'],'•')} {html.escape(it['channel'])}</span>
<span>{'🎲 探索' if it.get('explore') else f"匹配 {it['score']:.2f}"}</span></div>
<a class="t" href="{html.escape(it['url'])}" target="_blank">{html.escape(it['title'])}</a>
<p>{html.escape(it.get('desc',''))}</p>
<div class="fb"><a href="{html.escape(q('like'))}" target="_blank">👍 喜欢</a><a href="{html.escape(q('skip'))}" target="_blank">👎 不感兴趣</a></div></article>""")
    page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>杨磊的每日推荐</title><style>
body{{margin:0;font:15px/1.6 -apple-system,"PingFang SC","Noto Sans SC",sans-serif;background:#f6f5f1;color:#1d1d1b}}
main{{max-width:720px;margin:auto;padding:24px 16px 60px}} h1{{font-size:24px;margin:0}} .sub{{color:#777;font-size:13px}}
.tags{{margin:14px 0 20px;display:flex;flex-wrap:wrap;gap:6px}} .tags span{{background:#fff;border:1px solid #e2e0da;border-radius:99px;padding:2px 10px;font-size:12px}}
.c{{background:#fff;border-radius:14px;padding:14px 16px;margin:12px 0;box-shadow:0 1px 2px #0001}} .c.ex{{border:1px dashed #c9b27c}}
.meta{{display:flex;justify-content:space-between;font-size:12px;color:#888}} .src.youtube{{color:#d33}} .src.reddit{{color:#e5531a}} .src.hackernews{{color:#f60}} .src.blog{{color:#2a7}}
.t{{display:block;font-weight:600;font-size:16px;color:#111;text-decoration:none;margin:4px 0}} p{{margin:0;color:#555;font-size:13px}}
.fb{{margin-top:10px;display:flex;gap:10px}} .fb a{{font-size:13px;text-decoration:none;border:1px solid #ddd;border-radius:8px;padding:3px 10px;color:#333}}
details{{margin-top:30px;font-size:12px;color:#888}}</style></head><body><main>
<h1>每日推荐</h1><div class="sub">更新于 {now} · 已学习 {len(labeled)} 次反馈 · 虚线框是随机探索</div>
<div class="tags">{''.join(f'<span>{html.escape(k)} {v:.1f}</span>' for v, k in top)}</div>
{''.join(cards) or '<p>今天没有新内容。</p>'}
<details><summary>抓取日志</summary><pre>{html.escape(chr(10).join(log))}</pre></details></main></body></html>"""
    (DIR / "index.html").write_text(page, encoding="utf-8")

def main():
    st = load_state(); cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd in ("like", "skip"):
        feedback(st, sys.argv[2].strip(), cmd == "like")
    else:
        items, log = recall(); picks = rerank(st, items)
        for it in picks: st["seen"][it["id"]] = {k: it[k] for k in ("title", "url", "source", "channel", "desc")}
        render(st, picks, log); print("\n".join(log)); print(len(items), "候选 →", len(picks), "推荐")
    if len(st["seen"]) > 3000:                                   # 只留最近的
        st["seen"] = dict(list(st["seen"].items())[-3000:])
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=0), encoding="utf-8")

if __name__ == "__main__":
    main()
