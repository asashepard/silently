"""pipeline.py: from acoustic n-best lists to one sentence per take, with language help. CPU side; the acoustic scoring
runs as a GPU job (lab/ascore.py), the local LLM is the server from lab/llm_server.sh, Opus through the API.

    python lab/pipeline.py --split dev --tags w1-base,w1-ema --name e1 [--propose local|opus|none] [--decide opus]

Per take:
  1. pool    the union of every run's n-best (plain + topic prompt), digits spelled out
  2. propose the LLM sees the best guesses and writes K new sentences the person may have said
  3. score   every candidate under every run (log p(sentence | audio)), Whisper's own LM (silence in), the local LLM
  4. pick    S = mean AM - mu*ILM + lam*LM + beta*words, weights tuned by 2-fold cross-validation on the split;
             optionally Opus decides, shown the candidates with their audio support
Everything is cached in runs/lab/pipe/<split>/ (LLM answers keyed by prompt), so re-runs cost nothing.
"""
import argparse
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from silently.paths import DATA_DIR as M, RUNS_DIR


def norm(s):
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", s.lower()).split())


def wer_one(ref, hyp):
    r, h = norm(ref).split(), norm(hyp).split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[len(h)], len(r)


def wer(refs, hyps):
    e = [wer_one(r, h) for r, h in zip(refs, hyps)]
    return sum(x for x, _ in e) / sum(n for _, n in e)


# ------------------------------------------------------------------ style: numbers as words

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
       "seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def say(n):
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("-" + ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return ONES[n // 100] + " hundred" + (" " + say(n % 100) if n % 100 else "")
    if 1100 <= n < 2000 and n % 100 == 0:  # "fifteen hundred"
        return say(n // 100) + " hundred"
    if 1000 <= n < 10000 and n % 1000 and n % 100:  # years, room numbers: "twenty twenty-six", "fifteen oh seven"
        return say(n // 100) + " " + (say(n % 100) if n % 100 >= 10 else "oh " + say(n % 100))
    if n < 1000000:
        return say(n // 1000) + " thousand" + (" " + say(n % 1000) if n % 1000 else "")
    return str(n)


def spell_numbers(s):
    s = re.sub(r"(\d+):(\d\d)", lambda m: say(int(m.group(1))) + ("" if m.group(2) == "00" else " " +
               (say(int(m.group(2))) if int(m.group(2)) >= 10 else "oh " + say(int(m.group(2))))), s)
    s = re.sub(r"\$(\d+)", lambda m: say(int(m.group(1))) + " dollars", s)
    s = re.sub(r"(\d+)%", lambda m: say(int(m.group(1))) + " percent", s)
    s = re.sub(r"(\d+)(st|nd|rd|th)\b", lambda m: ordinal(say(int(m.group(1)))), s)
    s = re.sub(r"\d+", lambda m: say(int(m.group(0))) if len(m.group(0)) < 5 else " ".join(ONES[int(c)] for c in m.group(0)), s)
    return s


def ordinal(w):
    last = w.split("-")[-1].split()[-1]
    irregular = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
                 "twelve": "twelfth"}
    new = irregular.get(last, last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return w[:len(w) - len(last)] + new


# ------------------------------------------------------------------ LLM access, cached

class Cache:
    def __init__(self, path):
        self.path, self.d = path, {}
        if os.path.exists(path):
            for line in open(path):
                try:
                    k, v = json.loads(line)
                except json.JSONDecodeError:  # a torn line: skip it (that entry is recomputed)
                    continue
                self.d[k] = v

    def get(self, key, fn):
        if key not in self.d:
            v = fn()
            self.d[key] = v
            import fcntl
            with open(self.path, "a") as f:  # several pipeline runs may share a cache file: one whole line at a time
                fcntl.flock(f, fcntl.LOCK_EX)
                f.write(json.dumps([key, v]) + "\n")
                f.flush()
                fcntl.flock(f, fcntl.LOCK_UN)
        return self.d[key]


def local_url():
    return open(f"{M}/runs/lab/llm_url.txt").read().strip()


def post(url, body, timeout=300):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    for attempt in range(5):
        try:
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        except Exception as e:  # noqa: BLE001
            if attempt == 4:
                raise
            time.sleep(3 * (attempt + 1))


def local_chat(system, user, n=1, temperature=0.8, max_tokens=600):
    r = post(local_url() + "/chat/completions", {
        "model": "qwen", "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "n": n, "temperature": temperature, "top_p": 0.95, "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False}})
    return [c["message"]["content"] for c in r["choices"]]


LM_PREAMBLE = ("Things an English-speaking traveler says out loud, one per line:\n"
               "Could you tell me where the nearest station is?\n"
               "We'd like a table for two by the window, please.\n"
               "I left my umbrella on the train this morning.\n"
               "Is this seat taken?\n"
               "How long does it take to walk to the temple from here?\n")


def style_preamble(n, seed=0):
    """The LM's context: n training sentences (train split only) as examples of how this speaker's sentences read."""
    import random
    d = np.load(f"{M}/runs/lab/data.npz", allow_pickle=True)
    train = sorted({str(t) for t, s, l in zip(d["text"], d["split"], d["label"]) if s == "train" and l == "throat-open"})
    random.Random(seed).shuffle(train)
    return "Things an English-speaking traveler says out loud, one per line:\n" + "".join(t + "\n" for t in train[:n])


def local_lm(sentences, preamble=None):
    """log p(sentence + newline | preamble) under the local LLM, summed over the sentence's tokens."""
    LM_PREAMBLE_ = preamble or LM_PREAMBLE
    out = []
    for i in range(0, len(sentences), 32):
        chunk = sentences[i:i + 32]
        r = post(local_url() + "/completions", {"model": "qwen", "prompt": [LM_PREAMBLE_ + s.strip() + "\n" for s in chunk],
                                               "max_tokens": 1, "echo": True, "logprobs": 0, "temperature": 0})
        for c in sorted(r["choices"], key=lambda c: c["index"]):
            lp = c["logprobs"]
            start = len(LM_PREAMBLE_)
            out.append(float(sum(x for x, off in zip(lp["token_logprobs"], lp["text_offset"])
                                 if x is not None and off >= start and off < len(c["text"]) - 0)) -
                       (lp["token_logprobs"][-1] or 0))  # minus the one generated token
    return out


_claude = None


PRICE = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}  # $/M in, out
LEDGER = os.environ.get("SILENTLY_API_LEDGER", os.path.join(RUNS_DIR, "api_ledger.jsonl"))  # every call's token use (no keys, no text)
BUDGET = float(os.environ.get("SILENTLY_API_BUDGET", "inf"))  # night 2 ran with 40 (set it again for a capped run)
_ledger_lock = __import__("threading").Lock()


def spent(since="2026-10-26T12:00"):
    if not os.path.exists(LEDGER):
        return 0.0
    tot = 0.0
    for line in open(LEDGER):
        e = json.loads(line)
        if e["t"] >= since:
            pi, po = PRICE[e["model"]]
            tot += (e["in"] * pi + e["out"] * po) / 1e6
    return tot


def opus(system, user, model="claude-opus-5-5", max_tokens=2000, thinking=False, effort=None, tag="", timeout=None,
         usage=None):
    """One Claude call. Logs token use to lab/api_ledger.jsonl and refuses to call once tonight's spend reaches $40.
    timeout: seconds before giving up (no retries), for a live answer that can't wait. usage: a list that gets this
    call's ledger entry (to price one call when several run at once)."""
    global _claude
    if _claude is None:
        import anthropic
        from silently.keys import key
        _claude = anthropic.Anthropic(api_key=key("ANTHROPIC_API_KEY"), max_retries=8)
    if BUDGET != float("inf") and spent() >= BUDGET - 0.5:
        raise RuntimeError(f"API budget reached (${spent():.2f} of ${BUDGET:.0f}); not calling Claude")
    kw = {"thinking": {"type": "adaptive"}, "extra_body": {"output_config": {"effort": "high"}}} if thinking else {}
    if effort and not thinking:
        kw["extra_body"] = {"output_config": {"effort": effort}}
    if len(system) > 4000:  # a long, fixed system prompt (e.g. with the vocabulary list): cache it
        system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    client = _claude.with_options(timeout=timeout, max_retries=0) if timeout else _claude
    msg = client.messages.create(model=model, max_tokens=max_tokens + (16000 if thinking else 0), system=system,
                                  messages=[{"role": "user", "content": user}], **kw)
    u = msg.usage
    entry = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model, "tag": tag,
             "in": u.input_tokens + 1.25 * (u.cache_creation_input_tokens or 0) + 0.1 * (u.cache_read_input_tokens or 0),
             "out": u.output_tokens}
    if usage is not None:
        usage.append(entry)
    with _ledger_lock, open(LEDGER, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return "".join(b.text for b in msg.content if b.type == "text").strip()


CHANNEL = """A speech recognizer is reading SILENT speech: the speaker mouths English with the mouth closed and almost no \
air; a microphone on the throat picks it up. Its guesses keep the rhythm, the number of syllables and many vowel \
sounds, but confuse consonants that sound alike in the throat (b/p/m, t/d/n/l, k/g/ng, s/z/sh/ch/j, f/v/th) and often \
invent the end of the sentence with something generic. Its built-in language model prefers common phrases, so rare \
words (food and place names, medical words, Japanese words) get replaced by common words with a similar sound.
The speaker is a traveler; sentences are 5-11 words of everyday spoken English: questions to staff, requests, small \
talk, problems on a trip, often about traveling in Japan. Style: sentence case, final punctuation, numbers written \
as words, contractions (I'm, don't, we'd)."""

PROPOSE = CHANNEL + """

You get the recognizer's best guesses for ONE sentence, with how strongly the audio supports each. Write {k} \
DIFFERENT sentences the person may actually have said that are NOT already in the list. Each should fit the rhythm \
and syllable count of the guesses, keep words most guesses agree on, and replace uncertain words with sound-alikes \
that make a more sensible, specific sentence. Vary mainly the uncertain parts. One sentence per line, no numbering, \
no commentary."""

DECIDE = CHANNEL + """

You see candidate transcriptions of ONE utterance. Each has an audio-match score: the recognizer checked that exact \
sentence against the recording (a probability over this list; reliable about sounds and length, weak about meaning). \
Choose or write the sentence the person most likely said. Prefer candidates with strong audio support; override the \
audio only when a lower-scored candidate is clearly the more sensible sentence and differs only in sound-alike words. \
You may combine words from different candidates. Reply with the sentence only."""


JUDGE = CHANNEL + """

You see candidate transcriptions of ONE utterance, all close matches to the audio. The % is how well the recording \
supports each exact sentence (reliable about sounds and syllables, unreliable about meaning). Typical recognizer \
mistakes are a sound-alike content word that makes the sentence odd ("Where can I buy a pickup?" for "Where can I buy \
a ticket?", "My bag got fixed on the bus" for "My bag got lost on the bus"), a wrong small word ("a"/"the", \
"Can"/"Could"), or a generic invented ending.
Rules:
- Prefer a candidate as written. Choose a lower-% candidate when it is clearly the more natural thing a traveler would \
say and differs only in sound-alike words.
- You may change at most two words of one candidate, each into a word that sounds similar (same vowels and syllable \
count; b/p/m, t/d/n/l, k/g, s/z/sh/ch/j, f/v/th swap easily), and only if every candidate is unnatural there.
- Between equally natural options (Can/Could, a/the, early/earlier), keep the higher-% one.
Reply with JSON only: {"sentence": "...", "from": <candidate number, or 0 if edited>}"""


EDIT = """Here are close transcriptions of one silently spoken English sentence (best first). Write 5 new sentences, each \
made by changing 1-3 adjacent words of one of them into similar-sounding words (or taking words from another line) so \
that it becomes a natural thing a traveler would say. Keep everything else identical, including length and punctuation \
style. One per line, nothing else."""


def parse_lines(texts):
    out = []
    for t in texts:
        for line in t.splitlines():
            line = re.sub(r"^\s*(\d+[.)]|[-*])\s*", "", line).strip().strip('"')
            if 3 <= len(line.split()) <= 20:
                out.append(line)
    return out


# ------------------------------------------------------------------ steps

def load_pool(split, tags, variants=("plain", "prompt")):
    takes = {}
    for tag in tags:
        d = json.load(open(f"{M}/runs/lab/pool/{split}/nbest_{tag}.json"))
        for p, nb in d["nbest"].items():
            t = takes.setdefault(p, {"text": d["texts"][p], "cands": {}})
            for variant, lst in nb.items():
                if variant not in variants:
                    continue
                for rank, (h, s) in enumerate(lst):
                    h = spell_numbers(h)
                    key = norm(h)
                    if key:
                        t["cands"].setdefault(key, {"text": h, "src": []})["src"].append(f"{tag}:{variant}:{rank}")
    return takes


SPEEDS = []  # test-time speed variants to score as well (--tta)


def keys_for(tags):
    return list(tags) + [f"{t}@{s:g}" for t in tags for s in SPEEDS]


SURFACE = [False]


def gpu_score(split, tags, cands, out, prompt_too=False):
    """Score {path: [sentences]} under each run: one GPU job per run, in parallel; reuses earlier scores in out."""
    old = json.load(open(out)) if os.path.exists(out) else {}

    def one(tag):
        keys = [tag] + [f"{tag}@{s:g}" for s in SPEEDS]
        todo = {p: [c for c in cs if not all(k in old.get(p, {}).get(c, {}) for k in keys)] for p, cs in cands.items()}
        todo = {p: cs for p, cs in todo.items() if cs}
        if not todo:
            return {}
        tmp_in, tmp_out = f"{out}.{tag}.{os.getpid()}.todo.json", f"{out}.{tag}.{os.getpid()}.new.json"  # per process
        json.dump(todo, open(tmp_in, "w"))
        cmd = ["srun", f"--partition={os.environ.get('SLURM_PARTITION', 'gpu')}", "--gres=gpu:1", "--cpus-per-task=4", "--mem=48G", "--time=02:00:00",
               "--job-name=silently-score", "bash", "-c",
               f". {M}/lab/env.sh; {M}/.venv-train/bin/python {M}/lab/ascore.py score --tags {tag} "
               f"--split {split} --cands {tmp_in} --out {tmp_out} --speeds {','.join(['1'] + [f'{v:g}' for v in SPEEDS])}"
               + (" --prompt-too" if prompt_too else "") + (" --surface" if SURFACE[0] else "") + " --no-ilm"]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       env={**os.environ, **({"LAB_FINAL": "1"} if split == "test" else {})})
        return json.load(open(tmp_out))
    n = sum(map(len, cands.values()))
    print(f"scoring up to {n} candidates under {len(tags)} runs, one GPU job each...", flush=True)
    with ThreadPoolExecutor(len(tags)) as pool:
        news = list(pool.map(one, tags))
    import fcntl
    with open(out + ".lock", "w") as lock:  # another pipeline run may have added scores meanwhile: merge, don't clobber
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.exists(out):
            for p, cs in json.load(open(out)).items():
                for c, sc in cs.items():
                    old.setdefault(p, {}).setdefault(c, {}).update(sc)
        for new in news:
            for p, cs in new.items():
                for c, sc in cs.items():
                    old.setdefault(p, {}).setdefault(c, {}).update(sc)
        json.dump(old, open(out + ".tmp", "w"))
        os.replace(out + ".tmp", out)
    return old


def features(take, scores, tags, lm):
    rows = []
    for key, c in take["cands"].items():
        sc = scores[c["text"]]
        am = np.mean([sc[t] for t in keys_for(tags)])
        ilm = np.mean([sc.get(t + ":ilm", 0.0) for t in tags])
        rows.append((c["text"], am, ilm, lm.get(c["text"], 0.0), len(key.split()), len(c["src"])))
    return rows


def pick(rows, w):
    mu, lam, beta, vote = w
    s = [am - mu * ilm + lam * lm + beta * n + vote * np.log(v) for _, am, ilm, lm, n, v in rows]
    return int(np.argmax(s)), np.array(s)


def window_pick(rows, lam, delta):
    """Among candidates within delta nats of the acoustic best, the highest AM + lam*LM (lab/ideas/errors.md)."""
    am = np.array([r[1] for r in rows])
    s = am + lam * np.array([r[3] for r in rows])
    s[am < am.max() - delta] = -np.inf
    return int(np.argmax(s)), s


GRID = list(itertools.product((0, 0.1, 0.2, 0.3, 0.5), (0, 0.1, 0.2, 0.3, 0.5, 0.8), (-1, 0, 1, 2), (0, 0.5, 1)))


def tune(feats_by_take, refs, paths):
    """Best weights on a set of takes (minimum total word errors)."""
    best = None
    for w in GRID:
        e = sum(wer_one(refs[p], feats_by_take[p][pick(feats_by_take[p], w)[0]][0])[0] for p in paths)
        if best is None or e < best[0]:
            best = (e, w)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tags", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--propose", default="none", choices=("none", "local", "opus", "edit"))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--lm", action="store_true", help="use the local LLM's log-prob as a feature")
    ap.add_argument("--lm-shots", type=int, default=0, help="LM context: this many training sentences (0: 5 fixed lines)")
    ap.add_argument("--decide", default="none", choices=("none", "opus", "opus-text", "judge"))
    ap.add_argument("--weights", default="", help="mu,lam,beta,vote (else 2-fold CV on this split)")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--lam", type=float, default=0.4, help="window rule: LLM weight (fixed in advance)")
    ap.add_argument("--delta", type=float, default=3.5, help="window rule: acoustic window in nats (fixed in advance)")
    ap.add_argument("--variants", default="plain,prompt", help="which n-best variants to pool")
    ap.add_argument("--judge-model", default="claude-opus-5-5")
    ap.add_argument("--judge-effort", default="", help="output_config.effort for the judge (default: the model's)")
    ap.add_argument("--judge-vocab", default="", help="give the judge this word list (one per line)")
    ap.add_argument("--think", action="store_true", help="judge: Opus with extended thinking")
    ap.add_argument("--surface", action="store_true", help="acoustic scores: logsumexp over punctuation variants")
    ap.add_argument("--tta", default="", help="speeds to score as well, e.g. 0.93,1.07")
    ap.add_argument("--diag", action="store_true", help="also score the true sentences (diagnostic only, never picked)")
    a = ap.parse_args()
    if a.split == "test" and not os.environ.get("LAB_FINAL"):
        sys.exit("the test split is sealed (set LAB_FINAL=1 for the final scoring)")
    tags = a.tags.split(",")
    SPEEDS.extend(float(v) for v in a.tta.split(",") if v)
    SURFACE[0] = a.surface
    work = f"{M}/runs/lab/pipe/{a.split}"
    os.makedirs(work, exist_ok=True)
    cache = Cache(f"{work}/llm_cache.jsonl")
    takes = load_pool(a.split, tags, a.variants.split(","))
    paths = sorted(takes)
    refs = {p: takes[p]["text"] for p in paths}
    print(f"{len(paths)} takes, {np.mean([len(t['cands']) for t in takes.values()]):.1f} pooled candidates per take")
    oracle = wer([refs[p] for p in paths], [min((c["text"] for c in takes[p]["cands"].values()),
                                                key=lambda h: wer_one(refs[p], h)[0]) for p in paths])
    print(f"pool oracle WER {oracle:.1%}")

    score_file = f"{work}/{'surf' if a.surface else ''}scores.json"  # one store for every run's scores
    scores = gpu_score(a.split, tags, {p: [c["text"] for c in takes[p]["cands"].values()] for p in paths}, score_file)

    def rank_rows(p, lm):
        return features(takes[p], scores[p], tags, lm)

    lm = {}
    if a.lm:
        allc = sorted({c["text"] for p in paths for c in takes[p]["cands"].values()})
        pre = style_preamble(a.lm_shots) if a.lm_shots else None
        lm = dict(zip(allc, cache.get(f"lm{a.lm_shots or ''}:" + hashlib.sha1("\n".join(allc).encode()).hexdigest(),
                                      lambda: local_lm(allc, pre))))

    if a.propose != "none":
        def one(p):
            rows = rank_rows(p, lm)
            _, s = pick(rows, (0, 0, 0, 0))
            order = np.argsort(-s)[:a.top]
            prob = np.exp(s[order] - s[order].max())
            prob /= prob.sum()
            user = "\n".join(f"{i + 1}. ({100 * pr:.0f}%) {rows[j][0]}" for i, (j, pr) in enumerate(zip(order, prob)))
            sysmsg = PROPOSE.format(k=a.k)
            if a.propose == "edit":  # small sound-alike edits of the window's best (needs --lm)
                i, sw = window_pick(rows, a.lam, a.delta)
                top = [rows[j][0] for j in np.argsort(-sw)[:3] if np.isfinite(sw[j])]
                user = "\n".join(f"{k + 1}. {t}" for k, t in enumerate(top))
                got = cache.get("local-edit:" + user, lambda: local_chat(EDIT, user, n=2, temperature=0.7, max_tokens=300))
            elif a.propose == "local":
                got = cache.get("local-propose:" + user, lambda: local_chat(sysmsg, user, n=2))
            else:
                got = [cache.get("opus-propose:" + user, lambda: opus(sysmsg, user))]
            return p, [spell_numbers(x) for x in parse_lines(got)]
        with ThreadPoolExecutor(8) as pool:
            for p, new in pool.map(one, paths):
                for h in new:
                    takes[p]["cands"].setdefault(norm(h), {"text": h, "src": []})["src"].append("llm")
        oracle = wer([refs[p] for p in paths], [min((c["text"] for c in takes[p]["cands"].values()),
                                                    key=lambda h: wer_one(refs[p], h)[0]) for p in paths])
        print(f"pool oracle WER after proposals {oracle:.1%}")
        scores = gpu_score(a.split, tags, {p: [c["text"] for c in takes[p]["cands"].values()] for p in paths}, score_file)
        if a.lm:
            allc = sorted({c["text"] for p in paths for c in takes[p]["cands"].values()})
            pre = style_preamble(a.lm_shots) if a.lm_shots else None
        lm = dict(zip(allc, cache.get(f"lm{a.lm_shots or ''}:" + hashlib.sha1("\n".join(allc).encode()).hexdigest(),
                                      lambda: local_lm(allc, pre))))

    feats = {p: rank_rows(p, lm) for p in paths}
    if a.diag:  # would the acoustic score pick the truth if the truth were in the pool?
        ref_scores = gpu_score(a.split, tags, {p: [refs[p]] for p in paths}, f"{work}/refscores_{a.name}.json")
        n_wrong = n_search = 0
        for p in paths:
            i, s = pick(feats[p], (0, 0, 0, 0))
            if norm(feats[p][i][0]) == norm(refs[p]):
                continue
            n_wrong += 1
            n_search += np.mean([ref_scores[p][refs[p]][t] for t in tags]) > s[i]
        print(f"diagnostic: of {n_wrong} takes the acoustic pick gets wrong, the truth scores higher in {n_search} "
              f"(search errors: proposing the truth would fix them)")
    results = {}
    # acoustic only, and with tuned weights (2-fold CV: tune on one half, apply to the other)
    results["am"] = [feats[p][pick(feats[p], (0, 0, 0, 0))[0]][0] for p in paths]
    halves = [paths[0::2], paths[1::2]]
    cv = {}
    for k in range(2):
        w = tuple(map(float, a.weights.split(","))) if a.weights else tune(feats, refs, halves[1 - k])
        print(f"weights tuned on half {1 - k}: mu,lam,beta,vote = {w}")
        for p in halves[k]:
            cv[p] = feats[p][pick(feats[p], w)[0]][0]
    results["tuned"] = [cv[p] for p in paths]
    if lm:
        results["window"] = [feats[p][window_pick(feats[p], a.lam, a.delta)[0]][0] for p in paths]
        for lam, delta in ((0.2, 3.5), (0.6, 3.5), (0.4, 2.0), (0.4, 5.0), (0.4, 99)):  # sensitivity, not for picking
            hyps = [feats[p][window_pick(feats[p], lam, delta)[0]][0] for p in paths]
            print(f"  (sensitivity) window lam={lam} delta={delta}: WER {wer([refs[p] for p in paths], hyps):.1%}")
    w_all = tuple(map(float, a.weights.split(","))) if a.weights else tune(feats, refs, paths)
    print(f"weights tuned on all: {w_all}")

    if not lm:  # without the local LLM the "window" pick is just the acoustic best (λ = 0)
        results["window"] = list(results["am"])
    lam = a.lam if lm else 0.0
    if a.decide == "judge":  # Claude only where the window rule is unsure; edits must pass the acoustic check
        base = dict(zip(paths, results["window"]))
        asks = {}
        for p in paths:
            rows = feats[p]
            i, s_ = window_pick(rows, lam, a.delta)
            inw = [j for j in np.argsort(-s_) if np.isfinite(s_[j])][:10]
            post = np.exp((s_[inw] - s_[inw].max()) / 2)
            post /= post.sum()
            if len(inw) >= 2 and post[0] < 0.8:
                asks[p] = "Candidates:\n" + "\n".join(f"{k + 1}. {100 * pr:4.0f}%  {rows[j][0]}"
                                                     for k, (j, pr) in enumerate(zip(inw, post)))
        print(f"judge: asking Opus about {len(asks)} of {len(paths)} takes")
        judge_sys = JUDGE
        if a.judge_vocab:
            words = [w.strip() for w in open(a.judge_vocab) if w.strip()]
            judge_sys = JUDGE + ("\n\nWords and names this traveler is likely to use (a candidate with a sound-alike of one of these "
                                 "may really contain it; never insert one the audio candidates don't support):\n" + ", ".join(words))

        def ask(p):
            ck = ("opus-judge-think:" if a.think else "opus-judge:") if a.judge_model == "claude-opus-5-5" else \
                f"judge-{a.judge_model}:"
            ck += f"effort-{a.judge_effort}:" if a.judge_effort else ""
            raw = cache.get(ck + (f"vocab:{os.path.basename(a.judge_vocab)}:" if a.judge_vocab else "") + asks[p],
                            lambda: opus(judge_sys, asks[p], model=a.judge_model, thinking=a.think, tag="judge",
                                         effort=a.judge_effort or None))
            m = re.search(r'"sentence"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
            return p, spell_numbers(m.group(1)) if m else ""
        with ThreadPoolExecutor(8) as pool:
            said = dict(pool.map(ask, list(asks)))
        new = {p: [t] for p, t in said.items() if t and norm(t) not in takes[p]["cands"]}
        if new:
            extra = gpu_score(a.split, tags, new, score_file)
            for p, (t,) in new.items():
                takes[p]["cands"][norm(t)] = {"text": t, "src": ["opus"]}
                scores[p][t] = extra[p][t]
        final, n_new, n_rej = [], 0, 0
        jinfo = {p: {"asked": p in asks, "said": said.get(p, "")} for p in paths}
        for p in paths:
            t = said.get(p)
            if not t:
                final.append(base[p])
                continue
            am_best = max(r[1] for r in feats[p])
            key = norm(t)
            txt = takes[p]["cands"][key]["text"]
            am_t = np.mean([scores[p][txt][k] for k in keys_for(tags)])
            in_pool = key in {norm(r[0]) for r in feats[p]}
            if in_pool or am_t >= am_best - a.delta:
                final.append(txt)
                n_new += norm(txt) != norm(base[p])
                jinfo[p].update(accepted=True, edit=not in_pool, changed=norm(txt) != norm(base[p]))
            else:
                final.append(base[p])
                n_rej += 1
                jinfo[p].update(accepted=False, edit=True, changed=False)
        print(f"judge: changed {n_new} picks, {n_rej} edits failed the acoustic check")
        results["judge"] = final

    if a.decide in ("opus", "opus-text"):
        def decide(p):
            rows = feats[p]
            _, s = pick(rows, w_all)
            order = np.argsort(-s)[:a.top]
            prob = np.exp(s[order] - s[order].max())
            prob /= prob.sum()
            if a.decide == "opus-text":  # the old way: text guesses only
                user = "\n".join(f"{i + 1}. {rows[j][0]}" for i, j in enumerate(order))
            else:
                user = "Candidates (audio match):\n" + "\n".join(
                    f"{i + 1}. {100 * pr:4.1f}%  {rows[j][0]}" for i, (j, pr) in enumerate(zip(order, prob)))
            return spell_numbers(cache.get(f"opus-decide:{a.decide}:" + user, lambda: opus(DECIDE, user)))
        with ThreadPoolExecutor(8) as pool:
            results["opus"] = list(pool.map(decide, paths))

    # per-take details for confidence features (lab/confidence.py): the 15 best candidates by window score
    keys = keys_for(tags)
    details = {}
    for p in paths:
        rows = feats[p]
        i, s_ = window_pick(rows, lam, a.delta)
        order = list(np.argsort(-np.where(np.isfinite(s_), s_, -1e9)))[:15]
        details[p] = {"cands": [{"text": rows[j][0], "am": rows[j][1], "lm": rows[j][3], "inwin": bool(np.isfinite(s_[j])),
                                 "per": {k: scores[p][rows[j][0]].get(k) for k in keys},
                                 "src": takes[p]["cands"][norm(rows[j][0])]["src"]} for j in order],
                      "pool": len(rows), "judge": jinfo.get(p) if a.decide == "judge" else None}
    json.dump(details, open(f"{work}/details_{a.name}.json", "w"))

    rf = [refs[p] for p in paths]
    for k, hyps in results.items():
        exact = sum(norm(r) == norm(h) for r, h in zip(rf, hyps))
        print(f"{a.name} {k:6s}: WER {wer(rf, hyps):.1%}  exact {exact}/{len(rf)}")
    json.dump({"tags": tags, "args": vars(a), "results": {k: dict(zip(paths, v)) for k, v in results.items()},
               "refs": refs, "wer": {k: wer(rf, v) for k, v in results.items()}},
              open(f"{work}/result_{a.name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
