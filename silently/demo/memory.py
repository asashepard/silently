"""
memory.py: what the silent-speech demo remembers about you, as short notes, so Claude can get names and details right.

Nothing you say is stored. The last few settled sentences stay in this process's memory only (WINDOW, never written
to disk); every EVERY sentences, and when you stop, a fast model (Haiku) reads them with the notes it already has and
decides whether anything is worth remembering: people and how you know them, places, projects, words you use, plans.
Most of the time it adds nothing. What it keeps is its own one-line summary, in memory/notes.json (not in git).
Each sentence sent to the recognizer carries the notes; lab/recall.py picks the few that sound like the sentence's
candidates and Claude sees them when it settles the sentence.

EXPERIMENTAL, OFF BY DEFAULT: the demo loads this only with --memory, and the recognizer ignores the notes unless it
runs with SILENTLY_MEMORY=1 (Modal) or --memory (lab/serve.py). Not yet shown to help (lab/NOTEBOOK.md 2026-10-30).
Tests: python lab/recall.py (matching), lab/memory_sessions/*.txt with `try` below (the note-taker),
python lab/memory_ab.py (does Claude do better with notes?).

    python -m silently.demo.memory show                 the notes
    python -m silently.demo.memory add "Alex lives in Boston." --pin    a note by hand (--pin: shown with matches)
    python -m silently.demo.memory forget n4            delete one note
    python -m silently.demo.memory clear                delete them all
    python -m silently.demo.memory try sentences.txt --path scratch.json    feed sentences as if spoken (--path: not yours)
    python -m silently.demo.memory recall "candidate one" "candidate two" ...   which notes a sentence would get
"""

import argparse
import collections
import json
import os
import re
import sys
import threading
import time

from silently.keys import key
from silently.paths import MEMORY_DIR
from silently.recognizer import recall

PATH = os.path.join(MEMORY_DIR, "notes.json")
MODEL = "claude-haiku-5-5"
WINDOW = 12        # recent sentences kept in RAM for the note-taker
EVERY = 6          # sentences between note-taking passes
MAX_NOTES = 200    # past this, the least used unpinned notes go
MAX_SENT = 40      # notes sent with each sentence (the recognizer picks a few of them)
THINK = os.environ.get("SILENTLY_MEMORY_THINK", "off")  # the note-taker: "off" (fast) or an effort ("low": thinks briefly)

SYSTEM = """You keep a small memory about one person, to help a speech recognizer that reads their SILENT speech get \
names, places and specific words right. You get the notes you already have and the last few sentences the \
recognizer heard. The sentences can contain recognition errors: odd words, wrong names, sentences that make no sense.

Decide whether anything in the sentences is worth remembering for weeks: people (name and how they relate to the \
speaker), places, organizations, projects, products, technical words or jargon they use, recurring topics, firm plans \
with dates, stable preferences. Most of the time nothing is: small talk, passing moods, one-off requests and anything \
you are unsure the recognizer got right are NOT worth a note. When unsure, wait; you will see more sentences later.

Rules:
- Write each note as one short third-person sentence in your own words, at most 20 words, about who or what \
something is, not about a passing conversation ("Priya Patel founded EchoBox, an app that synthesizes voices.", not "Priya \
asked a question."). Never quote what was said. Write numbers and times as words ("Monday at two thirty").
- Each person gets their own note, and only one: if a note about them exists, update it.
- Only what the sentences say. Never add a surname, title or detail that was not said.
- "keys": the exact spellings of the names and rare words in the note (people, places, products, jargon), the words a \
recognizer would get wrong. Never common words, days, dates or numbers.
- Prefer updating an existing note over adding a near duplicate. Drop a note only if the sentences show it is wrong.
- Never store passwords, codes, account or card numbers, addresses, phone numbers, or health details about anyone \
other than the speaker.
Reply with JSON only: {"add": [{"text": "...", "keys": ["..."]}], "update": [{"id": "n3", "text": "...", "keys": \
["..."]}], "drop": ["n7"]} (empty lists when there is nothing to do)."""


def first(keys):
    """A note's lead word: the first word of its first key ("Katrina" for ["Katrina Shaw", "Cboard"])."""
    return recall.fold(keys[0].split()[0]) if keys and keys[0].split() else ""


class Memory:
    def __init__(self, path=PATH, model=MODEL, every=EVERY, verbose=True, think=THINK):
        self.path, self.model, self.every, self.verbose, self.think = path, model, every, verbose, think
        self.lock = threading.Lock()
        self.window = collections.deque(maxlen=WINDOW)  # RAM only
        self.new = 0              # sentences since the last pass
        self.busy = False
        self.client = None
        self.notes = self._load()

    def _load(self):
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                return json.load(f)["notes"]
        return []

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"notes": self.notes}, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)

    def for_request(self):
        """The notes sent with one sentence: pinned first, then the most used."""
        with self.lock:
            ns = sorted(self.notes, key=lambda n: (not n.get("pinned"), -n.get("used", 0)))[:MAX_SENT]
            return [{k: n[k] for k in ("id", "text", "keys", "pinned") if k in n} for n in ns]

    def used(self, ids):
        """The recognizer showed these notes to Claude (kept: notes that never help go first when trimming)."""
        with self.lock:
            for n in self.notes:
                if n["id"] in ids:
                    n["used"] = n.get("used", 0) + 1

    def heard(self, text):
        """A settled sentence (not "say again?", not filler). Kept in RAM; every EVERY sentences the note-taker runs."""
        text = (text or "").strip()
        if not text:
            return
        with self.lock:
            self.window.append(text)
            self.new += 1
            due = self.new >= self.every and not self.busy
        if due:
            self.flush(wait=False)

    def flush(self, wait=True):
        """Run the note-taker on the recent sentences now (wait=False: in the background)."""
        with self.lock:
            if self.busy or not self.new:
                return
            self.busy, self.new = True, 0
            sentences = list(self.window)
        t = threading.Thread(target=self._pass, args=(sentences,), daemon=True)
        t.start()
        if wait:
            t.join()

    def _pass(self, sentences):
        try:
            reply = self._ask(sentences)
            changes = self._apply(reply)
            if self.verbose and changes:
                print("  [memory] " + "; ".join(changes), flush=True)
        except Exception as e:
            print(f"  (memory: note-taker failed: {e})", flush=True)
        finally:
            with self.lock:
                self.busy = False

    def _ask(self, sentences):
        with self.lock:
            have = "\n".join(f"{n['id']}: {n['text']}" + (f"  (keys: {', '.join(n['keys'])})" if n.get("keys") else "")
                             for n in self.notes) or "(none yet)"

        from silently.demo.client import cloud_credentials, cloud_memory
        u, tok = cloud_credentials()
        if u and tok:
            return cloud_memory(have, sentences)

        if self.client is None:
            import anthropic
            from silently.keys import key
            self.client = anthropic.Anthropic(api_key=key("ANTHROPIC_API_KEY"), max_retries=2, timeout=30.0)
        user = f"Notes you have:\n{have}\n\nRecent sentences, oldest first:\n" + "\n".join(f"- {s}" for s in sentences)
        # thinking off: a quick, system-1 call (Haiku 5.5 thinks by default, and that thinking used up max_tokens
        # before any reply in a third of the passes). No temperature: current models take only the default; a pass
        # can miss a fact that the next keeps, since every sentence is in two passes (WINDOW = 2 * EVERY)
        kw = ({"thinking": {"type": "disabled"}, "max_tokens": 800} if self.think == "off" else
              {"output_config": {"effort": self.think}, "max_tokens": 4000})
        msg = self.client.messages.create(model=self.model, system=SYSTEM, messages=[{"role": "user", "content": user}],
                                          **kw)
        if msg.stop_reason == "max_tokens":
            raise RuntimeError("reply cut off at max_tokens")
        return "".join(b.text for b in msg.content if b.type == "text")

    def _apply(self, reply):
        m = re.search(r"\{.*\}", reply, re.S)
        if not m:
            return []
        ops = json.loads(m.group(0))
        changes = []
        with self.lock:
            byid = {n["id"]: n for n in self.notes}
            today = time.strftime("%Y-%m-%d")
            for d in ops.get("drop") or []:
                if d in byid and not byid[d].get("pinned"):
                    self.notes.remove(byid.pop(d))
                    changes.append(f"dropped {d}")
            for u in ops.get("update") or []:
                n = byid.get(u.get("id"))
                if n and u.get("text") and not n.get("pinned"):
                    n.update(text=u["text"].strip(), keys=list(u.get("keys") or n.get("keys", [])), updated=today)
                    changes.append(f"{n['id']} now: {n['text']}")
            for a in ops.get("add") or []:
                if not a.get("text"):
                    continue
                # the same sentence is in two passes: a note led by an existing note's first key (the same person or
                # thing) updates that note instead of adding a near duplicate
                lead = first(a.get("keys"))
                same = [n for n in self.notes if lead and first(n.get("keys")) == lead
                        and not n.get("pinned")]
                if same:
                    same[0].update(text=a["text"].strip(), keys=list(dict.fromkeys(same[0]["keys"] + a["keys"])),
                                   updated=today)
                    changes.append(f"{same[0]['id']} now: {same[0]['text']}")
                    continue
                nid = "n" + str(1 + max([int(n["id"][1:]) for n in self.notes if n["id"][1:].isdigit()] or [0]))
                self.notes.append({"id": nid, "text": a["text"].strip(), "keys": list(a.get("keys") or []),
                                   "added": today, "updated": today, "used": 0})
                changes.append(f"{nid}: {a['text'].strip()}")
            if len(self.notes) > MAX_NOTES:
                keep = sorted(self.notes, key=lambda n: (not n.get("pinned"), -n.get("used", 0), n.get("updated", "")))
                self.notes = keep[:MAX_NOTES]
            if changes:
                self.save()
        return changes

    def add(self, text, keys=(), pinned=False):
        with self.lock:
            nid = "n" + str(1 + max([int(n["id"][1:]) for n in self.notes if n["id"][1:].isdigit()] or [0]))
            today = time.strftime("%Y-%m-%d")
            self.notes.append({"id": nid, "text": text, "keys": list(keys), "pinned": pinned, "added": today,
                               "updated": today, "used": 0})
            self.save()
        return nid


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("show")
    p = sub.add_parser("add")
    p.add_argument("text")
    p.add_argument("--keys", nargs="*", default=[])
    p.add_argument("--pin", action="store_true", help="always shown to Claude (who you are)")
    p = sub.add_parser("forget")
    p.add_argument("ids", nargs="+")
    sub.add_parser("clear")
    p = sub.add_parser("try", help="feed sentences from a file as if spoken, then show what it kept")
    p.add_argument("file")
    p.add_argument("--path", default=PATH, help="notes file to use (default: yours)")
    p.add_argument("--every", type=int, default=EVERY)
    p.add_argument("--think", default=THINK, help="off (default) or an effort: low, medium")
    p = sub.add_parser("recall", help="which notes a sentence with these candidates would get")
    p.add_argument("candidates", nargs="+")
    a = ap.parse_args()

    if a.command == "try":
        mem = Memory(a.path, every=a.every, think=a.think)
        for line in open(a.file, encoding="utf-8"):
            if line.strip():
                mem.heard(line.strip())
                while mem.busy:
                    time.sleep(0.1)
        mem.flush()
        a.command = "show"
    else:
        mem = Memory()
    if a.command == "show":
        for n in mem.notes:
            print(f"{n['id']:>4} {'*' if n.get('pinned') else ' '} {n['text']}"
                  + (f"   [{', '.join(n['keys'])}]" if n.get("keys") else "") + f"   (used {n.get('used', 0)})")
        print(f"({len(mem.notes)} notes in {mem.path})")
    elif a.command == "add":
        print(mem.add(a.text, a.keys, a.pin))
    elif a.command == "forget":
        mem.notes = [n for n in mem.notes if n["id"] not in a.ids]
        mem.save()
    elif a.command == "clear":
        mem.notes = []
        mem.save()
    elif a.command == "recall":
        cands = [(c, 1.0 / len(a.candidates)) for c in a.candidates]
        print(recall.context(mem.for_request(), cands) or "(no notes apply)")


if __name__ == "__main__":
    main()
