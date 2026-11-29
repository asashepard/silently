"""recall.py: which of the speaker's memory notes (tools/memory.py) to show Claude for one sentence.

The laptop sends its notes with each sentence; the judge (serve.py Decoder.ask) gets the few that match the sentence's
candidates. Matching is by word, by sound in the throat channel (the consonant classes the recognizer confuses: b/p/m,
t/d/n/l, k/g/ng, s/z/sh/ch/j, f/v/th, so "Martin" still finds a note when a candidate says "marten" or "Mardin"), and by
spelling (character trigrams). Pure Python: it runs on the GPU service and on the laptop alike.

A note: {"id": "n3", "text": "Martín is a co-founder of Cboard and has ALS.", "keys": ["Martín", "Cboard"], "pinned": false}
"""
import math
import re
import unicodedata

STOP = set("""a an the and or but if of to in on at by for with from up out about into over after before than then so
as is are was were be been being am do does did done have has had having i me my we our you your he him his she her it
its they them their this that these those there here what which who whom whose when where why how all any both each few
more most other some such no nor not only own same too very can could will would shall should may might must just don't
i'm it's that's let's let get got go going make made please yes okay ok oh well also really still now""".split())

# throat-channel sound classes (lab/pipeline.py CHANNEL): letters that come out alike map to one symbol
DIGRAPHS = [("tch", "S"), ("sch", "SK"), ("th", "F"), ("sh", "S"), ("ch", "S"), ("ph", "F"), ("ck", "K"), ("ng", "K"),
            ("qu", "KW"), ("gh", ""), ("wh", "W")]
SINGLE = {**dict.fromkeys("bpm", "B"), **dict.fromkeys("tdnl", "T"), **dict.fromkeys("kgcqx", "K"),
          **dict.fromkeys("szj", "S"), **dict.fromkeys("fv", "F"), "r": "R", "w": "W"}


def fold(word):
    """Lowercase ASCII letters only: "Martín" -> "martin"."""
    w = unicodedata.normalize("NFKD", word).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", w)


def skeleton(word):
    """The word's consonant classes in order, repeats merged: "Martin" and "marten" -> "BRT"."""
    w = fold(word)
    for a, b in DIGRAPHS:
        w = w.replace(a, b.lower())  # as plain letters of their class ("th" -> "f"), mapped below
    out = []
    for ch in w:
        s = SINGLE.get(ch, "")  # vowels, h and y carry no consonant class
        if s and (not out or out[-1] != s):
            out.append(s)
    return "".join(out)


def words(text):
    return [w for w in re.findall(r"[A-Za-zÀ-ÿ'][A-Za-zÀ-ÿ'-]*", text) if fold(w) not in STOP and len(fold(w)) >= 3]


def trigrams(word):
    w = f"_{fold(word)}_"
    return {w[i:i + 3] for i in range(len(w) - 2)}


def match(a, b):
    """How much word a (from a note) and word b (from a candidate) are the same word: 1 same spelling, 0.6 the same
    throat sound, else up to 0.5 for a similar spelling."""
    fa, fb = fold(a), fold(b)
    if fa == fb:
        return 1.0
    ta, tb = trigrams(a), trigrams(b)
    j = len(ta & tb) / len(ta | tb)
    # the same throat sound: same consonant classes, same number of syllables, and some of the spelling. The classes
    # alone are coarse: on real candidate lists "Boston" met "best", "Mondays" "minus", "Canada" "can't"
    if (skeleton(a) == skeleton(b) and syllables(fa) == syllables(fb) and j >= 0.2
            and (len(skeleton(a)) >= 3 or fa[0] == fb[0])):
        return 0.6
    return 0.8 * j if j >= 0.4 else 0.0


def syllables(w):
    """Vowel groups, a silent final e dropped: "Haley" 2, "Hailey" 2, "Canada" 3, "can't" 1."""
    n = len(re.findall(r"[aeiouy]+", w))
    return max(1, n - (1 if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1 else 0))


def pick(notes, candidates, k=6, pinned=3, floor=1.0, plain=0.25):
    """The notes to show for one sentence: up to k notes that match the candidates, and with them up to `pinned` pinned
    notes (who the speaker is). None when no note matches: the request is then exactly as without memory (on 60 cached
    CV sentences with no names, a pinned note shown with every one made Claude a little worse). candidates: [(text,
    probability)], best first. A note's keys (names, rare words) count fully, its other words by `plain` (they match
    common words: a note about trains for "train ticket to Boston")."""
    if not notes:
        return []
    weight = {}  # candidate word -> how much the candidates support it (probability mass of those that contain it)
    for text, p in candidates:
        for w in set(words(text)):
            weight[w] = weight.get(w, 0.0) + max(float(p), 0.02)
    if not weight:
        return []
    def terms(n):  # [(words, weight)]: each key as a whole ("Voice Back" needs both words), each other word alone
        keys = [words(k) or k.split() for k in n.get("keys", [])]
        inkeys = {fold(w) for k in keys for w in k}
        return [(k, 1.0) for k in keys if k] + [([w], plain) for w in dict.fromkeys(words(n["text"]))
                                                if fold(w) not in inkeys]
    df = {}
    for n in notes:
        for ws, _ in terms(n):
            f = " ".join(fold(w) for w in ws)
            df[f] = df.get(f, 0) + 1
    scored = []
    for n in notes:
        if n.get("pinned"):
            continue
        score = 0.0
        for ws, wt in terms(n):
            # a word only in a few weak candidates counts little (twenty candidates hold many stray words)
            best = min(max((match(w, c) * min(1.0, 0.1 + 2 * q) for c, q in weight.items()), default=0.0) for w in ws)
            score += best * wt * (1.0 + math.log(len(notes) / df.get(" ".join(fold(w) for w in ws), 1)))
        if score >= floor:
            scored.append((score, n))
    if not scored:
        return []
    scored.sort(key=lambda x: -x[0])
    return [n for n in notes if n.get("pinned")][:pinned] + [n for _, n in scored[:k]]


def context(notes, candidates, **kw):
    """The block put before the candidates in Claude's message ("" when no note applies)."""
    return block(pick(notes, candidates, **kw))


def block(chosen):
    if not chosen:
        return ""
    return ("Notes about the speaker, from earlier conversations. Use them for names, places and words this person "
            "uses, but only where a candidate sounds like them; the sentence may be about something else:\n"
            + "\n".join(f"- {n['text']}" for n in chosen) + "\n\n")


if __name__ == "__main__":  # python -m silently.recognizer.recall
    NOTES = [
        {"id": "n1", "text": "Alex is an engineer building a throat-worn silent speech wearable.",
         "keys": ["Alex"], "pinned": True},
        {"id": "n2", "text": "Martin Alvarez co-founded KeyBoard, an assistive typing app.",
         "keys": ["Martin", "Alvarez", "KeyBoard"]},
        {"id": "n3", "text": "Priya Patel founded EchoBox, an app that synthesizes voices.", "keys": ["Priya", "Patel", "EchoBox"]},
        {"id": "n4", "text": "Hannah Brooks is a director at the Speech Research Foundation.", "keys": ["Hannah", "Brooks", "Speech Research Foundation"]},
        {"id": "n5", "text": "Alex trains the recognizer on Modal.", "keys": ["Modal"]},
        {"id": "n6", "text": "Alex has a meeting with David Chen of NorthStar on Monday.",
         "keys": ["David", "Chen", "NorthStar"]},
    ]
    CASES = [  # (candidates, the notes that should come back besides the pinned one)
        ([("I have a call with marten from key board at noon.", .5), ("I have a call with Martin from the board at noon.", .3)], {"n2"}),
        ([("Did Priya ever write back about the echo box app?", .6), ("Did Priya ever write back about the echo back up?", .4)], {"n3"}),
        ([("Where can I buy a train ticket to Boston?", .7), ("Where can I buy a train ticket to Austin?", .3)], set()),
        ([("Push the new models to model before the demo.", .6), ("Put the new model so mobile before the demo.", .4)], {"n5"}),
        ([("Hannah from the speech research foundation wrote back.", .5), ("Hannah from the house foundation wrote back.", .5)], {"n4"}),
        ([("Could you pass the salt, please?", 1.0)], set()),
        ([("My meeting with David is on Monday morning.", .6), ("My meeting with day is on Monday morning.", .4)], {"n6"}),
    ]
    ok = 0
    for cands, want in CASES:
        got = {n["id"] for n in pick(NOTES, cands)} - {"n1"}
        ok += got == want
        print(f"{'ok  ' if got == want else 'MISS'} {cands[0][0]!r}: {sorted(got)} (want {sorted(want)})")
    print(f"{ok}/{len(CASES)}")
