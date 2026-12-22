"""judge_prompts.py (night 3): judge prompt variants tried by CV (lab/judge3.py). JUDGE (lab/pipeline.py) is the served one."""
import numpy as np

from silently.recognizer import pipeline as P

# R1: more candidates, the per-position disagreement made explicit, combining candidates allowed
RICH = P.CHANNEL + """

You see candidate transcriptions of ONE utterance from several recognizers, best-supported first. The % is how well \
the recording supports each exact sentence: reliable about rhythm, syllables and vowels, unreliable about meaning and \
consonants. The true sentence is often in the list but often NOT first; sometimes no candidate is fully right and the \
truth mixes parts of several. Typical mistakes: a sound-alike content word that makes the sentence odd ("Where can I \
buy a pickup?" for "Where can I buy a ticket?"), a wrong small word ("a"/"the", "Can"/"Could"), a generic invented ending.
How to decide:
1. Find what most candidates agree on; that part is very likely right.
2. Where they differ, prefer the option that makes the most natural, specific thing a traveler would say, as long as \
it is among the candidates or sounds like them (same syllable count, same vowels).
3. You may combine parts of different candidates, or change up to three words into sound-alikes (b/p/m, t/d/n/l, k/g, \
s/z/sh/ch/j, f/v/th swap easily), if no candidate is natural there.
4. Between equally natural options, keep the higher-% one.
Reply with JSON only: {"sentence": "...", "from": <candidate number, or 0 if combined/edited>}"""


def rich_user(n=15, delta=5.0):
    def fn(r, order, post):
        am = r["am"] if "am" in r else np.nan_to_num(r["S"], nan=-1e4).mean(0)
        o = [j for j in np.argsort(-am) if am[j] >= am.max() - delta][:n]
        p = np.exp((am[o] - am[o].max()) / 2)
        p /= p.sum()
        return "Candidates:\n" + "\n".join(f"{i + 1}. {100 * q:4.0f}%  {r['cands'][j]}" for i, (j, q) in enumerate(zip(o, p)))
    return fn


def lm_user(lm, lam=0.4, n=15, delta=5.0):
    """rich_user, but candidates ordered and weighted by acoustic + lam * local-LM log-prob (window still acoustic)."""
    def fn(r, order, post):
        am = r["am"] if "am" in r else np.nan_to_num(r["S"], nan=-1e4).mean(0)
        l = np.array([lm[r["path"]][c][0] for c in r["cands"]])
        s = am + lam * l
        o = [j for j in np.argsort(-s) if am[j] >= am.max() - delta][:n]
        p = np.exp((s[o] - s[o].max()) / 2)
        p /= p.sum()
        return "Candidates:\n" + "\n".join(f"{i + 1}. {100 * q:4.0f}%  {r['cands'][j]}" for i, (j, q) in enumerate(zip(o, p)))
    return fn


# R2nj: RICH without the Japan prior (fold 0: Claude wrote "Kyoto" for "Boston"; the recorded sentences are travel and
# everyday life anywhere, with many names of people, cities and places)
CHANNEL_NJ = P.CHANNEL.replace(
    "The speaker is a traveler; sentences are 5-11 words of everyday spoken English: questions to staff, requests, small "
    "talk, problems on a trip, often about traveling in Japan.",
    "Sentences are 4-12 words of everyday spoken English: questions to staff, requests, small talk, plans, problems on a "
    "trip or at home, anywhere in the world; names of people, cities, places and foods are common.")
assert CHANNEL_NJ != P.CHANNEL
RICH_NJ = RICH.replace(P.CHANNEL, CHANNEL_NJ).replace("the most natural, specific thing a traveler would say",
                                                       "the most natural, specific thing a person would say")


def agree_user(n=20, delta=8.0):
    """rich_user plus, per candidate, how many recognizers proposed it (agreement between independent models)."""
    def fn(r, order, post):
        am = r["am"] if "am" in r else np.nan_to_num(r["S"], nan=-1e4).mean(0)
        o = [j for j in np.argsort(-am) if am[j] >= am.max() - delta][:n]
        p = np.exp((am[o] - am[o].max()) / 2)
        p /= p.sum()
        gens = sorted({g for v in r["src"].values() for g, _, _ in v})
        lines = []
        for i, (j, q) in enumerate(zip(o, p)):
            c = r["cands"][j]
            hits = len({g for g, _, _ in r["src"][c]})
            lines.append(f"{i + 1}. {100 * q:4.0f}%  [{hits}/{len(gens)}]  {c}")
        return ("Candidates (% = audio support; [k/n] = how many of the n recognizers proposed it):\n" + "\n".join(lines))
    return fn


DUR = None


def dur_user(n=20, delta=8.0):
    """rich_user plus the utterance's length and the syllable count it suggests (this speaker: 2.4-3.6 syllables/s,
    median 3.0, over the recorded takes after trimming)."""
    import json
    global DUR
    if DUR is None:
        DUR = json.load(open(f"{P.M}/runs/lab/n3/durations.json"))
    base = rich_user(n, delta)

    def fn(r, order, post):
        s = DUR[r["path"]]
        return (f"The utterance lasted {s:.1f} s, which at this speaker's pace is about {2.4 * s:.0f}-{3.6 * s:.0f} "
                f"syllables.\n" + base(r, order, post))
    return fn


# RICH_SURE (after the freeze, for "say again?"): RICH, and Claude also says how sure it is of the sentence
RICH_SURE = RICH.replace(
    '''Reply with JSON only: {"sentence": "...", "from": <candidate number, or 0 if combined/edited>}''',
    '''Also judge how sure you are that your sentence is what was said: "high" (clearly right), "medium" (a detail may be
wrong) or "low" (the meaning may be wrong).
Reply with JSON only: {"sentence": "...", "from": <candidate number, or 0 if combined/edited>, "sure": "high|medium|low"}''')
assert RICH_SURE != RICH


# RICH_FAST (after the freeze, for latency): RICH, told to answer at once (RICH makes Opus think ~5 s per call)
RICH_FAST = RICH.replace("Reply with JSON only:", "Answer at once, without deliberating at length. Reply with JSON only:")
assert RICH_FAST != RICH

# RICH_FAST_NJ (served since 2026-10-28): RICH_FAST without the traveler/Japan prior (R2nj's wording). On the read
# sentences, which are travel sentences, R2nj cost 0.4 points (CV 17.5 -> 17.9%); live, on free speech, the travel prior
# pulled Claude's rewrites toward hotel phrases ("I don't know." -> "Is there any room at the hotel?")
RICH_FAST_NJ = RICH_NJ.replace("Reply with JSON only:", "Answer at once, without deliberating at length. Reply with JSON only:")
assert RICH_FAST_NJ != RICH_NJ and "traveler" not in RICH_FAST_NJ and "in Japan" not in RICH_FAST_NJ


# RICH_FAST_DOM (2026-10-30, lab/newdom.py): RICH_FAST_NJ, with the sentences described so coding-agent requests and
# talk about the speaker's own work are expected too
CHANNEL_DOM = CHANNEL_NJ.replace(
    "Sentences are 4-12 words of everyday spoken English: questions to staff, requests, small talk, plans, problems on a "
    "trip or at home, anywhere in the world; names of people, cities, places and foods are common.",
    "Sentences are 3-14 words of spoken English. Some are everyday: requests, small talk, plans, travel. Many are "
    "instructions to a coding assistant or talk about software and the speaker's own work: run, fix, commit, the tests, "
    "the API, the database, a branch, an error, a training job; names of people, products and tools are common.")
assert CHANNEL_DOM != CHANNEL_NJ
RICH_FAST_DOM = RICH_FAST_NJ.replace(CHANNEL_NJ, CHANNEL_DOM)
assert RICH_FAST_DOM != RICH_FAST_NJ


# RICH_FAST_OPEN (2026-10-30, for live free speech): RICH_FAST_NJ with no topic at all. The travel prior pulled live
# rewrites toward hotel phrases, the coding one (RICH_FAST_DOM) toward computers ("on YouTube" -> "on my computer").
# Not scored yet
CHANNEL_OPEN = CHANNEL_NJ.replace(
    "Sentences are 4-12 words of everyday spoken English: questions to staff, requests, small talk, plans, problems on a "
    "trip or at home, anywhere in the world; names of people, cities, places and foods are common.",
    "Sentences are spoken English on any topic; names of people, places and products are common.").replace(
    "(food and place names, medical words, Japanese words)", "(names, technical words, foreign words)")
assert CHANNEL_OPEN != CHANNEL_NJ and "Japan" not in CHANNEL_OPEN and "trip" not in CHANNEL_OPEN
RICH_FAST_OPEN = RICH_FAST_NJ.replace(CHANNEL_NJ, CHANNEL_OPEN)
assert RICH_FAST_OPEN != RICH_FAST_NJ


# RICH_FAST_RUN (2026-10-30, lab/stitch.py): RICH_FAST_DOM for run-on speech: the clip may hold several sentences in a row
RICH_FAST_RUN = RICH_FAST_DOM.replace(
    "Sentences are 3-14 words of spoken English.",
    "A clip may hold one sentence or several in a row, with little or no pause between them, each 3-14 words of spoken English; "
    "keep every one of them, and don't merge or drop any.")
assert RICH_FAST_RUN != RICH_FAST_DOM


# 2026-10-30, night 4 (MONA LISA, arXiv 2403.05583: an LLM does better with diverse hypotheses, and worse with scores in the
# prompt): the list Claude sees = every generator's best + the rest chosen for support and difference (MMR); optionally no %
def _word_dist(a, b):
    a, b = set(P.norm(a).split()), set(P.norm(b).split())
    return 1 - len(a & b) / max(1, len(a | b))


def diverse_list(r, n=20, w=10.0, nearest=150):
    am = r["am"]
    index = {c: j for j, c in enumerate(r["cands"])}
    out = sorted({index[c] for c, v in r["src"].items() if any(k == 0 for _, k, _ in v)}, key=lambda j: -am[j])[:n]
    rest = [j for j in np.argsort(-am) if j not in out][:nearest]
    d = {j: min(_word_dist(r["cands"][j], r["cands"][i]) for i in out) for j in rest}
    while len(out) < n and rest:
        k = max(rest, key=lambda j: (am[j] - am.max()) + w * d[j])
        rest.remove(k)
        out.append(k)
        for j in rest:
            d[j] = min(d[j], _word_dist(r["cands"][j], r["cands"][k]))
    return sorted(out, key=lambda j: -am[j])


def diverse_user(n=20, w=10.0, scores=True):
    def fn(r, order, post):
        o = diverse_list(r, n, w)
        am = r["am"][o]
        p = np.exp((am - am.max()) / 2)
        p /= p.sum()
        if scores:
            return "Candidates:\n" + "\n".join(f"{i + 1}. {100 * q:4.0f}%  {r['cands'][j]}" for i, (j, q) in enumerate(zip(o, p)))
        return "Candidates:\n" + "\n".join(f"{i + 1}. {r['cands'][j]}" for i, j in enumerate(o))
    return fn


_PCT = ("The % is how well the recording supports each exact sentence: reliable about rhythm, syllables and vowels, unreliable "
        "about meaning and consonants.")
assert _PCT in RICH
RICH_FAST_OPEN_NP = RICH_FAST_OPEN.replace(_PCT, "They come from different recognizers, which are reliable about rhythm, syllables and "
                                           "vowels and unreliable about meaning and consonants.").replace(
    "Between equally natural options, keep the higher-% one.", "Between equally natural options, keep the one listed first.")
assert "%" not in RICH_FAST_OPEN_NP


# 2026-10-31, night 4: per-word evidence. Claude sits ~5 points above the best of its list on CV: it can't tell which candidate is right. The list + a confusion network:
# each word slot of the top candidate, with the alternatives the other candidates put there and their share of the support
def word_slots(r, order, post, top=4):
    import difflib
    words = lambda c: [w.strip(".,?!;:\"").lower() for w in c.split()]  # noqa: E731
    base = words(r["cands"][order[0]])
    slots = [{} for _ in base]
    ins = [{} for _ in range(len(base) + 1)]
    for j, p in zip(order, post):
        w = words(r["cands"][j])
        for tag, a0, a1, b0, b1 in difflib.SequenceMatcher(None, base, w, autojunk=False).get_opcodes():
            if tag == "equal":
                for k in range(a1 - a0):
                    slots[a0 + k][base[a0 + k]] = slots[a0 + k].get(base[a0 + k], 0) + p
            elif tag == "replace":
                alt = " ".join(w[b0:b1])
                for k in range(a0, a1):
                    slots[k][alt] = slots[k].get(alt, 0) + p / (a1 - a0)
            elif tag == "delete":
                for k in range(a0, a1):
                    slots[k]["(nothing)"] = slots[k].get("(nothing)", 0) + p
            else:
                alt = " ".join(w[b0:b1])
                ins[a0][alt] = ins[a0].get(alt, 0) + p
    out = []
    for k, s in enumerate(slots):
        tot = sum(s.values()) or 1
        items = sorted(s.items(), key=lambda x: -x[1])[:top]
        if len(items) == 1 and items[0][1] / tot > 0.97:
            out.append(items[0][0])
        else:
            out.append("[" + " / ".join(f"{a} {100 * v / tot:.0f}%" for a, v in items) + "]")
    return " ".join(out)


def slots_user(n=20, delta=8.0):
    list_fn = rich_user(n, delta)

    def fn(r, order, post):
        am = r["am"]
        o = [j for j in np.argsort(-am) if am[j] >= am.max() - delta][:n]
        p = np.exp((am[o] - am[o].max()) / 2)
        p /= p.sum()
        return list_fn(r, order, post) + "\n\nWord by word, what the candidates put in each place (share of support; plain words are agreed):\n" + word_slots(r, o, p)
    return fn


RICH_FAST_OPEN_SLOTS = RICH_FAST_OPEN.replace(
    "How to decide:", "You also get the same list word by word: places where the recognizers agree are very likely right, bracketed places are where they disagree, "
    "and any option there may be the true word even with a small share.\nHow to decide:")
assert RICH_FAST_OPEN_SLOTS != RICH_FAST_OPEN


# Speech-style-aware acoustic-error priors for callers / server (default "silent" keeps CHANNEL_OPEN unchanged)
CHANNEL_WHISPER = (
    "A speech recognizer is reading WHISPERED speech picked up by a microphone on the speaker's throat: the speaker "
    "whispers softly with airflow and no vocal-cord voicing. Its guesses keep the rhythm, syllables and most vowels, "
    "but frequently confuse voiced/unvoiced consonant pairs (b/p, d/t, g/k, v/f, z/s, j/ch) and drop soft word endings "
    "or quiet function words. Its built-in language model prefers common phrases, so rare words (names, technical words, "
    "foreign words) get replaced by common sound-alikes.\n"
    "Sentences are spoken English on any topic; names of people, places and products are common. Style: sentence case, "
    "final punctuation, numbers written as words, contractions (I'm, don't, we'd)."
)

CHANNEL_DYSPHONIC = (
    "A speech recognizer is reading DYSPHONIC or DYSARTHRIC speech picked up by a microphone on the speaker's throat "
    "(e.g. spasmodic dysphonia, vocal breaks, strained or breathy phonation, or slurred articulation). Because vocal "
    "spasms and intermittent voicing can split words, soften consonants, or vary speaking pace, the recognizer may "
    "mishear strained vowels, confuse consonants (b/p/m, t/d/n/l, k/g, s/z/sh/ch/j, f/v/th), split or merge adjacent "
    "words around a vocal break, or invent a generic ending. Its built-in language model prefers common phrases, so "
    "rare words (names, technical words, foreign words) get replaced by common sound-alikes.\n"
    "Sentences are spoken English on any topic; names of people, places and products are common. Style: sentence case, "
    "final punctuation, numbers written as words, contractions (I'm, don't, we'd)."
)

CHANNEL_CUSTOM = (
    "A speech recognizer is reading soft, whispered, or atypical speech picked up by a microphone on the speaker's "
    "throat. Its guesses preserve rhythm, syllable count and general vowel structure, but may confuse consonants that "
    "sound similar through skin conduction (b/p/m, t/d/n/l, k/g/ng, s/z/sh/ch/j, f/v/th) or miss quiet word endings. "
    "Its built-in language model prefers common phrases, so rare words (names, technical words, foreign words) get "
    "replaced by common sound-alikes.\n"
    "Sentences are spoken English on any topic; names of people, places and products are common. Style: sentence case, "
    "final punctuation, numbers written as words, contractions (I'm, don't, we'd)."
)

CHANNEL_BY_STYLE = {
    "silent": CHANNEL_OPEN,
    "whisper": CHANNEL_WHISPER,
    "dysphonic": CHANNEL_DYSPHONIC,
    "custom": CHANNEL_CUSTOM,
}


def channel_for_style(speech_style: str | None = None) -> str:
    """Return the acoustic-channel description for a speech style (defaults to 'silent' / CHANNEL_OPEN)."""
    if not speech_style:
        return CHANNEL_BY_STYLE["silent"]
    return CHANNEL_BY_STYLE.get(speech_style.strip().lower(), CHANNEL_BY_STYLE["silent"])


def judge_prompt(base: str = RICH_FAST_OPEN, speech_style: str | None = None) -> str:
    """Return a judge system prompt adapted for `speech_style`, preserving exact `base` when omitted or 'silent'."""
    if not speech_style or speech_style.strip().lower() == "silent":
        return base
    channel = channel_for_style(speech_style)
    for orig in (CHANNEL_OPEN, CHANNEL_DOM, CHANNEL_NJ, P.CHANNEL):
        if orig in base:
            return base.replace(orig, channel, 1)
    return channel + "\n\n" + base


RICH_FAST_BY_STYLE = {style: judge_prompt(RICH_FAST_OPEN, style) for style in CHANNEL_BY_STYLE}
