"""typing_text.py: a fresh passage for the typing test (tools/web/typing.html, served by web.py at /typing/passage).

Claude writes about 230 words on a random topic, in a random form, as sentences that follow on from each other: real
text that flows like a typing test's, different every run, and never recorded (the sentences in the page itself are
the fallback). One sentence per line; sentences with digits are dropped (the recognizer spells numbers out).

    python tools/typing_text.py [everyday|coding|mixed]    # print one
"""

import random
import re
import sys

from silently.keys import key

MODEL = "claude-haiku-5-5"  # no thinking: ~3 s (Opus and Sonnet, thinking by default: 20-25 s for the same passage)
WORDS = 230
EVERYDAY = ["a rainy morning commute", "planning a birthday dinner", "a lost dog found by neighbors", "learning to bake bread",
            "a camping trip that goes wrong", "moving into a new apartment", "a first day at a new job", "a farmers market",
            "fixing a leaky faucet", "a road trip", "a quiet afternoon at the library", "a garden in late summer",
            "an evening without power", "teaching a grandparent to video call", "a soccer game in the rain",
            "a museum visit", "a day at the beach", "a snow day", "a job interview", "cooking for friends", "a delayed flight",
            "a lucky find at a thrift store", "a morning run", "a noisy neighbor", "a surprise visit", "a broken bicycle",
            "a picnic in the park", "a school science fair", "a wedding toast", "a coffee shop regular", "a lost wallet",
            "a hiking trail", "a summer thunderstorm", "adopting a kitten", "planting tomatoes", "an outdoor concert",
            "a small bakery", "a long train ride", "a visit to the dentist", "a garage sale", "a holiday dinner",
            "a group project", "a recipe gone wrong", "a city at night", "a fishing trip", "a first yoga class",
            "an evening of babysitting", "a car that won't start", "spring cleaning", "a board game night"]
CODING = ["debugging a failing test", "adding dark mode to an app", "setting up a new laptop for programming",
          "speeding up a slow web page", "reviewing a pull request", "a script that renames a folder of photos",
          "fixing a login bug", "designing the tables for a bookstore's database", "putting a website online",
          "cleaning up messy code", "adding search to an app", "handling errors from a web service", "building a to do app",
          "writing documentation", "tracking down why an app uses too much memory"]
FORMS = ["a short story in the past tense", "someone telling a friend about their day", "a friendly note to a roommate",
         "a diary entry", "simple step by step instructions", "a short description", "a little local news report",
         "someone thinking out loud while making a plan"]
CODING_FORMS = ["someone telling their coding assistant what to do, step by step", "a developer describing their afternoon",
                "a short story in the past tense", "notes from a team meeting, written as full sentences"]
TONES = ["funny", "exciting", "cozy", "a little spooky", "curious", "dramatic", "silly", "warm and gentle", "tense",
         "cheerful", "mysterious", "bittersweet"]
# a few everyday things to work in: the same topic still comes out different each time
THINGS = ("umbrella ladder pillow kettle bucket ticket mirror candle blanket bicycle sandwich rope basket whistle balloon "
          "map lamp key boots hat drum jar window bridge fence garden river hill tent boat engine radio clock wallet "
          "notebook pencil camera kite ball bell coat scarf soup pie bread cheese apple orange lemon onion carrot "
          "potato cookie cake tea coffee milk juice honey jam sugar salt pepper rice beans egg fish chicken horse cow "
          "goat sheep duck owl frog snake spider bee ant mouse squirrel rabbit dog cat parrot shell stone sand wave "
          "cloud storm thunder fog snow ice puddle leaf branch flower seed nest feather moon star sunset bus train "
          "truck tractor rocket robot puppet piano guitar song letter stamp box gift ribbon button zipper sock shoe "
          "glove ring necklace coin treasure door roof chimney stairs attic basement kitchen oven fridge sink towel soap").split()
PROMPT = """Write a passage for a typing test that people take by speaking. Topic: {topic}. Form: {form}. Tone: {tone}.
Somewhere in it, work in these things: {things}.

Rules:
- About {words} words, as sentences that follow on from each other naturally.
- Each sentence 6 to 15 words, easy to say in one breath.
- Vary how the sentences start and how they are built: questions, things people say, short ones and longer ones.
  Don't start most sentences with I, the same word, or the same pattern.
- Only very common, everyday words that a ten year old would know. No rare, fancy or technical words.
- No proper nouns at all: no names of people, places, companies, products, days of the week or months. The only
  capital letters are at the start of a sentence and the word I.
- No numbers written as digits.
- Only commas, periods, question marks and apostrophes. No quotes, dashes, colons, semicolons, parentheses or exclamation marks.
- No title.

Write one sentence per line and nothing else."""

_client = None


def passage(topic="mixed"):
    """[sentence, ...] for topic everyday, coding or mixed (one of the two at random)."""
    global _client
    from silently.demo.client import cloud_credentials, cloud_typing_passage

    u, tok = cloud_credentials()
    if u and tok:
        return cloud_typing_passage(topic)

    if topic == "mixed":
        topic = random.choice(["everyday", "everyday", "coding"])
    subject, form = ((random.choice(CODING), random.choice(CODING_FORMS)) if topic == "coding"
                     else (random.choice(EVERYDAY), random.choice(FORMS)))
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic(api_key=key("ANTHROPIC_API_KEY"), max_retries=2, timeout=40.0)
    msg = _client.messages.create(model=MODEL, max_tokens=1500, thinking={"type": "disabled"},
                                  messages=[{"role": "user", "content": PROMPT.format(topic=subject, form=form, words=WORDS, tone=random.choice(TONES),
                                                                                          things=", ".join(random.sample(THINGS, 3)))}])
    text = "".join(b.text for b in msg.content if b.type == "text")
    out = []
    for line in text.splitlines():
        s = " ".join(line.replace("’", "'").replace("‘", "'").split())
        # (a capital after the first word is a name Claude slipped in: the sentence goes)
        names = [w for w in re.findall(r"[A-Za-z']+", s)[1:] if w[0].isupper() and w not in ("I", "I'm", "I'll", "I've", "I'd")]
        if s and not re.search(r"\d", s) and not names and 3 <= len(s.split()) <= 20:
            out.append(s)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    print("\n".join(passage(sys.argv[1] if len(sys.argv) > 1 else "mixed")))
