"""
Full-text search over a corpus too large to hold in RAM.

This is the golden model for the Agon search build, the way libinfer is for the
inference builds: it reads the *same two card files* the eZ80 reads, so a
disagreement between them is a bug in one of them rather than a difference of
opinion about the format.

Why not the trigram encoder the models use: it compresses a document into 128
buckets and throws away which words matched, which is the one thing retrieval
needs. Measured over Simple English Wikipedia it answers 2 of 13 probe queries
against BM25's 11, and returns "Bures Hamlet" for "who wrote hamlet". It exists
to feed a fixed 128-input network. This is ordinary inverted-index retrieval,
which suits a 1970s instruction set rather well.

## What the device has to do, and what it does not

All the arithmetic happens here, at build time. BM25 needs floating point, a
per-document length and an inverse document frequency; none of that is welcome
on an eZ80, and the per-document length alone would be another 277KB resident.

So each posting stores its **final contribution**, quantized to five bits. The
device clears an accumulator, adds a byte per posting, and takes the largest -
no multiply, no divide, no per-document table. Five bits is chosen so eight
query terms cannot overflow one byte (8 x 31 = 248), which is what keeps the
accumulator at one byte per article: 277KB for the whole encyclopedia, resident,
no sharding.

## The two files

``WIKI.IDX``  a hashed dictionary and the postings.

    Hashing rather than a sorted term table with a binary search: one seek per
    query term instead of nineteen, and the eZ80 needs no comparison logic. The
    term string is stored with its postings so a hash collision is detected and
    skipped rather than silently scoring the wrong documents.

``WIKI.DAT``  article titles and leads, behind an offset table.

    Two seeks per displayed result, which is three results per query.
"""

from __future__ import annotations

import math
import re
import struct
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import libcompose

MAGIC = b"ZWIKI2"
#: Buckets in the hashed dictionary. Comfortably more than the ~427,000 terms
#: Simple English Wikipedia produces, so most buckets hold one term.
NUM_BUCKETS = 1 << 20
#: Bits per posting weight. Eight terms at 31 each is 248, so a one-byte
#: accumulator cannot overflow - which is what keeps it at one byte per article.
WEIGHT_BITS = 5
MAX_WEIGHT = (1 << WEIGHT_BITS) - 1
#: Query terms scored. The eighth is already noise, and more would overflow.
MAX_QUERY_TERMS = 8

#: A title says what an article *is*; a lead merely mentions things.
TITLE_WEIGHT = 3
K1, B = 1.5, 0.75

#: How hard an article's alternate names push it up the ranking.
#:
#: BM25 rewards a short document that repeats a term, and neither of those is
#: evidence of being the article someone meant. Measured over twenty question
#: probes on the full corpus, every single miss was a *derived* article beating
#: the thing it derives from - "Pierre and Marie Curie University" over Marie
#: Curie, "Albert Einstein Square" over Albert Einstein, "Reception history of
#: Jane Austen" over Jane Austen, "East Berlin" over Berlin. Each is a shorter
#: page that mentions the name more often.
#:
#: Wikipedia's editors have already voted on which is which, by writing
#: redirects: Napoleon has twelve alternate names and Napoleon II has three.
#:
#: This was 1.0 and unswept, with a note here asking for 0.5 to be tried. It
#: has now been swept, on the whole corpus, against probe sets large enough to
#: choose - `tools/probe_entities.py --sample N`, where **by title** is every
#: article asked for by its own name and **by redirect** is every alternate
#: name asked for by itself:
#:
#:      FAME   by title   by redirect   the twenty
#:      0.0       93.9%         88.1%        11/20
#:      0.25      87.8%         91.7%        17/20     <- this
#:      0.5       73.3%         89.7%        17/20
#:      1.0       47.8%         85.1%        17/20
#:
#: **At 1.0, less than half of all articles were found first by their own exact
#: title.** 0.25 beats it by forty points there, by six on redirects - a set
#: biased *toward* fame, since redirect count is what this scores - and ties it
#: on the twenty. It dominates; there is no trade to weigh.
#:
#: The twenty could not see any of that. They read 17/20 at both, because they
#: were assembled from the misses of the failure this knob repairs and are
#: therefore blind by construction to the failure it causes. That is the more
#: useful half of this measurement: a probe set built from one bug's symptoms
#: will approve of any fix for that bug, however much else it breaks.
#:
#: It got worse as the corpus grew - 77.7% by title at 40,000 articles, 53.3%
#: at 120,000, 47.8% at 283,997 - because a larger corpus holds more famous
#: articles to swamp the ranking. A card built with `--limit` was hurt least,
#: which is exactly backwards from where the damage would be noticed.
FAME = 0.25

WORD = re.compile(r"[a-z0-9]+")

#: Dropped before indexing. BM25's idf already demotes them, but they are a
#: third of every query and skipping them saves the device a seek each.
STOPWORDS = frozenset([
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or",
    "is", "are", "was", "were", "be", "been", "being",
    "it", "its", "this", "that", "these", "those", "there", "here",
    "what", "who", "whom", "how", "why", "when", "where", "which",
    "do", "does", "did", "make", "made", "makes",
    "have", "has", "had", "will", "shall", "may", "might", "must",
    "me", "you", "i", "we", "they", "he", "she", "him", "her", "his",
    "my", "your", "our", "their",
    "about", "tell", "can", "could", "would", "should",
    "from", "with", "as", "by", "into", "over", "under", "than",
    "not", "no", "yes", "but", "if", "then",
    "so", "such", "other", "some", "any", "all", "most", "more", "much", "many",
])


def tokenize(text: str, join_initials: bool = False) -> list[str]:
    """Words worth indexing, lowercased. Single characters carry nothing.

    Except in a name, where a single character carries everything. `Amanda M.
    Wilson` and `Amanda X. Wilson` tokenize identically without
    ``join_initials`` - not to *similar* queries, to the **same** one - so no
    amount of weighting or ranking can separate them, and the oracle answers
    confidently about whichever the tie-break preferred.

    Glueing the initial to the word after it makes `mwilson`: a term rare
    enough to cost what a rare term costs, and specific enough to decide the
    tie. Indexing the 26 letters on their own would do the opposite - each
    would land on hundreds of scattered documents and flag every page.

    Only titles and aliases are tokenized this way, because that is where a
    name is an identity rather than a mention. Prose is full of single letters
    doing ordinary work, and joining those produces `atall` and `amountain` for
    nothing.

    The glued word is **consumed**, so `amanda m wilson` gives `amanda mwilson`
    and not `amanda mwilson wilson`. That is not a preference: `NEXT_TOKEN` on
    the eZ80 returns one token per call, and keeping the plain word as well
    would mean returning two, which is a change to every caller. The corpus
    loses nothing by it - a lookup with no initial still matches the person's
    lead, which is indexed the ordinary way.

    Consuming is why a single character that is a *stopword* is left alone.
    `a` and `i` are words rather than initials, and gluing them eats the word
    after: `what is a black hole` became `ablack hole`, which lost `black` and
    cost a probe that had passed for as long as there have been probes.

    The exemption should cost the people whose middle initial is A or I, and
    measurably does not - the silo's lookup is 100.0% either way, because
    consuming also stops the *wrong* Wilsons collecting `wilson` from their
    titles. `tests/test_wikisearch.py` pins the two single-character stopwords,
    because the eZ80 tokenizer tests for exactly those two and a third would
    make the machine disagree with this function in silence.
    """
    words = WORD.findall(text.lower())
    out: list[str] = []
    skip = False
    for i, word in enumerate(words):
        if skip:
            skip = False
            continue
        if len(word) == 1:
            if (join_initials and word not in STOPWORDS
                    and i + 1 < len(words) and len(words[i + 1]) > 1):
                out.append(word + words[i + 1])
                skip = True
            continue
        if word not in STOPWORDS:
            out.append(word)
    return out


def term_hash(term: str) -> int:
    """Multiply-by-31 rolling hash, 24-bit, masked to the bucket count.

    The same shape as libinfer.hash16, and for the same reason: 31 is
    ``(h << 5) - h``, which on an eZ80 is five ``ADD HL,HL`` and a subtract.
    FNV would need a 32-bit multiply by 0x01000193 per character, which is a
    lot of code to save nothing - the only job here is spreading 427,000 terms
    over a million buckets, and collisions are detected and skipped anyway.
    """
    h = 0
    for ch in term.encode("utf-8"):
        h = ((h * 31) + ch) & 0xFFFFFF
    return h & (NUM_BUCKETS - 1)


@dataclass
class Posting:
    doc: int
    weight: int


@dataclass
class Index:
    """A built index, before it is written to card files."""

    titles: list[str]
    leads: list[str]
    #: term -> its postings, already weighted and quantized.
    postings: dict[str, list[Posting]]

    @property
    def num_docs(self) -> int:
        return len(self.titles)


def build(titles: list[str], leads: list[str],
          aliases: dict[int, list[str]] | None = None,
          report: Callable[[str], None] = lambda _msg: None) -> Index:
    """Index a corpus, returning postings weighted by BM25 and quantized.

    ``aliases`` are alternate names for a document - Wikipedia's redirects -
    indexed at title weight. They are why `jane austin` finds Jane Austen:
    nothing here does fuzzy matching, so every spelling that should work has to
    be a term someone wrote down.
    """
    aliases = aliases or {}
    raw: dict[str, dict[int, int]] = {}
    length = [0] * len(titles)

    def add(doc: int, text: str, weight: int, initials: bool = False) -> None:
        for term in tokenize(text, join_initials=initials):
            bucket = raw.setdefault(term, {})
            bucket[doc] = bucket.get(doc, 0) + weight
            length[doc] += weight

    for doc, (title, lead) in enumerate(zip(titles, leads, strict=True)):
        add(doc, title.replace("_", " "), TITLE_WEIGHT, initials=True)
        add(doc, lead, 1)
        for alias in aliases.get(doc, ()):
            add(doc, alias.replace("_", " "), TITLE_WEIGHT, initials=True)
        if doc % 50_000 == 0 and doc:
            report(f"  indexed {doc:,} documents")

    num_docs = len(titles)
    avg_len = sum(length) / num_docs if num_docs else 1.0
    report(f"  {len(raw):,} terms, mean document length {avg_len:.0f}")

    # BM25, then quantized. The scale is set by the largest weight in the whole
    # index so the quantization is one global mapping the device need not know.
    # How many alternate names point at each article, which is the only
    # notability signal this corpus carries - and it is already here, because
    # `aliases` *is* the redirect list. `--limit` has ranked by it since the
    # first card; scoring did not, and that is the whole of the bug below.
    fame = [FAME * math.log1p(len(aliases.get(doc, ()))) for doc in range(num_docs)]

    scored: dict[str, list[tuple[int, float]]] = {}
    largest = 0.0
    for term, docs in raw.items():
        idf = math.log(1 + (num_docs - len(docs) + 0.5) / (len(docs) + 0.5))
        entries = []
        for doc, tf in docs.items():
            norm = 1 - B + B * length[doc] / avg_len
            weight = idf * tf * (K1 + 1) / (tf + K1 * norm) * (1 + fame[doc])
            largest = max(largest, weight)
            entries.append((doc, weight))
        scored[term] = entries

    scale = MAX_WEIGHT / largest if largest else 1.0
    postings = {
        term: [Posting(doc, max(1, min(MAX_WEIGHT, round(w * scale))))
               for doc, w in entries]
        for term, entries in scored.items()
    }
    return Index(titles=titles, leads=leads, postings=postings)


# --- the card files -----------------------------------------------------------


def _u24(value: int) -> bytes:
    return value.to_bytes(3, "little")


#: Gap widths a posting may use, and the tag value that says which. The tag
#: shares a byte with the weight: five bits are all a weight ever needs, so the
#: width rides in bits 5 and 6 and costs nothing.
GAP_WIDTHS = (1, 2, 3)


def encode_postings(entries: list[Posting]) -> bytes:
    """Postings as (tag, gap) pairs, the gap measured from the one before.

    Doc ids ascend within a term and the gaps are small, because a term's
    articles cluster: measured over the full card 65.8% of them fit in a byte
    and 33.1% in two. Storing the gap rather than the id takes the doc field
    from a flat 3 bytes to about 1.36 and the whole index from 33.1 MB to 23.

    The first posting's gap is measured from zero, so there is no special case
    at the head of a list - the decoder starts a running total at zero and adds
    every gap it reads, including the first.

    Adding is the one operation this design has always been willing to pay for:
    the accumulator that scores a query is a byte and an ``add``, and so is
    this. What the tag costs is a mask and two compares, not arithmetic.
    """
    out = bytearray()
    running = 0
    for posting in sorted(entries, key=lambda p: p.doc):
        gap = posting.doc - running
        running = posting.doc
        width = next(w for w in GAP_WIDTHS if gap < 1 << (8 * w))
        out.append(((width - 1) << WEIGHT_BITS) | posting.weight)
        out += gap.to_bytes(width, "little")
    return bytes(out)


def decode_postings(payload: bytes) -> list[Posting]:
    """The inverse, and the shape the eZ80 decoder walks."""
    out: list[Posting] = []
    running = 0
    at = 0
    while at < len(payload):
        tag = payload[at]
        width = (tag >> WEIGHT_BITS) + 1
        running += int.from_bytes(payload[at + 1:at + 1 + width], "little")
        out.append(Posting(running, tag & MAX_WEIGHT))
        at += 1 + width
    return out


def write_index(index: Index, path: Path) -> dict[str, int]:
    """Write WIKI.IDX: a bucket table, then a chain of terms per bucket.

    Each bucket's chain is contiguous, so a query term is one seek and one
    sequential read - no second lookup, no pointer chasing across the card.

    ## Where the 33.1 MB goes

    Measured over the full 283,997-article card, because the obvious guess is
    wrong. `NUM_BUCKETS` is 1,048,576 against 306,566 terms and looks like the
    over-provisioned thing to cut:

        posting data     25,111,312   75.9%   6,277,828 x (u24 doc + u8 weight)
        bucket table      4,194,304   12.7%   1,048,576 x u32
        term headers      3,513,052   10.6%   length, term, count
        chain ends          265,111    0.8%

    The table is an eighth of the file. Halving it saves 2 MB of a 107 MB card
    and doubles a chain that currently averages 0.29 terms per bucket, which is
    a poor trade for the thing it costs. The postings are three quarters.

    ## What the postings would give up

    Doc ids ascending within a term - checked, not assumed - and the gaps are
    small because a term's articles cluster:

        gap fits in 1 byte    3,929,064   65.8%
        gap needs 2 bytes     1,973,524   33.1%
        gap needs 3 bytes        68,674    1.2%

    So the postings store the gap rather than the id, length-tagged - see
    ``encode_postings``. Measured over the same card, the index goes from
    33,083,799 bytes to 23,136,084: **30.1% off the index and 9.2% off the
    card**, which is the 9,947,715 bytes the table above predicted, to the byte.

    ## What it costs, which is not nothing

    Decoding is an add and a compare per posting rather than a fixed stride, so
    a query retires more instructions and reads fewer bytes. Both scale with
    the number of postings, and they pull in opposite directions:

        z80                          62,906 ->    63,011    6,226 ->   6,221
        mount everest             1,809,585 -> 1,827,941    9,806 ->   8,411
        world war                 4,571,035 -> 4,903,859   76,430 ->  41,475
        the united states of      6,444,411 -> 7,577,578  245,518 -> 126,202

    At 18.432 MHz against a card sustaining 250 KB/s, the last of those goes
    from 1.31 seconds to 0.90 - the extra 0.06s of decoding buys back 0.47s of
    reading. The queries that were cheap stay cheap; the ones that were slow
    get faster, because on this machine the card is slower than the processor.
    """
    chains: dict[int, list[str]] = {}
    for term in sorted(index.postings):           # sorted: reproducible output
        chains.setdefault(term_hash(term), []).append(term)

    blocks: dict[int, bytes] = {}
    for bucket, terms in chains.items():
        out = bytearray()
        for term in terms:
            encoded = term.encode("utf-8")[:255]
            payload = encode_postings(index.postings[term])
            # The payload's length in *bytes*, not its posting count. A reader
            # that meets a colliding term has to step over it without decoding
            # it, and once postings vary in width a count no longer says how
            # far that is.
            out += bytes([len(encoded)]) + encoded + _u24(len(payload))
            out += payload
        out += b"\x00"                            # end of chain
        blocks[bucket] = bytes(out)

    header = struct.calcsize("<6sBBIII") + 4 * NUM_BUCKETS
    offsets = {}
    cursor = header
    for bucket in sorted(blocks):
        offsets[bucket] = cursor
        cursor += len(blocks[bucket])

    with path.open("wb") as fh:
        fh.write(struct.pack("<6sBBIII", MAGIC, WEIGHT_BITS, MAX_QUERY_TERMS,
                             index.num_docs, NUM_BUCKETS, len(index.postings)))
        table = bytearray(4 * NUM_BUCKETS)
        for bucket, offset in offsets.items():
            struct.pack_into("<I", table, 4 * bucket, offset)
        fh.write(table)
        for bucket in sorted(blocks):
            fh.write(blocks[bucket])

    return {
        "bytes": path.stat().st_size,
        "terms": len(index.postings),
        "postings": sum(len(p) for p in index.postings.values()),
        "buckets_used": len(blocks),
    }


#: Marks WIKI.DAT, so a card written before the text was packed is refused
#: rather than printed as line noise. The index carries its own.
TEXT_MAGIC = b"ZWDAT1"

#: Bytes of corpus the pair table is learned from. The statistics of English
#: prose settle long before this; learning over all 73 MB would take minutes to
#: reach the same table.
LEARN_SAMPLE = 4 << 20

#: A pair has to appear this often to be worth a code. Below it the code is
#: better spent on nothing, since an unused code still costs three bytes of
#: table.
MIN_PAIR_USES = 64

#: The expansion blob is read into RAM on the device, so its size is a promise
#: the build has to keep rather than discover. 49 codes expanding to a dozen
#: bytes apiece needs a few hundred; this is room to spare, and asserted.
MAX_BLOB = 4096

#: What the device reads for one article, and what it unpacks that into -
#: `buildwikibin.CHUNK` and `2 * CHUNK`, asserted equal there.
#:
#: These are the format's limits and not an ingest's preference. `READ_ARTICLE`
#: reads exactly one `CHUNK` and `UNPACK` walks it until it has seen the two
#: NULs ending the title and the lead. An article packing to more than that
#: does not truncate: the second NUL is not in what was read, so the decoder
#: carries on into whatever the previous query left in SRAM. It looks clean
#: under the emulator only because emulated SRAM starts zeroed.
#:
#: Both are checked, because they can fail independently - a corpus whose
#: codes expand a long way can be inside the read and outside the buffer it
#: unpacks into, and that one lands in the pair table.
MAX_PACKED_ARTICLE = 2048
MAX_ARTICLE = 2 * MAX_PACKED_ARTICLE

#: What `READ_TITLE` reads when only the title is wanted - a record listing
#: prints a title an edge, and reading a whole `CHUNK` for each would cost a
#: lookup six questions' worth of card. The packed title has to end inside
#: this, and `write_text` refuses one that does not for the same reason it
#: refuses an article past `MAX_PACKED_ARTICLE`: the device cannot see the
#: end of it and does not know that.
MAX_PACKED_TITLE = 256


def free_codes(raw: bytes) -> list[int]:
    """Byte values the text never uses, which are therefore free to mean a pair.

    This is what lets the format do without an escape byte: a literal can never
    be mistaken for a code, because no code is a byte the text contains. The
    full corpus leaves 49 of them free - it is 99.31% ASCII.
    """
    return [c for c in range(256) if bytes([c]) not in raw]


def learn_pairs(sample: bytes, codes: list[int]) -> list[tuple[bytes, int]]:
    """Byte pairs worth a code of their own, commonest first.

    Ordinary byte-pair encoding: replace the commonest adjacent pair with an
    unused byte, and repeat. What makes it fit this machine is the *decoder* -
    see ``pair_table``.

    **No pair may contain a NUL.** NUL ends the title and ends the lead, and
    the device counts those to know when to stop; it copies a code's expansion
    with a block move and does not inspect the bytes going past. A NUL hidden
    inside an expansion is therefore a NUL the device never sees, and it reads
    on into whatever follows the article. ``.\\x00`` is a pair the corpus offers
    readily - most leads end in a full stop - so this is not a hypothetical.

    Excluding NUL here is enough for every later merge as well: a code expands
    to a NUL only if one of the pairs behind it held one.
    """
    merges: list[tuple[bytes, int]] = []
    data = sample
    for code in codes:
        counts = Counter(data[i:i + 2] for i in range(len(data) - 1)
                         if 0 not in data[i:i + 2])
        if not counts:
            break
        pair, uses = counts.most_common(1)[0]
        if uses < MIN_PAIR_USES:
            break
        data = data.replace(pair, bytes([code]))
        merges.append((pair, code))
    return merges


def pair_table(merges: list[tuple[bytes, int]]) -> dict[int, bytes]:
    """Each code's expansion, flattened all the way back to real bytes.

    Flattened rather than left as pairs of codes, because that is what turns
    the decoder into a copy. A recursive expansion would need a stack on a
    machine that has better uses for one; a table of finished strings needs a
    length and a block move, and the eZ80 has an instruction for that.
    """
    expansion: dict[int, bytes] = {}
    for pair, code in merges:
        expansion[code] = b"".join(expansion.get(b, bytes([b])) for b in pair)
    return expansion


def pack_text(text: bytes, merges: list[tuple[bytes, int]]) -> bytes:
    """Apply the merges in the order they were learned."""
    for pair, code in merges:
        text = text.replace(pair, bytes([code]))
    return text


def unpack_text(packed: bytes, expansion: dict[int, bytes]) -> bytes:
    """The inverse, and exactly what the device does: look up, or emit."""
    return b"".join(expansion.get(byte, bytes([byte])) for byte in packed)


def write_text(index: Index, path: Path,
               compose: libcompose.Spec | None = None) -> dict[str, int]:
    """Write WIKI.DAT: a pair table, an offset table, then title and lead.

    ## Why the text is packed at all

    Once the postings became gaps this file is three quarters of the card -
    74.5 MB of it, and 98.5% of that is English prose at about 258 bytes an
    article. It is also the cheapest thing on the card to compress, because
    unlike the index it is not read on every query: two seeks for each of the
    three results a query displays, and nothing else.

    ## Why byte pairs, and not something better

    Because the decoder has to run on a machine with no arithmetic beyond
    addition, and this one does not even need that. 49 byte values never occur
    anywhere in the corpus, so each becomes a code for a common pair - ``the``,
    ``ed_``, ``_a_`` - and the codes compose, so a code's flattened expansion
    can be several bytes.

    The device holds one 256-entry table of (offset, length) indexed by the
    byte it just read. Length zero means the byte is itself. Anything else is a
    block move out of the table. No bit shifts, no escape sequence, no
    recursion - the free codes mean a literal can never be mistaken for a code,
    which is the property that removes the escape.

    Measured over the full corpus: 73,126,446 bytes of title and lead down to
    51,730,093, a third off the largest file on the card.

    ## Composed leads

    With `compose`, a lead that a template of `libcompose` writes back byte for
    byte is stored as that template's one-byte id, and the spec follows the
    last article so any reader can compose it. The *index* is not told: it was
    built from the whole text, so a search finds a composed lead by the words
    the device will print.
    """
    leads = index.leads
    if compose is not None:
        libcompose.check_unambiguous(leads)
        leads = [libcompose.marker(compose, title, lead) or lead
                 for title, lead in zip(index.titles, leads, strict=True)]
    body = bytearray()
    bounds = []
    for title, lead in zip(index.titles, leads, strict=True):
        start = len(body)
        body += title.encode("utf-8", "replace") + b"\x00"
        body += lead.encode("utf-8", "replace") + b"\x00"
        bounds.append((start, len(body)))

    raw = bytes(body)
    merges = learn_pairs(raw[:LEARN_SAMPLE], free_codes(raw))
    expansion = pair_table(merges)

    blob = bytearray()
    slots = bytearray(3 * 256)
    for code, text in expansion.items():
        if b"\x00" in text:          # see learn_pairs: the device would run on
            raise ValueError(f"code {code} expands to {text!r}, which hides a "
                             "terminator the device counts on seeing")
        struct.pack_into("<HB", slots, 3 * code, len(blob), len(text))
        blob += text
    if len(blob) > MAX_BLOB:
        raise ValueError(f"pair expansions need {len(blob)} bytes, "
                         f"and the device has room for {MAX_BLOB}")

    # Each article packed on its own, so a seek still lands on a boundary the
    # decoder can start from. Packing the body whole would save a little more
    # and make every offset meaningless.
    packed = bytearray()
    offsets = []
    for doc, (start, end) in enumerate(bounds):
        offsets.append(len(packed))
        one = pack_text(raw[start:end], merges)
        if len(one) > MAX_PACKED_ARTICLE or end - start > MAX_ARTICLE:
            raise ValueError(
                f"{index.titles[doc]!r} is {end - start} bytes packing to "
                f"{len(one)}, and the device reads {MAX_PACKED_ARTICLE} bytes "
                f"per article and unpacks into {MAX_ARTICLE}. Shorten the "
                f"lead: the device cannot see the end of this one, and does "
                f"not know that")
        if one.index(0) >= MAX_PACKED_TITLE:
            raise ValueError(
                f"{index.titles[doc]!r} packs to {one.index(0)} bytes of title, "
                f"and a record listing reads {MAX_PACKED_TITLE} for a title")
        packed += one

    header = len(TEXT_MAGIC) + 2 + len(slots) + len(blob) + 4 + 4 * len(offsets)
    with path.open("wb") as fh:
        fh.write(TEXT_MAGIC)
        fh.write(struct.pack("<H", len(blob)))
        fh.write(slots)
        fh.write(blob)
        fh.write(struct.pack("<I", len(offsets)))
        for offset in offsets:
            fh.write(struct.pack("<I", offset + header))
        fh.write(packed)
        if compose is not None:
            fh.write(libcompose.trailer(compose))
    return {"bytes": path.stat().st_size, "pairs": len(merges),
            "packed": len(packed), "raw": len(raw)}


# --- the reference searcher ---------------------------------------------------


class CardSearch:
    """Search the card files exactly as the eZ80 build does.

    Deliberately literal: one seek per term, a byte accumulator with saturating
    adds, first-wins on ties. If this and the generated code disagree, one of
    them is wrong - which is the whole point of having it.
    """

    def __init__(self, index_path: Path, text_path: Path) -> None:
        self.index = index_path.open("rb")
        self.text = text_path.open("rb")

        magic, weight_bits, max_terms, num_docs, buckets, terms = struct.unpack(
            "<6sBBIII", self.index.read(struct.calcsize("<6sBBIII")))
        if magic != MAGIC:
            raise ValueError(f"{index_path} is not a {MAGIC.decode()} index")
        self.weight_bits = weight_bits
        self.max_terms = max_terms
        self.num_docs = num_docs
        self.num_buckets = buckets
        self.num_terms = terms
        self._table_at = struct.calcsize("<6sBBIII")

        self.text.seek(0)
        if self.text.read(len(TEXT_MAGIC)) != TEXT_MAGIC:
            raise ValueError(f"{text_path} is not a {TEXT_MAGIC.decode()} text file")
        blob_len = struct.unpack("<H", self.text.read(2))[0]
        slots = self.text.read(3 * 256)
        blob = self.text.read(blob_len)
        #: byte -> what it stands for, empty where the byte stands for itself.
        self.expansion: dict[int, bytes] = {}
        for code in range(256):
            at, size = struct.unpack_from("<HB", slots, 3 * code)
            if size:
                self.expansion[code] = blob[at:at + size]
        self._offsets_at = self.text.tell() + 4
        self.text_count = struct.unpack("<I", self.text.read(4))[0]
        #: How a marker lead is written, when the card carries templates.
        self.compose = libcompose.read_trailer(self.text)

    def close(self) -> None:
        self.index.close()
        self.text.close()

    def _bucket_offset(self, bucket: int) -> int:
        self.index.seek(self._table_at + 4 * bucket)
        return int(struct.unpack("<I", self.index.read(4))[0])

    def _postings(self, term: str) -> list[Posting]:
        offset = self._bucket_offset(term_hash(term))
        if offset == 0:
            return []
        self.index.seek(offset)
        while True:
            length = self.index.read(1)[0]
            if length == 0:                        # end of chain
                return []
            found = self.index.read(length).decode("utf-8", "replace")
            size = int.from_bytes(self.index.read(3), "little")
            payload = self.index.read(size)
            if found == term:
                return decode_postings(payload)
            # A different term in the same bucket: a collision, so keep walking.

    def article(self, doc: int) -> tuple[str, str]:
        self.text.seek(self._offsets_at + 4 * doc)
        offset = struct.unpack("<I", self.text.read(4))[0]
        self.text.seek(offset)
        # Exactly what READ_ARTICLE reads, so that an article the device cannot
        # finish is one this cannot finish either. Reading more here would make
        # the reference right about a card the machine gets wrong, which is the
        # one disagreement neither side would report.
        chunk = unpack_text(self.text.read(MAX_PACKED_ARTICLE),
                            self.expansion).split(b"\x00")
        title = chunk[0].decode("utf-8", "replace")
        return (title, libcompose.expand(self.compose, title,
                                         chunk[1].decode("utf-8", "replace")))

    def search(self, query: str, top: int = 3) -> list[tuple[int, int]]:
        """(document, score) for the best matches, largest first."""
        accumulator = bytearray(self.num_docs)
        # The query is tokenized the way titles were, or `amanda m wilson`
        # never asks for the term that tells the Wilsons apart. A joined term
        # that matches nothing costs a refused dictionary probe.
        for term in tokenize(query, join_initials=True)[:self.max_terms]:
            for posting in self._postings(term):
                total = accumulator[posting.doc] + posting.weight
                accumulator[posting.doc] = min(255, total)   # saturating

        best: list[tuple[int, int]] = []
        for doc, score in enumerate(accumulator):
            if score and (len(best) < top or score > best[-1][1]):
                best.append((doc, score))
                best.sort(key=lambda pair: (-pair[1], pair[0]))
                del best[top:]
        return best
