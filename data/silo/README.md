# A silo, synthesized

Ten thousand people under one lid, seven generations deep, with enough facts
about each of them that most of what you would want to ask is not written down
anywhere — it has to be worked out.

```bash
pip install -r data/silo/requirements.txt
python data/silo/generate.py           # data/silo.db, ~3 seconds
python data/silo/generate.py --stats
python data/silo/questions.py          # what can be worked out, and by what
python data/silo/buildcard.py          # the Agon card, classifier and all
python data/silo/benchcard.py          # what it costs, in the emulator
```

The corpus tables are the ones `data/wikipedia/ingest.py` writes, and the
`source` column says `silo`, so everything downstream reads it unchanged:
`libgraph` walks it, `oracle.py` answers from it, `buildwikisearch.py` turns it
into a card. `schema.py` adds six tables and eleven views on top of that and
explains why it is a separate database file.

If you only read one section, read [where a question's time actually
goes](#where-a-questions-time-actually-goes): on the real card the classifier is
62% of a query and the graph walk has fallen below what the instrument can
measure — and that is *after* halving the classifier, which halved the query
with it.

## Why bother inventing a corpus

The Wikipedia oracle is limited by **coverage**, not by the walk. 46% of
articles carry an infobox, so a chain that hops onto one of the other 54%
stops, and `data/wikipedia/walkcoverage.py` spends its time measuring where the
road ends rather than how far a machine could travel on it.

That makes it the wrong instrument for the question underneath: *given facts
that are all there, how much can a machine that does nothing but compare
24-bit numbers actually work out?*

This corpus has no accidental gaps and the answers are known for all ten
thousand people. What it costs is the thing worth being loud about — **a
synthetic dataset is the easiest place in the world to publish a flattering
number**, so `questions.py` prints a trivial baseline beside every result and
two of them are deliberately strong.

## What is in it

| | |
|---|---:|
| people | 10,000 |
| articles | 13,302 |
| facts | 144,048 |
| edges | 142,749 |
| dwellings | 2,088 |
| classes, crews and committees | 757 |
| memberships | 13,698 |
| the database | 44 MB |

Everyone has two parents, a birth year, a death year or none, a dwelling, a
job, a department, a shift and a school class. The living also have a work
crew, an address in the graph, and neighbours. A tenth of the corpus has sat on
one of the silo's twenty committees, with a term that started and mostly ended.

Names come from [Faker](https://github.com/joke2k/faker), seeded and pinned, so
the corpus is believable and reproducible at the same time. Surnames descend
from the father, which is a decision with consequences — see the baselines.

### Addresses

`FLOOR TIME RING`, after Burning Man's clock: **`42 600 A`** is the
forty-second floor, six o'clock, innermost ring. A silo floor is a circle, so a
bearing is a position on a twelve-hour face — 24 of them at half-hour spacing,
three rings deep, 72 dwellings to a floor.

It is stored as `(floor, bearing, ring)` with the printable form as a
**generated column**, so nothing can spell an address two ways. Adjacency is
stored as `next_along` and `next_out` **edges** rather than computed from the
bearings, because the machine that has to walk it has no modulo: the
arithmetic happens once, here.

## Stored, derivable, walkable

Three different things, and the corpus is built to keep them apart.

**Stored** — one row each, no conclusions: `father_is`, `mother_is`,
`child_of`, `spouse_of`, `lives_at`, `moved_in_year`, `born_on`,
`born_in_year`, `generation_is`, `died_in_year`, `fate_is`, `works_in`,
`job_is`, `shift_is`, `crew_is`, `class_is`, `sits_on`, and the geography.

**Derivable** — a view in `schema.py`, never a table. 142,749 stored edges
imply **506,543 relationships** nobody wrote down:

| view | rows | view | rows |
|---|---:|---|---:|
| `classmate` | 227,280 | `sibling` | 16,078 |
| `neighbour` | 91,496 | `committee_mate` | 14,600 |
| `cousin` | 55,752 | `coworker` | 24,792 |
| `grandparent` | 30,000 | `housemate` | 19,426 |
| `aunt_or_uncle` | 27,119 | `ancestor` | recursive |

```sql
SELECT other, relation FROM relative WHERE person = 'Alexander E. Wong';
-- 69 rows in 7ms: 2 siblings, 4 grandparents, 4 aunts and uncles, 9 cousins,
--                 4 housemates, 11 neighbours, 10 coworkers, 25 classmates
```

None of those 69 rows is stored. What is stored about Alexander E. Wong is
fifteen edges — his parents, his wife, his flat and the year he took it, his
job, his shift, his department, his class, his crew, his generation, and the
year he was born.

**Walkable** is a third and smaller set, and finding its edge is what
`questions.py` is for.

## Can you reason over it?

`python data/silo/questions.py` asks twenty-seven questions three ways — a
`libgraph` graph walk, the SQL views, and a guess that ignores the question —
over a sample of 2,000 people. Ground truth is computed in Python from `fact`,
`residence` and `membership`; the walk reads `edge`.

### A value at the end of a forward path

This is what an eZ80 with a card can do, and it does it exactly:

| | hops | walk | best guess |
|---|---:|---:|---:|
| who is X's father | 1 | 100% | 48.9% — nearest man of the same surname |
| which department does X work in | 1 | 100% | 8.2% — always the commonest |
| who is X's paternal grandfather | 2 | 100% | 45.1% — same surname, 56 years older |
| which department does X's **father** work in | 2 | 100% | 28.8% — *whatever X does* |
| which section does X live in | 2 | 100% | 60.6% — always the Mids |
| which shift does X's paternal grandfather work | 3 | 100% | 35.7% — always First |
| which section does X's father's department sit in | 4 | 100% | — |
| what is X's spouse's trade | 2 | 98.0% | — |

The guess column is the point of the table. **Two of those baselines are not
straw men**: children take their father's surname, so "who is X's father"
is guessable half the time from the name alone, and 45% of people follow a
parent into their department, so "what does X's father do" is guessable from
what X does. The corpus was built that way on purpose. A walk that could not
beat them would not be worth the card it walks on.

The 2% that "what is X's spouse's trade" misses is the remarried:
`spouse_of` has two edges and `follow` takes the first.

### Three questions the card could not be asked at all

`born`, `died` and `fate` were `fact` rows with nothing to point at —
`PROPERTY_RELATION` gave all three a relation of `None`, so *when was X born*
had no path and landed on whichever of the twenty-one it looked most like.
Giving the value a title makes it an edge object, and the walk reaches a year
the same way it reaches a level. It costs 223 articles on top of the 13,072 that
were there and 24,690 edges on top of 105,404, and it is the only kind of new
question that is nearly free at both ends: one row in the card's step table, and
no new hop.

| | hops | walk | best guess |
|---|---:|---:|---:|
| what year was X born | 1 | 100% | **99.7% — the birth year of X's classmates** |
| what year did X die | 1 | 100% | 2.9% — born plus 71, the median lifespan |
| how did X die | 1 | 100% | **98.4% — always "Natural causes"** |

**Two of those three walks are worth nothing as measurements**, and printing
them next to the guess is the only way that is visible. A school class is an
age cohort — all 484 of them span exactly one year, and the class is *named*
after it, `Class of 135 (B)` — so knowing somebody's class is knowing their
birth year, and the baseline is not merely strong but tautological. Cleanings
are 1.7% of deaths, so "always natural causes" is right 98.4% of the time.

They are still worth having, because the demo is not the measurement. A machine
that cannot be asked when somebody was born fails the question in the worst
way available to it: fluently, as though it had been asked something else. The
capability is new even where the accuracy is not.

The middle row is the one that is also a result. A death year is not derivable
from anything a guesser holds — lifespans run 58 to 88 — and the walk gets it
exactly.

### The same lever, pulled a second time

Two more values were sitting in the corpus with nothing pointing at them.
`generation` was a `fact` *and* a `category` and not an edge; the year a
tenancy started has been in `residence` since the first build and the graph
could never be asked for it. Both are now `generation_is` and `moved_in_year`
— 10,000 edges and 2,655, seven more articles, and no new hop.

Ten paired seeds put what they cost the twenty-five classes already there at
**−0.6 ± 0.6**, which is nothing, and `refuse` at +1.3 ± 4.2, which is also
nothing. But they are the **weakest classes here**, at 47.4% held out against a
52.7% mean, and the pair average hides why:

- `moved_in_year` is a *year* question sitting next to `born_in_year` and a
  *dwelling* question sitting next to `lives_at`, and it shares vocabulary with
  both. It is the collision case, written knowingly.
- `generation_is` asks something nothing else asks. It has no near neighbour to
  lose to and no near neighbour to borrow from either.

They ship at 47.4% because the alternative is not silence. **A question with no
class does not fail — it lands on whatever it resembles and gets answered
fluently**, which is the whole argument this file has been making since the
`refuse` class went in. Being right about half the time is strictly better than
that, and it costs the classes around them nothing measurable.

`moved_in_year` also brings the corpus's one deliberate gap with it: like
`lives_at`, it is written for the living only, because the graph carries the
present and a move-in year for a flat somebody left in 118 answers a question
about a household that no longer exists.

### The climb, and what a hop limit costs

`libgraph.CLIMB` repeats a relation until the value has a given type — what
*"what country was X born in"* really asks, since the number of hops is a
property of the graph and not of the question. This corpus adds three, and one
of them used to run into the limit:

```
generation      asked  hops needed   reached at 6   reached at 8
1                 234            1         100.0%         100.0%
2                 290            2         100.0%         100.0%
3                 299            3         100.0%         100.0%
4                 299            4         100.0%         100.0%
5                 324            5         100.0%         100.0%
6                 307            6           0.0%         100.0%
```

`CLIMB_LIMIT` counts the values a climb may *examine* rather than the hops it
may take, so a limit of n buys n − 1 hops. At 6 this corpus stopped one short of
its deepest generation, and that was the price of a walk that must not loop
forever — visible here and nowhere else, because this is the corpus where the
true answer is known.

**It is 8 now, and this corpus no longer reaches it.** The reason came from
somewhere else entirely: Wikidata supplied Simple English Wikipedia's
containment, and the chains it added were longer than the ones it replaced —
`Cannes` reaches France through an arrondissement, a department, a region and
`Metropolitan France`. 4,643 answers went past a limit that had one step of
spare. Eight recovers them and nine buys nothing, and seven generations happens
to be exactly what eight covers.

What that cost on the machine is [measured below](#the-hop-limit-on-the-actual-machine),
and the answer is nothing: the climbs that never reach the limit are
byte-identical, and the one it newly answers got *cheaper*.

### A set, reached through an inverse hop

`follow` returns a value. Half the questions a person would ask have an answer
*set*, and a path reaches those only backwards — which the card supports, since
it stores the reverse table anyway:

| | any | recall | precision |
|---|---:|---:|---:|
| who are X's children | 100% | 100% | 100% |
| who was in X's class | 100% | 100% | 100% |
| who lives next door to X | 100% | 100% | 100% |
| who is X's sibling | 98.9% | **89.7%** | 100% |

The gap between `any` and `recall` on siblings is the honest reading, and it
has a specific cause rather than a shrug: `follow` takes `LIMIT 1` on
`child_of`, so the walk goes up through one parent and every half-sibling is
on the other one. Measured, not reasoned — **0 of 1,914 full siblings missed,
254 of 540 half-siblings missed.**

Neighbours reaching 100% is the ring-adjacency decision paying off. Four walks
(`next_along` and `next_out`, each read forwards and backwards), then read off
who lives at each door. No arithmetic anywhere.

### Not a path at any length

Reported, not scored — a 0% here would suggest the walk got them wrong, and
the truth is that it cannot be asked:

- **how many cousins does X have** — four hops, two of them inverses, then a
  count. A count is an aggregate; a path ends in a value.
- ~~**who is the oldest person on X's crew**~~ — [it ranks
  now](#ranking-was-not-out-of-reach-either).
- **is X related to Y** — an intersection of two ancestor sets. `ancestor` is a
  recursive CTE and there is no such thing as a recursive path.
- **how many people live on X's floor** — the walk can circle the ring in 24
  hops counting as it goes, which is a program rather than a query.

That list is the actual finding. The reasoning an eZ80 can do is *composition*
— follow this, then that, then that, in either direction — and it stops at
aggregation, ranking, and set difference. **Two of the four have since come off
it**, both by the same route: something that looked like an aggregate turned out
to be a scan over a table that was already sorted.

### Ranking was not out of reach either

`libgraph.extreme` answers "who is the oldest on X's crew" in three steps, none
of them an aggregate: one hop to the crew, the reverse table for its members —
contiguous, so a scan — and one hop each to their birth year. Two index reads
plus one per member, eleven for a crew, against a walk whose cost [cannot be
measured at all](#where-a-questions-time-actually-goes).

| | walk | best guess |
|---|---:|---:|
| who is the oldest on X's crew | 100% | 10.1% — X themselves |
| who is the youngest on X's crew | 100% | 9.5% — X themselves |

A crew is eleven people, so "it is probably you" is right about a ninth of the
time, which is the honest baseline and not a straw man.

**It could not have been asked before this month.** A maximum needs something
to compare, and a birth year was a `fact` row with no edge until [it got a
title](#three-questions-the-card-could-not-be-asked-at-all). Adding the year
node to answer *when was X born* turned out to be what made *who is the oldest*
reachable, which was not the reason for adding it.

And what it compares is **document ids**, because a 24-bit compare is the only
comparison the eZ80 has. That gives chronological order for one reason and it
is not in the schema: `generate.write` emits year articles in ascending order
and ids follow insertion. Sorting the same titles as text puts `Year 100`
before `Year 11` before `Year 2`, so a build that ever assigned ids by title
would leave every ranking answer confidently wrong with nothing on the screen
to say so. `tests/test_silo.py` asserts both halves — that the ids ascend, and
that text order would not have.

Ties are scored as a set. Two people born in the same year are equally the
eldest and the reverse table returns whichever it reaches first; marking that a
miss would measure the tie-break rather than the ranking.

## Coverage is a decision here, not an accident

```
child_of       8,800 subjects   88.0%  everyone with a parent
works_in      10,000 subjects  100.0%  everyone
class_is       9,983 subjects   99.8%  everyone who reached six
died_in_year   7,345 subjects   73.5%  the dead
lives_at       2,655 subjects   26.6%  the living only
crew_is        2,561 subjects   25.6%  the living of working age
sits_on        1,078 subjects   10.8%  committee members, past and present
```

`died_in_year` and `fate_is` are the one gap this corpus has **on purpose**.
[A dense graph never says "I don't know"](#a-dense-graph-never-says-i-dont-know)
is the problem they answer: every other classified path completes, so a
misroute is a fluent wrong answer with no symptom. Asking when somebody still
alive died is the one question where the walk stops for a reason a reader can
check, and it stops for a quarter of the corpus.

`lives_at` covers a quarter of the corpus because **the graph carries the
present and the `residence` table carries all 220 years**. A graph has no
notion of time, and "who lives next door" answered across two centuries of
occupants is wrong rather than merely broad — 2,088 flats hold 10,000 people
over the corpus's history, so a flat has several successive households. The
`housemate` and `neighbour` views test that the tenancies overlapped; the graph
sidesteps the question by only knowing about now.

## On the machine

```bash
python data/silo/buildcard.py        # dist/SILO.{bin,IDX,DAT,GRF}, ~2 min
python data/silo/benchcard.py        # runs it in the emulator, ~2 min
```

| | |
|---|---:|
| `SILO.bin` | 57.1 KB — program, path table and classifier |
| `SILO.IDX` | 5.0 MB — 6,565 terms, 355,630 postings |
| `SILO.DAT` | 1.3 MB — titles and leads, byte-pair packed |
| `SILO.GRF` | 2.1 MB — 142,749 edges over 21 relations |
| `SILO.NAM` | 0.2 MB — 23,302 names, two 24-bit hashes and a document each |
| accumulator | 13 KB resident, one byte per article |

26 of the 27 phrases the classifier knows are paths the card can walk. The
twenty-seventh is `refuse`, which is [not a path on
purpose](#giving-it-back-as-a-class-rather-than-a-threshold).

`SILO.bin` read 38.9 KB here for longer than it was true: that is the figure
from the 128-bucket encoder, and [widening it to
256](#what-the-width-costs-on-the-card) took it to 55.9 KB in the same table
that measured the five points it bought. The remaining 1.2 KB is the five
classes added since — `born_in_year`, `died_in_year`, `fate_is`,
`generation_is` and `moved_in_year` — which are 576 weights and five rows of
path table between them.

### Where a question's time actually goes

`benchcard.py` asks the same question of people at different pedigree depths, so
the only thing varying is the number of hops, and compares against a card built
without `--relations` — one that searches and neither classifies nor walks:

| | share of a query |
|---|---:|
| the classifier — one forward pass, 47,648 two-bit weights | **62.2%** |
| the search — BM25 over 13,312 articles | 37.8% |
| the graph walk — four hops | *below the noise* |

**The graph is not the cheap part any more, it is the unmeasurable part.** A
question costs about 479,000 instructions and the same question on a card built
without `--relations` costs 179,822, so the classifier is five eighths of it.
What is left for the walk is a slope over six hop counts, and that slope comes
out **negative** — −1,931 instructions per hop, which is smaller than the spread
of any single row in the table above.

The earlier reading was 1.0%, and the honest way to report the new one is not
−1.6% but that the walk has dropped below what this instrument can resolve.
Both readings support the same conclusion and the second supports it harder:
what the card pays for is deciding which question it was asked, not answering
it. That is the opposite of where the effort has gone in this repository, and it
is the useful thing to know before optimising anything.

The classifier's share went **up** from 55.8% for a reason that is not the five
classes added since — those are 576 of its 47,648 weights, a bit over 1%. It is
[the 256-bucket encoder](#what-the-width-costs-on-the-card), which doubled layer
one and was never re-measured here. Before the classifier was
[halved](#the-classifier-was-two-and-a-half-times-larger-than-it-needed-to-be)
it was 78% of a query, so the width bought back rather more than half of that.

That ratio is the standing result and the reason a new class is cheap: **a
class is 96 weights and a hop is unmeasurable, while the encoder in front of
them both is five eighths of the query.** Everything this corpus has learned
about what to add follows from it.

A hop moves about **142 bytes** off the card, down from 178: a binary search
over 142,749 fixed-width records is 18 probes of 7 bytes, against 17 over the
105,404 that figure was measured on. **The corpus grew by a third and bought
one extra probe**, which is what `log2` promises and is worth seeing paid: at
this shape a hop gets dearer by seven bytes every time the graph doubles, so
the eZ80 could carry a corpus ten times this one for three more reads.

Quoting the instruction figure to four digits is the mistake this repository
already made once, and the negative slope is what that mistake looks like when
it is caught.

### And the search half is already doing the right thing

With the classifier halved, search became the co-equal cost, so the obvious next
move was to stop feeding it the question. An oracle query is mostly frame —
"who is … father" — which the entity lookup does not need. Measured on the
search-only card:

| query | instructions | finds |
|---|---:|---|
| `who is alexander e wong's father` | 175,838 | Alexander E. Wong |
| `alexander e wong` | 173,966 | Alexander E. Wong |
| `father` | 3,826 | *nothing* |

**The frame costs 1.1% and the idea is dead.** `libsearch.STOPWORDS` already
drops `who`, `is`, `what` and thirty more, and the words left over — `father`,
`descended` — are not in this corpus's dictionary at all, so they are refused at
the index for 1,975 bytes exactly the way `the` is on the Wikipedia card.

What the measurement did show is that the tiering works as designed. Cost tracks
how many of the 52 pages a term touches, not how many terms there are:

| | documents | instructions |
|---|---:|---:|
| `davies` | 3 | 33,103 |
| `wong` | ~80 | 164,761 |
| `zzqqxx` | 0 | 3,826 |
| `alexander wong` | two terms | 173,706 |

A second term adds 10k to a 164k query. **What sets the price is how widely one
term's postings scatter** — the same conclusion `data/wikipedia/README.md`
reaches, reproduced on a corpus a twentieth of the size.

(Those two tables were measured before initials were joined, which changed the
absolute numbers and none of the ratios.)

Which leaves one lever, and it is a corpus decision rather than a card one:
every lead here names the subject's parents and spouse, so a surname held by 21
people appears in about 80 documents and flags nearly every page. Shortening the
leads would make lookups both cheaper and more accurate, and would cost the
property that makes this corpus useful for the comprehension argument — that
every fact in the graph is also there in the prose, for a reader. Not taken.

## Written entries, beside the generated ones

Every one of the ten thousand generated leads is the same sentence with
different nouns in it. That is what makes this corpus good for measuring a
graph walk and useless as something to read, and the card has room for both:
the sweep below puts the whole thing at 2.6% of what the machine can hold.

`authored.py` reads a directory of text files into the same `article` table,
with the same `source`, so `buildwikisearch.py` takes no new argument and
cannot tell them apart:

```bash
python data/silo/generate.py
python data/silo/authored.py --report      # <- and re-run after any generate
python buildwikisearch.py --db data/silo.db --source silo --out dist/SILO
```

Ten entries ship in `authored/` — incident reports, committee minutes, a
maintenance log, a judicial direction on what the archive may be asked. They
carry no `edge`, no `fact` and no `entity_type`: a written entry is findable
and readable, and the graph can neither walk to it nor from it. The oracle
answers *about people* from the graph, and this is the archive it is sitting
on.

**Re-run it after any re-generate.** `generate.write` opens with
`DELETE FROM article WHERE source = ?`, which takes these too — the same shape
as `data/wikipedia/birthplaces.py` step 2a.

### What a written entry costs, against a generated one

Codes are learned per corpus, so #51's 30.6% on Wikipedia leads said nothing
about either of these. Learned over the corpus and packed one entry at a time,
which is what `write_text` does:

| | entries | raw | packed | saving | bytes each |
|---|---:|---:|---:|---:|---:|
| written | 10 | 15,240 | 10,721 | **29.7%** | 1,524 |
| generated | 4,000 | 450,020 | 99,077 | **78.0%** | 112 |

**Written prose packs like Wikipedia's — 29.7% against 30.6% — and the
generator's leads pack like a template, because that is what they are.** The
78% is not a compression result, it is a measurement of how little the
generated corpus says: a lead that is one sentence with the nouns swapped is
mostly a sentence the packer has already seen.

So the two are not interchangeable on the card. A written entry costs about
1,070 packed bytes and a generated one about 25 — **forty of them for every
document somebody wrote.**

Which still does not make prose the constraint. The ceiling is a count and not
a size: the accumulator is one byte per article whatever that article holds, so
a card of 502,016 *written* entries is as legal as one of 502,016 generated
ones and comes to about 540 MB of `.DAT`. The format has offsets for 4 GB and
the machine has an SD slot. Filling it would take fifteen hundred novels'
worth of writing, and the writing is the part that runs out.

### An article is capped by what the device reads, and it was not

`READ_ARTICLE` reads exactly one `CHUNK` — 2,048 packed bytes — and `UNPACK`
walks it until it has seen the two NULs ending the title and the lead. An
article packing to more than that **does not truncate**: the second NUL is not
in what was read, so the decoder carries on into whatever the last query left
in SRAM.

Nothing checked this, because every lead had been 300 characters since the
format was written. Asked for a 3,000-character lead the machine printed about
two and a half thousand of them and stopped, and looked entirely well while
doing it — emulated SRAM starts zeroed, so the decoder ran into zeros and took
them for the terminators it was waiting on. On hardware it would run into
whatever the previous query left.

`libsearch.write_text` now refuses an article past `MAX_PACKED_ARTICLE` or past
the `2 * CHUNK` it unpacks into, naming the article. `buildwikibin` asserts the
two constants against its own `CHUNK`, so the build refuses exactly what the
device cannot finish.

`CardSearch.article` was reading 4,096 packed bytes against the device's 2,048,
which is the more embarrassing half: a card the machine could not finish was
one the reference finished fine, so every test that compares the two would have
agreed with the wrong one. It reads `MAX_PACKED_ARTICLE` now.

The cap on a written entry is therefore the device's and not a taste. Byte-pair
packing only ever replaces a pair with one byte, so packed text is never longer
than what went in, and capping the *raw* entry at the packed limit is a cap no
prose can get past however badly it compresses. That is why `authored.MAX_BODY`
is derived rather than guessed: a character count would have needed a
compression ratio, and the ratio is a property of the corpus.

All ten entries come back off a real card byte-for-byte identical to the
reference, at 1,414 to 1,536 bytes each.

### And then the screen broke them in half

Nothing in this repository has ever emitted a VDU sequence. All fifty-seven
print sites push one character through `RST 10h` and let the terminal decide
where a line ends, which was invisible for as long as a lead was 300 characters
of one paragraph. Fifteen hundred bytes of prose is not.

`PRWRAP` measures the next word before printing the space in front of it, and
breaks the line instead when it will not fit. No lookahead buffer is needed:
the whole article is already unpacked in `TEXTBUF`, so the word can be measured
in place. A paragraph break the author wrote is honoured rather than treated as
another space, which is the only formatting `authored.py` keeps.

```
Incident Report 214-11: Cistern Pump Failure, Level 142
At approximately 0340 on the eleventh day of the two hundred and fourteenth
year, the primary cistern pump on Level 142 stopped without warning. The
Third Shift pump operator on duty logged the silence before the pressure
alarm reached her, which is the only reason the loss was held to eleven
hours of supply rather than the full reserve.

Water Treatment attended within the hour. The fault was traced to the lower
bearing housing, where a seal had been weeping for long enough to leave a
salt line the width of a thumb...
```

**106 bytes, and it cost nothing at all.** The article ceiling moves in whole
256-article pages — an article is 257 bytes of budget and the gap holds a whole
number of pages — so 106 bytes of program did not cross a boundary and the
limit is still 502,016. That is the granularity from [#65](../../pull/65) paying
for something rather than just being a fact about the arithmetic.

`AgonHost` models no screen; it collects what `RST 10h` was given. That is the
right level to assert at, because the *program* is what has to decide where a
line ends — so the tests read the character stream the way a terminal would and
check that no line runs past the width and no word is split across two.

### Two of them lose their own name

`Ration Appeals Panel, Case 2196` asked for by its own title returns the
generator's `Ration Appeals Panel` — the committee stub — and
`Relic Disposal Committee, Minutes of Year 217` likewise. Both written entries
are on the card and both are found; they are not first.

This is BM25 doing what it is for. The stub is eleven words long and the query
terms are most of it, so it scores above a fifteen-hundred-byte document that
mentions the committee once in its title. Nothing is broken and nothing needs a
setting changed.

It is worth knowing because it is the shape of the problem authored entries
have generally: **a written entry named after something the generator already
writes about competes with it, and usually loses.** Naming an entry for the
thing it is *about* is the instinct, and the instinct is wrong here. An exact
title collision is refused outright by `authored.py`, because taking the name
would delete the generated article — but a near miss like these two is legal,
findable, and second.

### The same corpus at four sizes, and what actually gets dearer

Everything above was measured on one corpus, where "cost tracks how widely a
term scatters" and "cost tracks how big the corpus is" cannot be told apart —
every term that is rare in a silo of ten thousand is rare in a silo of that one
size. `sweep.py` builds the same corpus at four sizes to separate them.

```
python data/silo/sweep.py            # search-only cards, no classifier, ~7 min
```

| people | articles | IDX MB | DAT MB | acc KB | of the card | absent | rare, 3 docs | common | docs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5,000 | 6,984 | 4.6 | 0.6 | 6.8 | 1.4% | 2,939 | 54,776 ±1,457 | 600,853 | 6,922 |
| 10,000 | 13,302 | 5.0 | 1.2 | 13.0 | 2.6% | 3,834 | 57,248 ±2,892 | 1,139,072 | 13,240 |
| 20,000 | 26,026 | 5.8 | 2.5 | 25.4 | 5.2% | 5,684 | 59,833 ±4,005 | 2,222,849 | 25,964 |
| 37,000 | 47,371 | 7.0 | 4.8 | 46.3 | 9.4% | 8,792 | 62,426 ±2,404 | 4,041,041 | 47,309 |

Three columns, and the middle one is the experiment: `absent` is a word no
corpus holds, `rare` is the mean of five words holding at exactly three
documents, and `common` is the widest-scattering term there is. Holding the
posting count fixed at three while the corpus grows sevenfold is the only way
to ask whether an article nobody searched for costs anything.

**It does, and the amount is exact.** Subtracting the floor from each row:

| | |
|---|---|
| a query that finds nothing | **1,910 + 37 per page**, to the instruction at three of four sizes |
| three documents, above that floor | 51,837 / 53,414 / 54,149 / 53,634 — flat |
| the widest term, per document | 86.4 / 85.7 / 85.4 / 85.2 |

The `rare` column has moved twice while this file was being written, and
**that is the sample rather than the cost**: the five words are drawn from
whichever terms hold exactly three documents in *that* corpus, so a corpus with
a few hundred more articles offers a different five. The middle row is the one
the experiment is about — the same three documents cost the same above the
floor however large the corpus around them — and it is as flat as it was.

So the cost of a question is `1,910 + 37 × pages + 85 × documents touched`, and
only the middle term knows how large the corpus is. **The conclusion the
one-corpus tables reached survives — what sets the price is how widely a term's
postings scatter — but it is not the whole sentence.** There is a floor that
grows with the corpus whatever is asked, because both passes still walk the
page table to find out which pages to skip. Skipping a page is cheap. Deciding
to skip it is 37 instructions, and there is one of those per 256 articles
however empty they are.

At the card's 502,016-article limit that floor is about **74,000 instructions a
query** — 1,961 pages of tiering overhead before a single posting is read. Set
against the 7.6 M the Wikipedia card's worst query costs it is nothing, and it
is the reason the tiering exists at all. It is still the one cost in this
design that a bigger corpus cannot avoid.

`IDX` barely moves: 4.6 MB at 6,984 articles and 7.0 MB at 47,371, because
`libsearch.NUM_BUCKETS` is 1 << 20 and the empty bucket table is 4 MB before a
single posting is written. At this scale the index is mostly the table.

### The corpus cannot reach the card, by a factor of ten

The sweep stops at 37,000 people because `generate.py` will not go further. Two
walls, and the near one is the calendar: the seventh cohort is born in year 220
and `NOW` is 220, so `populate` refuses at **37,559** rather than housing people
who have not been born yet. Behind it is the geometry, at roughly 57,500 —
`LEVELS` is 144, a floor holds `BEARINGS × RINGS` = 72 dwellings, and 10,368
homes is all there are.

A search card scores **502,016 articles** ([#62](../../issues/62)). 37,558
people is about 47,000 articles, which is 9.4% of it. So the sizing question
this corpus was built to answer has an answer it cannot demonstrate: the card
is not what stops this corpus, and nothing here reaches the point where it
would be. `tests/test_silo.py` pins the inequality rather than the two numbers,
which move with the seed — what must not change quietly is which side of the
card they fall on.

### The classifier was two and a half times larger than it needed to be

`classify.py` defaults to 256,192 hidden units. Nothing had ever asked whether a
twenty-way decision needs them. Swept over the silo's paths, with accuracy on
trained phrasings and on unseen ones averaged over three held-out splits:

| hidden | weights | trained | unseen |
|---|---:|---:|---:|
| 256,192 | 85,760 | 96.1% | 45.0% |
| **128,96** | **30,592** | **95.3%** | **45.8%** |
| 64 | 9,472 | 90.1% | 43.8% |
| 32 | 4,736 | 76.1% | 39.1% |
| (none) | 2,560 | 81.4% | 37.8% |

128,96 gives up 0.8 points for 2.8× fewer weights and is no worse on unseen
phrasings — that column is noise at either width. Below it the loss is real: 64
costs six points, 32 costs twenty, and **a 32-wide bottleneck is worse than no
hidden layer at all**, which is the shape of a layer too narrow to carry 128
buckets rather than a model too small to learn.

Measured on the card, not extrapolated — both cards built from the same corpus
on the same commit, since [#51](../../pull/51) repacked `.DAT` and comparing
across it would have measured that instead:

| | 256,192 | 128,96 |
|---|---:|---:|
| binary | 94.4 KB | **38.9 KB** |
| a question, at one hop | 756,277 | **383,117** instructions |
| card bytes | 4,961 | 4,961 |
| routes correctly, trained phrasings | 95.8% | 95.6% |

Both arms were measured before initials were joined and before the encoder was
widened, which is why neither matches [what the card costs
now](#the-hop-limit-on-the-actual-machine). The comparison is between them.

Near enough half the work for 0.2 points. **Card bytes do not move at all**,
which is the cleanest confirmation that the classifier is arithmetic and not
I/O — and therefore that shrinking it is free everywhere except accuracy.

### It is short of grammar, not short of data

Nothing tried against the ~45% unseen-phrasing number moved it — not masking,
not position bands, not halving the model. All three were changes to the
encoder or the architecture. So the remaining question was whether the limit is
the machine at all, and it is not.

> This section was right and is the only one in this file that got to be right
> twice. Writing the wordings it asks for took the number to **65.3%** — see
> [the rest of them](#and-the-rest-of-them-554-to-653). Everything below is the
> argument that made it worth doing.

Train on **k** of the nine wordings left after the held-out three, evaluate on
the same three at every point, three seeds each:

| phrasings | rows grow with k | rows held at 7,200 |
|---:|---:|---:|
| 1 | 17.3% | 17.4% |
| 2 | 22.7% | 22.7% |
| 3 | 31.4% | 32.7% |
| 4 | 36.3% | 36.7% |
| 6 | 39.2% | 40.6% |
| 9 | **45.8%** | **45.8%** |

Two things, and the second is the one that matters.

**The curve is still climbing at nine** — 39.2% to 45.8% for the last three
wordings, with three-seed spreads that do not overlap. Whatever this classifier
is short of, it has not run out of it.

**The two columns are the same.** The right-hand arm holds the training set at
7,200 rows however few wordings it is split across, so three phrasings get 120
questions each instead of 40. It buys nothing: 32.7% against 31.4%, inside the
noise at every k. **More examples of the same sentence are worth nothing; more
sentences are worth everything.** That is a fact about the phrasebook and not
about the corpus, and it is the first thing measured here that says what to do
next rather than what not to.

What it does not say is where the curve ends. Nine points of grammar is what
`relationpaths.py` happens to contain, and extrapolating past the last
measurement is how the numbers in this repository have gone wrong before. The
test is to write more wordings and re-run this — with the caveat that a second
dozen written by the same hand on the same afternoon will be more like the
first dozen than a stranger's would be, which would understate the gain.

### Twelve more wordings are worth seventeen points to the class that gets them

`tools/grammar_pilot.py` is that test at a fifth of the price: twelve more
wordings for five paths rather than for all twenty-six, chosen to span the
range — `child_of_of` was at 3.3% held out, `crew_is` at 56.7%.

They live in `relationpaths.EXTRA` and are **training-only**, which is what
makes the comparison honest. A path given twelve more wordings while still
holding out three has a held-out set with more neighbours to learn from, so it
scores better for a reason that is not grammar; here the held-out three are
drawn from the original twelve and are identical in both arms. Five paired
seeds:

| | 12 | 24 | paired diff | t |
|---|---:|---:|---:|---:|
| the five extended | 39.2% | **56.1%** | **+16.9 ± 3.9** | 4.30 |
| the twenty-one that did not | 59.1% | 55.9% | **−3.2 ± 0.9** | −3.43 |
| **overall** | 55.4% | 55.9% | +0.5 ± 0.9 | 0.54 |

**Twelve wordings are worth about seventeen points to the path that gets
them** — the largest effect anything in this file has had on the held-out
number, against +7.5 for the bucket sweep — and the prediction held, that the
worst classes gain most:

| | 12 | 24 | |
|---|---:|---:|---:|
| `shift_is` | 38.7% | 67.0% | **+28.3**, t = 5.63 |
| `child_of_of` | 20.2% | 47.0% | **+26.8**, t = 5.21 |
| `works_in` | 34.3% | 48.2% | +13.8, t = 2.42 |
| `job_is` | 34.7% | 44.5% | +9.8, t = 1.41 |
| `crew_is` | 68.0% | 73.8% | +5.8, t = 0.77 |

`child_of_of` is the clearest case of the mechanism in the corpus. Its three
held-out wordings were all *"name / tell me a child of X"* — one sentence
shape, and one none of the nine it trained on used — and they scattered over
seven classes with no winner. That is not a collision with a neighbour, it is
having no region at all for a frame the model never saw.

**And at this point the corpus appeared to gain nothing** — which is the part
the [next section](#a-second-five-and-the-conclusion-above-is-wrong) overturns,
so read the arithmetic below as a description of five classes growing rather
than of grammar. The twenty-one untouched paths lost 3.2 points:

|  | five gain | rest lose | net |
|---|---:|---:|---:|
| unbalanced | +101 questions | −81 | +21 of 3,240 |
| balanced | +83 | −73 | +10 of 3,240 |

**Redistribution accounts for 80–88% of the gain.** Territory moves; almost
nothing is created.

Two explanations were tested and refused. It is not the **prior**: the extended
classes also gain twice the training rows, so `classify.train(balance=True)`
was run to weight the loss by inverse class frequency, and the damage did not
move — −2.9 ± 0.6 against −3.2 ± 0.9. And it is not **capacity**, which would
scatter the losses; they go to the five specifically. Of the 117 extra misses
the twenty-one take, 114 land on one of the five.

So a class with twenty-one wordings covers more of trigram space than one with
nine, and grows into whatever was next to it. What that does *not* establish —
and what the next section had to be run to find out — is whether the growth
stops being taken from somebody once everybody is doing it.

### A second five, and the conclusion above is wrong

The paragraph this replaces said the conserved sum leaned towards growth being
zero-sum whoever does it, and named the measurement that would settle it: a
second, disjoint five — matched for difficulty, 38.2% held out against the
first group's 39.2% — with three arms rather than two.

It does not lean that way. Five paired seeds:

| | none | first | both | |
|---|---:|---:|---:|---|
| first five | 39.2% | **56.2%** | 53.1% | +13.9 over none, t = 3.29 |
| second five | 44.7% | 40.3% | **60.1%** | +15.3 over none, t = 8.32 |
| the other sixteen | 63.4% | 60.3% | 58.4% | −5.0, t = −4.55 |
| **overall** | 55.4% | 55.8% | **57.7%** | **+2.3 ± 0.7, t = 3.36** |

**Growing the second five raised the corpus by 1.9 ± 0.8 points (t = 2.37) on
its own**, and ten grown classes are worth +2.3 against none. Zero-sum is
refused: the second group's gain did not come out of the first, which gave
back 3.2 points of its seventeen and not significantly (t = −1.56).

What actually changes with coverage is how much of the gain is taken rather
than made:

| classes grown | gained | lost by the rest | net | redistribution |
|---:|---:|---:|---:|---:|
| 5 of 27 | +101 questions | −81 | +21 | **80%** |
| 10 of 27 | +175 | −96 | +79 | **55%** |

The first pilot was not measuring a ceiling, it was measuring **five classes
outgrowing twenty-one**. Broaden the growth and a larger share of it is new.

### And the rest of them: 55.4% to 65.3%

Ten paths were still on twelve wordings, so they got twelve more. `EXTRA` now
holds 240 sentences and **every path except `refuse` trains on twenty-one** —
the six the prefix repair took to twenty-four arrive at the same number by the
other route, and `tests/test_silo.py` asserts it, because a class left behind
is not merely behind.

| | none | first | both | all | none → all |
|---|---:|---:|---:|---:|---|
| first five | 39.2% | 56.2% | 53.2% | 52.5% | **+13.3**, t = 3.61 |
| second five | 44.7% | 40.3% | 59.5% | 59.3% | **+14.6**, t = 7.07 |
| last ten | 62.5% | — | 56.0% | **78.8%** | **+16.3**, t = 5.36 |
| already at 21, plus `refuse` | 64.6% | — | 61.8% | 59.3% | −5.2, t = −3.48 |
| **overall** | **55.4%** | 55.8% | 57.6% | **65.3%** | **+9.8 ± 1.3, t = 7.33** |

**Nearly ten points**, which is more than every other repair in this file put
together — the bucket sweep, the previous record, was worth 7.5.

Growing the last ten was worth **+7.6 ± 1.2 (t = 6.15)** on its own, and the
fifteen classes grown before them gave back nothing for it: −0.7 and −0.2, both
inside the noise. Whatever the first pilot was measuring, it was not a ceiling.

### The curve is the finding, not any point on it

| classes grown | gained | lost by the rest | net | **taken rather than made** |
|---:|---:|---:|---:|---:|
| 5 of 27 | +101 questions | −81 | +21 | **80%** |
| 10 of 27 | +175 | −96 | +79 | **55%** |
| 20 of 27 | +363 | −44 | +319 | **12%** |

Redistribution does not merely shrink as coverage broadens, it nearly
disappears. At five grown, four fifths of the gain came out of somebody else's
region; at twenty, one eighth does. The first pilot's conserved sum was a fact
about **five classes outgrowing twenty-one**, and reading it as a fact about
grammar was the mistake — one this file made in print and is leaving in print
two sections above.

The only group that ends up worse is the seven that were not grown, and they
are worse for a reason that is now the whole point: they were the ones already
carrying twenty-one wordings while everybody else carried nine, and that
advantage is gone. Six of them are the prefix-repaired paths. `refuse` is the
seventh, and its forty-eight wordings are four question shapes rather than one.

### A third dozen, and the curve bends

The paragraph that used to be here said where this stops was not established
and named the measurement: another dozen for five paths, taking them from
twenty-one wordings to thirty-three while everybody else stays at twenty-one.
`relationpaths.EXTRA_THIRD` is it.

**Measured when it held only those five**, which is a pilot and not the state of
the file — re-running `tools/grammar_pilot.py` today gives the second table
below, because `EXTRA_THIRD` covers all twenty now. Five paired seeds said the
return halves:

| the same five paths hold | held out |
|---:|---:|
| 9 wordings | 39.2% |
| 21 | 52.5% |
| 33 | **58.4%** |

**+5.9 ± 1.2 (t = 5.05)**, against +13.3 for the dozen before it. Still real,
still significant, and half the size.

| | all | three | paired diff | t |
|---|---:|---:|---:|---:|
| the five grown again | 52.5% | **58.4%** | +5.9 ± 1.2 | 5.05 |
| second five | 59.3% | 61.5% | +2.2 ± 2.2 | 1.01 |
| last ten | 78.8% | 78.7% | −0.1 ± 2.2 | −0.04 |
| already at 21, plus `refuse` | 59.3% | 59.9% | +0.6 ± 1.6 | 0.35 |
| **overall** | 65.3% | **66.9%** | +1.6 ± 0.8 | 2.05 |

**And this time nobody paid for it.** Not one of the other three groups moved
outside its own noise, where the first pilot took 3.2 points off twenty-one
classes to give seventeen to five. That completes the picture the redistribution
table was drawing: territory is taken when a class grows past its neighbours and
not when it grows alongside them, and at twenty-one wordings apiece there is no
past to grow into.

The other fifteen paths then got theirs, which is 180 more sentences and the
whole corpus on **thirty-three wordings apiece**:

| | all (21) | three (33) | paired diff | t |
|---|---:|---:|---:|---:|
| first five | 52.5% | 59.1% | +6.6 ± 2.8 | 2.38 |
| second five | 59.3% | 63.8% | +4.5 ± 2.7 | 1.66 |
| last ten | 78.8% | 84.0% | +5.2 ± 1.9 | 2.70 |
| already at 21, plus `refuse` | 59.3% | 56.6% | −2.7 ± 2.7 | −1.01 |
| **overall** | 65.3% | **68.5%** | **+3.3 ± 0.5** | 6.06 |

So the whole curve, every path holding the same number of ways to ask:

| wordings per path | held out | what the last dozen bought |
|---:|---:|---:|
| 9 | 55.4% | — |
| 21 | 65.3% | **+9.8** |
| 33 | **68.5%** | **+3.3** |

Diminishing and not yet flat. 18% of the third dozen's gain came out of the
seven that did not grow, against 12% for the second — both small enough to be
the same story: territory moves when a class grows past its neighbours, and
these grew alongside them.

### The diversity check made a prediction and did not earn it

`tools/phrasebook_diversity.py` has always been run as a checkbox — see the
number fall, proceed. The third dozen was the first chance to ask whether it
*predicts* anything, because it failed: within-class similarity fell for only 9
of 20 paths against 16 of 20 for the second dozen, and cross-class similarity
rose to 0.192 from 0.177. Fifteen of those paths were written in one register —
somebody at a terminal talking to a filing system — so the frame carries no
class information and the head noun does all the work.

The prediction was on the record before the run: materially less than the +4.4
that extrapolating the five-path result implied. It came in at **+3.3**, which
is 25% short and is also what ordinary diminishing returns look like. The two
cannot be told apart here.

Nor does the within-experiment comparison settle it. The five paths whose third
dozen was written freely gained 6.6 against 4.5 and 5.2 for the fifteen written
to a register — the right direction, and confounded, because those five also
started from the lowest baseline and [worse classes gain
most](#twelve-more-wordings-are-worth-seventeen-points-to-the-class-that-gets-them).
The register-written `last ten` gained 5.2 from a baseline of 78.8%, which is
the row that argues hardest against the register mattering much.

**So the metric flags padding and is not shown to predict yield.** That is a
smaller claim than it was being used for, and worth writing down before
somebody uses a similarity score to decide not to write sentences.

### Before writing more wordings, the encoder had 128 buckets

The next move was obvious and wrong to make first. Writing more wordings meant
trusting the caveat above, so `tools/phrasebook_diversity.py` measured it
instead: how much a path's wordings resemble each other in the 128 buckets the
model actually sees, and how far a held-out wording is from the nearest one
trained on.

**The caveat does not hold.** Per-path held-out accuracy against per-path
novelty correlates **−0.126** across the twenty-one paths — nothing. The 44.5%
is a fact about the model, not an artifact of a phrasebook that repeats itself,
and more varied wordings would not have depressed it.

What the instrument did find was worse. Held-out wordings sit only **0.225**
away from their nearest training twin — 77.5% similar to something the model
has already seen — and it still gets more than half of them wrong. And of the
misses, **a quarter are a path losing to its own prefix**:

```
class_is class_is_of  ->  class_is           71
mother_is mother_is   ->  mother_is          64
father_is father_is   ->  father_is          61
```

Those paths already say *grandmother* in five of their twelve wordings. The
distinguishing word is there and the encoder is losing it, so no amount of
English fixes that quarter.

**859 distinct trigrams, 128 buckets, 85% of them sharing one.** Every bucket
occupied, 6.7 trigrams apiece — so a trigram that separates two paths arrives
on top of six that do not. `libinfer.NUM_BUCKETS` had been 128 since the first
commit; [#54](../../pull/54) swept the classifier's *hidden* width and nothing
had ever swept its *input* width.

| buckets | held out | three seeds | trigrams colliding |
|---:|---:|---|---:|
| 128 | 45.0% | 42.7 / 46.8 / 45.4 | 85% |
| **256** | **52.5%** | 54.5 / 51.2 / 51.8 | 71% |
| 512 | 51.7% | 53.4 / 48.4 / 53.1 | 49% |
| 1,024 | 51.2% | 51.7 / 50.8 | 27% |

**+7.5 points from one constant**, with three-seed spreads that do not overlap
— against masking (noise), position bands (worse) and halving the model (no
change). All of it arrives at 256 and none of it after, which is the happier
half of the result: **the device takes the bucket index from the hash's low
byte and puts it in one register, so 256 is also the most it can address**
without a wider index everywhere. The sweep and the hardware agree on the same
number for unrelated reasons.

Collisions keep falling past 256 and accuracy does not, so collision is the
mechanism up to a point and not the whole story. What is left at 256 is the
prefix quarter, which did not move: it is 19.6% of misses at 128 and 23.9% at
512 — fewer in absolute terms because there are fewer misses, but a larger
share of what remains. That is a different problem and it is still open.

### The prefix quarter, repaired lexically

Buckets did not touch the prefix confusions, so they got the treatment the
diagnosis actually implied. Not more wordings — *different* ones. Six paths,
the three pairs that lost to each other, twelve new wordings each chosen to say
the same thing **without the token the pair shares**: *gran*, *nan*, *granny*
where every existing wording said "grandmother"; *schoolfellow* and *taught
with* where they all said "class"; terse forms like `{s}'s dad` for the one-hop
paths that were losing upward.

At 256 buckets, seed 0, three wordings held out, both arms on identical code:

| | 12 wordings | +12 on six paths |
|---|---:|---:|
| misses | 48.9% | **40.9%** |
| of those, prefix confusions | 21.2% | **14.8%** |
| prefix misses, in questions | 261 | **153** |
| `class_is class_is_of` → `class_is` | **70** | off the table |
| `father_is` → `father_is father_is` | 35 | **19** |
| `mother_is mother_is` → `mother_is` | 51 | 46 |

**The worst pair in the phrasebook stopped being a pair**, and prefix misses
fell by two in five. The mechanism predicted it: remove the shared token and
the encoder can separate what the words already distinguished.

(The first version of this section reported 20.7% → 15.2%, measured before
[#82](../../pull/82) took the refusal class from twelve wordings to
forty-eight. That changes the class balance every other number is drawn from,
so both arms were re-run against the phrasebook that ships. The finding held;
the figures moved.)

Two things stop this being a clean win.

**The confusion partly reversed rather than vanishing.** `class_is` now loses
to `class_is class_is_of` 46 times, up from 40 — the one direction that got
*worse*. The pairs are still confusable; what mostly changed is which of the
two wins. Half the repair was aimed at the one-hop paths for exactly this
reason, and it worked for `father_is` (35 → 19) and not for `class_is`.

**The overall number is not a fair comparison and is not claimed as one.** Six
paths now have twice the wordings while still holding out three, so their
held-out set has more neighbours to learn from — `tools/phrasebook_diversity.py`
measures novelty falling from 0.188 to 0.100 on `mother_is`. Some of 48.9% →
40.9% is that, not the disambiguation. The prefix *share* is the honest column,
because it is a ratio within misses.

Extending every path to twenty-four and holding out six would settle it. That
is the measurement this section is short of.

### What the width costs on the card

Measured on a real silo card, same corpus and same 128,96 hidden layers:

| | 128 | 256 |
|---|---:|---:|
| held-out phrasings | 44.5% | **49.9%** |
| weights | 30,592 | 47,072 |
| `SILO.bin` | 38.9 KB | 55.9 KB |
| articles this image can score | 467,200 | 449,792 |

**17,408 articles for five points.** On a corpus of 13,082 that is free; on the
whole of Simple English Wikipedia at 283,997 the ceiling is still 1.6× the
corpus.

One figure worth not misreading: `classify.py` reports the model as "11,768
bytes packed 2-bit", and that is the `.npz`. The eZ80's compact kernel
interprets **a byte per weight**, so what the card carries is 47,320 — which is
where sixteen of the seventeen kilobytes went.

The count travels in the model file the way `position_bands` does, and is
written only when it differs from 128, so every model trained before this
existed still loads as what it is and no shipped artifact moved.

### Position bands lose, and now they lose with error bars

`--position-bands` seeds each trigram's hash with where in the query it
appeared, so word order stops being discarded ([ENCODING.md](../../ENCODING.md)).
It looks like the obvious lever on the ~45% unseen-phrasing number, since
`who is the father of X's father` and `who is X's father` differ by structure
and share every word.

| bands | trained | steady | unseen, three seeds |
|---|---:|---:|---|
| **flat** | 95.3% | **114/240** | **45.8%** — 45.4 / 46.6 / 45.5 |
| 2 | 95.4% | 93/240 | 35.6% — 35.6 / 36.5 / 34.6 |
| 4 | 93.8% | 81/240 | 29.5% — 26.4 / 33.5 / 28.7 |
| 8 | 91.4% | 48/240 | 21.5% — 17.6 / 22.5 / 24.3 |

Monotone, and the three-seed spreads do not overlap — this is well outside the
noise that killed the masking result. `data/questions/relations.py` already
reported bands losing on the Wikipedia class set and said why: no class there
is another class reversed, so word order carries no signal while the banding tax
on the buckets still applies. The silo's twenty paths have the same property,
and behave the same way. That note asks for a multi-seed re-run before the
figure is quoted, and this is it.

Two things worth taking from the table beyond the verdict. **Trained accuracy
barely moves at two bands — 95.4% against 95.3% — while unseen phrasings lose
ten points**, which is a clean demonstration that the in-grammar number hides
the damage. And **banding makes the classifier more name-sensitive, not less**:
steadiness falls from 114/240 to 48/240, because the same name in a different
position now hashes differently.

### The hop limit, on the actual machine

Measured when `CLIMB_LIMIT` was 6, which is why generation 6 fails here. It is
8 now, and this is the measurement that said raising it was safe:

```
  hops   instructions      +/-  card bytes    +/-  answered
     1        366,655   19,950       4,701    161     20/20
     2        366,092   25,275       4,840    166     20/20
     3        371,171   27,931       5,095    271     20/20
     4        373,118   26,852       5,219    177     20/20
     5        367,864   20,850       5,266    168     20/20
     6        384,938   26,845       9,419    175      0/20  <- past the hop limit
```

Generation 6 needs a sixth hop and a `CLIMB_LIMIT` of 6 allows five. On the eZ80
that is not an error message: the walk returns nothing, the program falls back
to listing articles, and the card bytes double because a fallback reads article
text and a graph answer does not.

That column read `2/20` until the entity lookup was fixed, and the two were not
successes — they were two different people resolving to one document.

Re-measured on the card this now builds, at the limit of 8 and eight names per
generation rather than twenty:

```
  hops   instructions      +/-  card bytes    +/-  answered
     1        484,650   10,544       4,646    116       8/8
     2        476,713   19,439       4,706    122       8/8
     3        482,960   32,692       5,070    362       8/8
     4        484,602   24,875       5,117    165       8/8
     5        468,650   21,015       5,122    103       8/8
     6        475,643   32,756       5,384    167       8/8
```

**Generation 6 answers, and costs what every other generation costs.** That is
the claim the limit was raised on, now made against the machine rather than
against `libgraph`.

The instruction counts are a third above the table before it and **none of that
is the graph** — see [where a question's time actually
goes](#where-a-questions-time-actually-goes), where the hop cost has fallen
below what this instrument resolves and the classifier has taken the difference.
`SILO.bin` grew from 38.9 KB to 55.9 KB when the encoder went to 256 buckets,
and layer one at twice the width is twice the arithmetic; the five classes
added since are 576 weights of 47,648, which is 1.2%.

### The limit counts values examined, not hops

Everything above, and every comment in this repository, described `CLIMB_LIMIT`
as a count of hops. It is not, and the difference is exactly one.

Both walkers test the type at the **top** of the loop and give up when the count
runs out, so the value the last hop reached is never tested at all:

```python
for _ in range(climb_limit):
    if self.is_a(here, name):
        break
    here = hop(here)          # <- the value this lands on is only tested
else:                         #    if there is another iteration left
    return None
```

The eZ80 does the same thing — check, decrement, give up on zero, and only then
hop — which is precisely why nothing caught it. Two implementations agreeing
tells you they match, not that they are right, and this is the failure mode that
argument has.

So **a limit of n buys n − 1 hops.** Generation g is exactly g hops from its
founder, measured over all 10,000 people, so the limit of 6 this was written
against bought generations 1 to 5 and generation 6 fell one short. Three
separate files reached that correct conclusion through a backwards explanation,
and `tests/test_silo.py` asserted `range(1, CLIMB_LIMIT)` and was right for a
reason nobody had written down.

At 8 it buys seven hops and this corpus has seven generations, so the limit is
no longer what stops anything here. The test that demonstrated it now lowers the
limit to do so, rather than relying on the default to bite — otherwise the only
test of the bound would be one that passes because nothing exercises it.

### Which makes it worth choosing

`buildwikisearch --climb-limit`, threaded through `buildcard.py`. The limit is
an immediate in `GW_CLIMBTO` rather than an unrolled loop, so the two cards are
the same size — **one byte differs between them, at offset 3291, and it is the
number itself.** Both binaries are 39,865 bytes.

Eight subjects a generation, on both cards:

| gen | hops | limit 6 | instr | card bytes | limit 7 | instr | card bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 8/8 | 368,649 | 4,633 | 8/8 | 368,649 | 4,633 |
| 2 | 2 | 8/8 | 361,798 | 4,686 | 8/8 | 361,798 | 4,686 |
| 3 | 3 | 8/8 | 368,153 | 5,053 | 8/8 | 368,153 | 5,053 |
| 4 | 4 | 8/8 | 369,687 | 5,096 | 8/8 | 369,687 | 5,096 |
| 5 | 5 | 8/8 | 355,772 | 5,097 | 8/8 | 355,772 | 5,097 |
| 6 | 6 | **0/8** | 375,877 | 9,310 | **8/8** | 360,646 | 5,354 |

Two things worth taking from it. **Generations 1 to 5 are byte-identical across
the two cards** — same instructions, same card bytes — so a deeper limit costs
nothing whatever on the climbs that do not reach it. The loop is bounded by the
answer, not by the bound.

And **answering generation 6 is cheaper than failing it**: 360,646 instructions
against 375,877, and 5,354 card bytes against 9,310. Failing means falling back
to listing articles, and reading article text costs more than a binary search
does. The hop limit was never buying speed.

What it buys is termination. A cycle in the data — two places each inside the
other — has to stop somewhere, and that is the whole reason there is a number.
Six was a containment depth for Wikipedia's `in_country`, where places are not
nested six deep; it was never a pedigree depth, and this corpus is seven
generations tall. It stays at 6 by default because that is Wikipedia's number
and this card is the one that should ask for something else.

### Two stages that are not the graph

**Entity lookup: 100% first**, over 500 people, up from 88.6%. Only *first* is
usable — the walk follows the top hit and nothing else.

It was 88.6% because **2,264 of the 10,000 share a first and last name** with
somebody and differ only by a middle initial. That was not a weak signal, it
was *no* signal: `libsearch.tokenize` dropped single characters at both ends,
so `Amanda M. Wilson` and `Amanda X. Wilson` were not similar queries, they
were **the same query**, and the tie-break decided who you meant. 95% of every
lookup miss was that.

The fix is to glue an initial to the name after it — `mwilson` — which makes a
rare, highly specific term out of exactly the character that tells them apart.
Indexing the 26 letters on their own would do the opposite: each would land on
hundreds of scattered documents and flag every page. Titles and aliases only,
because that is where a name is an identity rather than a mention.

It cost 2.9% more postings, changed nothing on Wikipedia's twenty probes, and
made queries *cheaper* — `alexander e wong` went from 173,966 instructions to
154,276, because `ewong` is rarer than `wong`.

And it deleted the two generation-6 "answers" in the table above, which is the
part worth pausing on. `Amanda M. Wilson` and `Amanda X. Wilson` had both
resolved to the same document and both answered `Kyle I. Wilson.` at
byte-identical cost — the graph right about the wrong person, with nothing on
the screen to say so. With the initials joined, generation 6 fails **0/20**:
the machine now reports its hop limit honestly for every one of them.

**The classifier is where the accuracy goes.** Three numbers, and the first one
means nothing:

| | |
|---|---:|
| a `--val-frac` split over queries | 96.8% |
| **phrasings it was never trained on** | **44.5%** |
| questions it *was* trained on | 95.8% |
| phrasings that answer the same way whatever the name | **124/240** |

> The second row is **49.9%** on the card this now builds. It was 44.5% for as
> long as the encoder had 128 trigram buckets, which nothing had ever swept —
> see [before writing more wordings](#before-writing-more-wordings-the-encoder-had-128-buckets).
> The paragraphs below are the diagnosis made at 128 and every word of it still
> holds; the number moved for a reason none of them names.

The first is the trap `data/README.md` warns about, measured: these questions
are templated, so a held-out "who is X's father" still has "who is Y's father"
in the training half. Holding out whole *phrasings* instead costs 52 points.

The last row is the one worth staring at. For **half the phrasings, changing
only the subject's name changes the classification** — the encoder hashes the
whole question into 128 trigram buckets and a name is most of a short question,
so who you ask about is most of what is asked. `who is alexander e wong's
father` routes to the grandfather path; `who is corey w wong's father` routes
correctly. Same question, different person, different answer.

### Masking the name out: tried, measured, not shipped

If the subject is most of what the encoder sees, take it out. The oracle
resolves which document a question is about *before* it needs the relation —
`ask` searches first, and so does the eZ80 program — so the entity's words can
be removed rather than reasoned about. `liboracle.mask` does it and
`relationpaths.py --mask` regenerates the training set that way.

| | steady phrasings | trained phrasings | unseen phrasings |
|---|---:|---:|---:|
| as shipped | 123/240 | **96.1%** | 44.5% |
| masked | **239/240** | 95.0% | 53.3% *(one seed)* |

It does exactly what it was aimed at and **nothing else**. Consistency was not
what limited accuracy — a model fails an unseen wording because it never saw
the wording, and taking the name out does not teach it that "grandad" means two
hops.

The third column is what decided it. +8.8 points at seed 0 became **−5.4 at
seed 1** and 0.0 at seed 2: mean +1.1%, which is noise of exactly the size
`data/questions/relations.py` already documents for this measurement. Quoting
the seed-0 run would have been the same mistake as the two disputed values of
the multi-hop number, made deliberately.

So the trade is a consistent 95.0% in place of an inconsistent 96.1%, plus new
eZ80 code to read a title back off the card and strip its tokens before
`TOKENIZE`. Not worth it. The code stays so the negative result is
reproducible, and nothing calls it.

It also cannot be tested on Wikipedia's one-hop classes at all: SimpleQuestions
records a subject as a Wikidata Q-id rather than as the words appearing in the
question, so there is nothing to remove. This corpus could answer the question
only because it knows who every question is about.

**`data/questions/relations.py` had already rejected masking**, which was found
after the fact and is the more interesting half. Its reason is stronger than
"it did not help": there, masking *actively destroys* the question, because
`what country is X in` is only a place question because X is a place, and with
X removed `in_country` collapsed to 0%.

That mechanism cannot fire here. Every subject in this corpus is a person, so
the entity's type distinguishes nothing and masking is merely neutral rather
than harmful. Two corpora, one repair, two different reasons to refuse it —
and the general one is Wikipedia's, not this one's.

### A dense graph never says "I don't know"

Wikipedia's oracle falls back to listing articles when the graph has no edge,
and 54% of its articles carry no infobox, so it falls back often and visibly.
This corpus has no gaps. Every walk the classifier asks for completes, so a
misrouted question produces a fluent, confident, wrong answer with no symptom
at all — and the one failure the machine *can* report is the hop limit.

Completeness takes away the machine's ability to say it does not know. That is
worth having measured before wishing a corpus were denser.

### Giving it back, as a class rather than a threshold

`libinfer.classify` is a bare argmax. There is no score, no margin and nowhere
to put a confidence cut-off, so the only way this machine can decline is to be
*taught* declining — the way `examples/smalltalk` carries CLINC's out-of-scope
utterances as an `IDK` class rather than as a rule.

> **That first sentence was true of the reply and never of the arithmetic**, and
> [the runner-up](#the-second-choice-was-there-all-along) is the correction. The
> logits are computed either way; `classify` was throwing all but one of them
> away. The margin between the top two has a median of 122 where the answer is
> right and 42 where it is not, so a cut-off had somewhere to go the whole time.
> The `refuse` class is still the right mechanism for the four shapes it names
> — a threshold cannot know that a *count* is unreachable — and the paragraphs
> below stand. What does not stand is the claim that this machine cannot tell
> when it is unsure.

`relationpaths.PATHS` now holds a twenty-first label, `refuse`, with twelve
phrasings covering the four shapes above: a count over a set, a maximum over
one, an intersection of two ancestor sets, and a count around the ring.

On the card it needs its own step count. Zero was already taken — it means "no
edges for this phrase", which sends the machine to the article list — so
`libgraphcard.REFUSE` is 0xFF and the walk routine jumps to a message instead
of a walk. `None` and `[]` are different things all the way from `paths_for`
through the `.GRF` to the eZ80.

```
? how many cousins does amanda m wilson have
I do not know that one.

? who is amanda m wilson's father
Larry O. Wilson.
```

**A refusal is the cheapest thing the card does** — 2,573 card bytes against
4,663 for an answer, because it reads no article text and walks no graph.

### What the class costs, and what it does not fix

| | 20 paths | 21 with `refuse` |
|---|---:|---:|
| binary | 39,865 | 40,030 |
| trained phrasings | 95.6% | 95.4% |
| **phrasings never seen** | **44.5%** | **44.3%** |
| steady phrasings | 114/240 | 116/252 |

A twenty-first class costs 165 bytes and nothing else. Both accuracy columns
move less than the seed-to-seed noise this file has already documented, so the
class is free in the only budget that was in question.

Held out, **`refuse` scored 47.5%** — above the 44.3% mean and mid-table among
the twenty-one. Two caveats, and the second is the interesting one.

Its number was not comparable to the others. For a path, twelve phrasings are
twelve ways of asking one question; for `refuse` they were three ways each of
asking four *different* questions, so holding out three at random could remove
a whole shape rather than a wording of a familiar one. A harder split, not a
better classifier.

> Superseded by [#82](../../pull/82), which is the answer to that caveat:
> the class was short of *wordings* rather than short of coherence. It holds
> forty-eight now and scores 77.2%, and splitting it four ways by question
> shape — the obvious repair, and the one this paragraph implies — is worth
> nothing at all. The 47.5% below is what twelve wordings bought.

And **when a refusal is missed it goes where the words point**: 32 of the 63
misses land on `crew_is`, because "who is the oldest person on X's crew" shares
almost every term with "who is on X's crew". The rest scatter over `father_is
father_is`, `job_is` and `works_in located_in`.

That is exactly the misrouting the class exists to prevent, still happening on
the wordings where an answerable path is a near neighbour in trigram space. The
class converts about half of these questions from a confident wrong answer into
a refusal. It does not convert them all, and the ones it misses are the ones
that look most like questions this corpus can answer.

### And the class is fragile to anything else being added

Counting became a walkable step, so the obvious next move was to teach the
classifier to ask for one. Measured first, three seeds, before writing a line
of it into the vocabulary:

| | classes | held out | `refuse` | the counts | refusals answered as a count |
|---|---:|---:|---:|---:|---:|
| as shipped | 21 | 44.9% | **56.7%** | — | 0 |
| with two count classes | 23 | 45.7% | **30.0%** | 73.3% | 8.7 |

The count classes work — 73.3%, well above the 45.7% mean. **They cost the
refusal class twenty-seven points**, which is why they are not in
`relationpaths.PATHS` and why the card still cannot be asked for a count.

The prediction that motivated the measurement was **wrong**, and being wrong is
what makes it worth writing down. The expected collision was between `how many
people live on {s}'s floor`, which is refused, and `how many people were born
on {s}'s level`, which is now answerable — two sentences a word apart, one
reachable and one not. That is not what happened. Breaking the leak down by
shape, at one seed:

| refusals answered instead of refused | 21 classes | 23 classes |
|---|---:|---:|
| `which of {s}'s crew is eldest` → `crew_is` | 32 | 32 |
| `is {s} any relation to the sheriff` → *seven different classes* | 26 | 57 |
| total, of 120 | 63 | 89 |

The `crew_is` leak is **identical in both** — it is the pre-existing one
measured above and counting did not touch it. Every one of the twenty-six extra
failures is the *intersection* shape, which simply found new places to go, and
twenty of them went to a count.

So the fault is not a wording collision. **`refuse` is four unrelated question
shapes under one label, and the intersection shape has no stable region in
trigram space** — `is X any relation to the sheriff` shares almost no
vocabulary with `how many cousins does X have`, yet they are the same class.
Adding *any* vocabulary gives those questions somewhere new to land; counting
was the occasion, not the cause.

### The split was the obvious fix, and it is worth nothing

So `refuse` was split by shape — four labels all encoding to
`libgraphcard.REFUSE`, which costs the card nothing because the step table only
needs to know a phrase *is* a refusal — and each was written twelve wordings,
the same as every answerable class.

It works. It is also not why it works, and the control is the whole story:

| | classes | refusal recall | answerable |
|---|---:|---:|---:|
| one class, 12 wordings *(what shipped)* | 21 | 56.7% | 44.6% |
| **one class, all 48 wordings** | 21 | **77.2%** | 42.2% |
| four classes, the same 48 wordings | 24 | 73.7% | 42.5% |

Refusal is scored as **did it refuse at all**, not as did it pick the right one
of four, because that is the only distinction the eZ80 can make.

**One class holding forty-eight wordings beats four classes holding the same
forty-eight.** The split contributes nothing; the wordings contribute
everything. The diagnosis above — that the class had no coherent region — was
wrong, or at least was not the binding constraint. It was short of grammar, which
is the same answer [#63](../../pull/63) reached about the chain classes and the
same one the [phrasing curve](#it-is-short-of-grammar-not-short-of-data) reached
about everything else. Three wordings per shape was simply too few.

So the shipped arrangement is one class with forty-eight wordings, and the four
labels are gone.

### What it costs, in the currency this repository cares about

| | refusal recall | answerable | **answerable questions refused** |
|---|---:|---:|---:|
| 12 wordings | 56.7% | 44.6% | 3.2% |
| 48 wordings | **77.2%** | 42.2% | **10.0%** |

It catches twenty more points of the questions it should decline, and wrongly
declines seven more points of the ones it could answer. That is a judgement
rather than a measurement, and the judgement is that it is worth it: a wrong
refusal is visible and unhelpful, a missed refusal is a confident wrong answer
with nothing on the screen to say so, and this file has argued from the start
that a machine with gaps that says so beats one that is merely unreliable.

<h3 id="what-shipping-the-counts-cost">And one of the two counts is free</h3>

The measurement above said the counts cost the *old* twelve-wording
arrangement twenty-seven points and this one fourteen, landing it above where
it started. **That comparison was against a baseline that no longer ships**,
and it does not survive being made against the arrangement that does. Ten
seeds, paired, held-out phrasings, everything else held fixed:

| | classes | refusal recall | answerable | the counts |
|---|---:|---:|---:|---:|
| no counts *(the 48-wording class)* | 21 | **86.9 ± 4.0** | 52.5 ± 0.9 | — |
| **`count_child_of` only** | 22 | **80.0 ± 4.1** | 52.5 ± 0.8 | 56.2 ± 7.4 |
| both counts | 23 | **68.3 ± 6.0** | 54.0 ± 1.1 | 58.5 ± 4.2 |

Paired per seed, the drop from no counts is **6.9 ± 6.8** for the child count
(t = 1.02, indistinguishable from nothing) and **18.6 ± 6.9** for both
(t = 2.68). The difference between them is **11.7 ± 5.6** — all of the cost is
one class, and it is `born_on count_born_on`.

So `count_child_of` ships and the level count does not. It is still a path the
card can walk; it is not a question the classifier is taught to ask for.

### It is not that the level count steals the refusals

That was the prediction, and the breakdown refutes it. Of ninety-four missed
refusals across three seeds, **nine went to a count class**. The two refuse
shapes that are themselves about counting both got *better*:

| refuse shape | 21 classes | 23 classes | of |
|---|---:|---:|---:|
| a count of a union | 9 | **0** | 80 |
| a maximum | 34 | **9** | 40 |
| an intersection | 0 | 35 | 120 |
| a count round the ring | 0 | **48** | 117 |

The forty-eight are the ring count, and they go to `lives_at` and its
compositions — the paths they share words with. So the level count does not
capture those refusals, it **displaces** them: teaching the model to separate
`how many people were born on {s}'s level` from `how many people live on {s}'s
floor` moves the second out of the refusal region and into the dwelling path
next door, which answers it with an address.

The collision was exactly where it was predicted to be. What was wrong was the
expectation of what a collision looks like in the scores — not the near class
winning, but the far class losing its grip on a neighbour it was already
holding weakly.

### Three seeds could not have found this

Every other sweep in this file uses three. Three seeds put the refusal spread
at ±16 and ±22 points and the arms overlap completely; the effect only becomes
legible at ten, and even there two of the ten seeds move the other way. That is
a caution about the rest of this file rather than about this measurement.

### So the next three classes were measured the same way, and are free

`tools/class_cost.py` is that method as an instrument rather than as an
afternoon: two arms per seed, the phrasebook with the new labels and the same
phrasebook without them, paired so the spread that swamped the three-seed
sweeps cancels. Ten seeds, held-out phrasings, everything else fixed.

`shared` is held-out accuracy over the labels in **both** arms, which is the
only comparison available — an arm that answers more kinds of question has a
different denominator. `refuse` is scored as *did it refuse at all*.

| | without | with | paired diff | t |
|---|---:|---:|---:|---:|
| shared | 53.7% | 52.8% | **−0.9 ± 2.0** | −0.45 |
| refuse | 81.5% | 83.9% | +2.4 ± 8.2 | 0.29 |
| `born_on` | 56.6% | 63.1% | +6.5 ± 4.3 | 1.53 |
| the three new classes | — | **56.0%** | | |

**Three classes cost nothing measurable**, and score above the mean of the
classes they joined. That is the opposite of the counts result four sections
up, where two classes took 18.6 points off `refuse` — and the difference is
not size, since this arm adds one more class than that one did.

The hypothesis the two results together suggest is that a new class is
expensive exactly when it lands *inside* an existing region rather than beside
it. `born_on count_born_on` had to separate "how many were born on X's level"
from `refuse`'s "how many live on X's floor", which are a word apart. Nothing
about a year or a fate is near any of `refuse`'s four shapes. Untested, and
`class_cost.py` is where to test it next.

At three seeds this looked like a four-point loss. It is not one, and being
wrong the first time is the whole reason the tool exists.

The `born_on` row is the one that was expected to be a cost and reads as a
gain. Its two arms overlap heavily — one seed puts it at 7.5%, another at
82.5%, because three held-out wordings out of twelve is most of what decides
it — so 6.5 ± 4.3 is a direction rather than a number. What it is not is
evidence of the collision the vocabulary was chosen to avoid.

### And the hypothesis it suggested does not survive being tested

The paragraph above proposes that a class is expensive when it lands *inside*
an existing region and cheap when it lands beside one. The level count is the
test: it is the class that cost 11.7 ± 5.6, and "how many were born on X's
level" sits a word away from `refuse`'s "how many live on X's floor".

Ten paired seeds against the twenty-five-class phrasebook that now ships:

| | without | with | paired diff | t |
|---|---:|---:|---:|---:|
| shared | 53.2% | 53.6% | +0.4 ± 0.7 | 0.52 |
| refuse | 83.9% | 80.3% | **−3.6 ± 2.1** | −1.69 |
| `lives_at` | 35.2% | 32.5% | −2.7 ± 3.1 | −0.85 |
| the level count | — | **65.2%** | | |

**3.6 points, not 11.7.** The class that was supposed to be the expensive one
is a third as expensive as recorded, and the gap between "inside" and "beside"
is 2.7 points rather than twelve. The hypothesis is not supported.

It is also not refuted, because **this is not a replication.** [#89](../../pull/89)
deleted the level count's twelve wordings along with the class, so
`relationpaths.CANDIDATES` holds twelve *new* ones written to the same brief.
Two explanations fit the result and this measurement cannot separate them: the
arm changed, or the sentences did. The second is the likelier — `refuse`'s ring
count leans on *live*, *reside*, *population*, *souls* and *flats*, and a
differently-written dozen can be much further from those than the originals
were without anybody intending it.

Which is the finding worth keeping, and it is about the file rather than the
phrasebook: **an 11.7-point cost was recorded against inputs that no longer
exist.** `CANDIDATES` is there so the next rejected class leaves its wordings
behind, and so this row can be argued about with something in front of it.

What it is not is licence to ship the level count. One unreplicated arm with
confounded inputs is how a number gets into this file and stays there.

## The second choice was there all along

Everything above treats the classifier as though it emitted one answer. It
emits a logit per class and `classify` returns the argmax of them, so the
runner-up and the distance to it were computed and discarded on every question
this file has ever measured. `libinfer.rank` stops discarding them. Over the
silo's 3,000 held-out questions:

| | |
|---|---:|
| right at rank 1 | 66.8% |
| right in the top 2 | **81.1%** |
| right in the top 3 | 87.3% |
| rank 2 holds the answer rank 1 missed | **43.3% of misses** |

**And the margin knows when it is wrong.** The gap between the top two logits
has a median of 86 where the answer is right and 26 where it is not:

| refuse below a margin of | refused | of those, wrong | accuracy of what is kept |
|---:|---:|---:|---:|
| — | 0.0% | — | 66.8% |
| 9 | 10.8% | **69.6%** | 71.2% |
| 31 | 30.3% | 61.9% | 79.2% |
| 61 | 50.2% | 53.5% | 87.2% |

That is a confidence signal from a machine [documented as having
none](#giving-it-back-as-a-class-rather-than-a-threshold), and on the eZ80 it
is a second running maximum inside `ARGMAX` — one more compare in a loop that
already visits every logit.

### What it buys, and what it costs, which is the same thing

`liboracle.Oracle(backoff=n)` tries the runner-up when the first path finds no
edge **and** the top two were closer than `n`. Over 600 held-out questions on
the real card:

Of 600 held-out questions, 127 had a first path with no edge. **Two out of three
of the answers the runner-up supplies are to a different question**: 88
answered ungated, 27 of them by the path the question actually asked for. That
is not a bug in the backoff, it is what answering from the runner-up *means*,
and it is the failure this file has argued against since its first paragraph —
fluent, confident and wrong, with nothing on the screen to say so.

So it is off by default and the margin gates it, because a first choice that
wins by a mile and still finds nothing is more likely a real gap — asking when
somebody still alive died — than a misroute:

| gate | backed off | answered what was asked |
|---|---:|---:|
| never *(`backoff=0`)* | 0 of 127 | — |
| `backoff=25` | 31 | **48.4%** |
| `backoff=75` | 56 | 42.9% |
| always | 88 | 30.7% |

**The reasoning for the gate is better than the measurement of it.** Four cards
have been measured now and the tight gate beats the loose one on every one, by
between six points and a factor of two — 40.0% against 19.3%, 32.0% against
16.5%, 48.4% against 30.7%. Each is a single held-out split, so no particular
size is worth trusting; what survives all four is the direction and the shape
of the trade, that gating answers fewer questions and is right about more of
them.

A fact reached this way does not speak like one either — `liboracle.SECOND`
renders it as *"Second Shift, if I have your meaning."* rather than *"Second
Shift."*, which is the something on the screen.

**None of this is a better oracle, it is a different one**, and which one is
wanted depends on whether the machine is being measured or played with. A demo
that must answer everything sets `backoff` high and accepts that a fifth of
what it says is a reply to a question nobody asked. Everything else in this
file was measured at 0 and still is.

## The worst fallback was the one nobody looked at

When no path walks, the oracle hands over an article. That has been the design
since the beginning and the reasoning for it is in `liboracle`'s docstring: a
strictly worse answer, marked as such. What the reasoning misses is *which*
article — the search runs over the whole question, so a question the classifier
misread resolves to whatever BM25 liked about the words in it, and the machine
replies with a paragraph about somebody else.

The subject is already known by then. `libgraph.record` reads it back out: the
forward table is sorted by subject, so one person's edges are contiguous and a
record is a binary search and a scan — the same shape as `count`, and about
thirteen rows.

```
? when did sharon k smith die
Not that I hold. On Sharon K. Smith the archive has: born Year 166, born on
Level 59, father Dylan R. Smith, mother Claire X. Adams, trade Sheriff, works
in Sheriff's Office, shift Second Shift, crew Sheriff's Office Second Crew 5,
schooled with Class of 166 (B), lives at 10 100 A.
```

Over the same 600 held-out questions, by what the machine ended up saying:

| | fact | partial | record | search |
|---|---:|---:|---:|---:|
| as it was | 75.8% | 3.0% | — | **21.2%** |
| with records | 75.8% | 3.0% | 20.5% | **0.7%** |
| records, `backoff=25` | 80.5% | 3.5% | 15.3% | 0.7% |
| records, backoff always | **89.7%** | 3.8% | 6.2% | 0.3% |

**The paragraph-about-somebody-else outcome goes from a fifth of all
questions to seven in a thousand**, and unlike the backoff this trades nothing: a
record invents no answer, every word of it is an edge, and it is about the
person the question named. So it is on by default where `backoff` is off.

### And a fact said one word at a time

`VOICE[FACT]` was `"{value}."` — a name and a full stop, whatever had been
asked. `liboracle.SAYS` gives each path a sentence, keyed by the label the
classifier already emits, so the answer says what was walked:

```
? who is the father of alexandra h anderson
Her father is David K. Anderson.

? which flat is alexander e wong in
He lives at 138 800 C.
```

The pronoun comes from the subject's **`entity_type`** and not from its `sex`
fact, which matters more than it looks: types are on the card and facts are
not, so a pronoun read from `sex` would be a register the eZ80 could never
speak in. `generate.write` already types every person `man` or `woman`.

Where the corpus does not say — and Simple English Wikipedia types nobody —
the fallback is **the subject's own name** rather than *they*. "They was born
in Steventon" is what a pronoun fallback actually produces, and a name agrees
with every verb these templates use: *Jane Austen was born in Steventon.*

One ordering decision is load-bearing. A hedge outranks a sentence, so a
[second-choice answer](#the-second-choice-was-there-all-along) still reads
"Third Shift, if I have your meaning" rather than "He works Third Shift".
Dressing up an answer to a question nobody asked is the failure this file
keeps naming, not the fix for it.

A path with no entry falls back to `{value}.`, which is what the machine said
before this table existed — so a relation added to the corpus and forgotten
here degrades to terse rather than to a `KeyError`.

Two things the record is not. It is **not an answer**, and `oracle.py --evaluate`
scores it zero on purpose — a listing of everything held about a person
contains the answer to most one-hop questions about that person, so scoring
its text would be the most flattering metric in this repository. And it is
**not on the card**: this is `liboracle`, and the eZ80 still prints its article
list. Whether 24 relation names and a scan are worth the program bytes there is
a separate question, and the answer to it is not in this file.

## Using it as an oracle for authored fiction

Everything above measures the card. This is what an author of a Silo-like
Interactive Fiction would need to know before writing against one, and most of
it is a constraint rather than a capability.

### What it can be asked

Two things, and they do not overlap.

**About people, from the graph.** Twenty-six question shapes — parent, spouse,
job, shift, crew, class, dwelling, move-in year, neighbour, section, birth
level, birth year, generation, death year, fate, and the compositions of those.
A question in one of those shapes about somebody in the corpus is answered with
a sentence naming what was walked, in about 470,000 instructions, whatever the
corpus size.

Three of the twenty-six answer for only part of the corpus. `died_in_year` and
`fate_is` reach the 73.5% who are dead; `moved_in_year` reaches the 26.6% who
are alive and housed. Those are the places a classified path stops for a reason
a reader can check, and everywhere else it completes.

One of the twenty-six is answered with a **number** rather than a name: how
many children somebody has. The machine prints the tally and a full stop, and
zero is one of the things it can print — that is an answer, not a failure to
find one. A second count, how many people were born on somebody's level, is
walkable and [deliberately not taught](#what-shipping-the-counts-cost).

> That was true of the card and false of `oracle.py` for as long as counting
> has shipped, and the reason is a suffix. `count_child_of` ends in `_of`, so
> `liboracle._walk` took it for the inverse of `count_child`, found no such
> relation and fell through to the article list — the eZ80 answering with a
> number while the Python answered with a paragraph. Nothing caught it because
> the card reads a step table where a count is its own *kind* rather than a
> name with a suffix, so the two implementations disagreed in the one place
> neither was checked against the other. Found by a new wording routing into
> the class, fixed, and now asserted from both directions in
> `tests/test_liboracle.py`.

**About anything, from the text.** Any entry — generated or written — is found
by the words in it. `data/silo/authored/` holds ten documents nobody generated,
and asking for a phrase in one returns it. That is a search engine, not an
oracle: it hands over prose and makes no claim about it.

### The graph knows nothing about written entries, and that is the point

A written entry carries no `edge`, no `fact` and no `entity_type`. So a *path*
question that lands on one cannot be answered, and what the machine does then is
fall back to showing the text:

```
? who is the cistern pump failure's father
Incident Report 214-11: Cistern Pump Failure, Level 142
At approximately 0340 on the eleventh day of...
```

The classifier routed that to `father_is`, the search resolved it to the
incident report, and the walk found no edge. The fallback is the honest answer,
and it is only available because the entry has no edges to walk. **An authored
entry can never be the subject of a fabricated fact**, because there is nothing
there to fabricate from. Giving written entries their own edges would take that
away, which is the argument against doing it.

### A name gets the record, and nothing is guessed

```
? lookup edward y butler
Edward Y. Butler
  born: Year 203
  father: William N. Butler
  ...
```

`LOOKUP <name>` is the third way in, and the only one with no classifier in
it. `SILO.NAM` holds every title under two 24-bit hashes of its normalised
form — and `First M. Last` under `FIRST LAST` too — so a typed name is
fourteen probes of nine bytes, then the forward table's run for that
document, a line an edge. 12,904 instructions against a question's 465,179,
and no accumulator. A name several people share is listed, not picked.
[`IF.md`](../../IF.md) has the measurement and the argument.

### Three different ways of saying no

Worth keeping apart when writing dialogue for the machine, because they mean
different things and the order they fire in is fixed:

| | |
|---|---|
| `Nothing on the card matches that.` | it does not know **who** you mean |
| `I do not know that one.` | it knows who, but not **that question** |
| `No record under that name.` | a `LOOKUP` for a name the index does not hold — 144 card bytes, the cheapest thing the card does |

The search runs before the classifier, so a refusal only fires once a subject
has resolved. `how many cousins does zzqqxx have` gets the first message, not
the second, at 7,101 instructions — the cheapest thing the card does.

### The four questions a path cannot express

Composition — follow this, then that, in either direction — is the whole of what
this machine reasons with. It stops at aggregation, ranking and set
intersection, and these are the four shapes it stops at:

| | why |
|---|---|
| how many cousins does X have | a count over a set; a path ends in a value |
| who is the oldest on X's crew | ~~a maximum it can enumerate but not rank~~ — [it ranks now](#ranking-was-not-out-of-reach-either) |
| is X related to Y | an intersection of two recursive ancestor sets |
| how many live on X's floor | a count around the ring: a program, not a query |

`libgraph.extreme` walks the second one and the classifier is not taught to ask
for it, so **twelve of the forty-eight `refuse` wordings now decline a question
the graph could answer**. That is the wrong way round and it is the state of
the code rather than a decision: teaching it would be a twenty-sixth class,
which is a `class_cost.py` run, and the crew wordings are the ones that already
leak into `crew_is` most heavily. Whoever does it should read [what the level
count did](#and-the-hypothesis-it-suggested-does-not-survive-being-tested)
first.

All four still route to `refuse` and are declined about half the time on
wordings the classifier never saw. **The other half still misroute**, and predictably: a
refusal whose words overlap an answerable path lands on that path. Anything
phrased around a crew tends to reach `crew_is`.

For an author that is a rule about *phrasing*, not about content. A question the
machine must decline is safest when it shares as few words as possible with one
it can answer — and "who is the oldest person on X's crew" is about as unsafe as
it gets.

### Rules for writing entries

- **Do not name an entry after something the generator writes about.** An exact
  collision is refused by `authored.py`; a near miss is legal and loses. Two of
  the ten shipped entries do exactly this — `Ration Appeals Panel, Case 2196`
  asked for by its own title returns the committee stub, because BM25 prefers an
  eleven-word document the query terms are most of.
- **1,952 bytes an entry**, derived from what the device reads rather than
  chosen. Longer is refused at build time.
- **A written entry costs about forty generated ones** on the card — 1,070
  packed bytes against 25 — and the ceiling is still a count, not a size, so
  neither is the constraint.
- **Re-run `authored.py` after every `generate.py`**, which deletes them.
- The classifier knows twenty-six shapes and one refusal. A question outside all
  twenty-seven does not fail; it lands on whichever of them it looks most like.

### What this is not

It is an oracle you query, not a world you are inside — and the world you are
inside is now a separate program, deliberately, because a question costs ~4,600
card bytes and a move has to cost none. See [`IF.md`](../../IF.md).

**The map for that world comes out of this database.** `apartment`,
`next_along`, `next_out` and `located_in` are geography stored as edges rather
than arithmetic, which was done for the card's sake — the eZ80 has no modulo —
and turns out to be exactly what a turn loop wants:

```bash
python data/silo/buildworld.py --floors 2 -o SILO.bin
```

144 landings, 14 departments and one ring of 72 dwellings was 230 rooms, and
`libworld.NOWHERE` caps it at 255 — which is why a dwelling is now a *door*
on its floor's ring rather than a room. 144 landings, 14 departments and 29
rings is 187 rooms and 2,088 doors, and the whole silo walks:

```bash
python data/silo/buildworld.py --floors all -o SILO.bin
```

**And the world reaches back into this corpus through two verbs.** A thing the
player is carrying may name an entry — `Thing.subject` — and `CONSULT LEDGER`
at the terminal types that name at the archive on their behalf. Every door
on a ring is a household on the card too: `ASK 600A ABOUT NOTICE` asks it
what it is to the name on the notice, and the answer is the graph path that
joins them, in its department's register — see
[`IF.md`](../../IF.md#testimony-from-records). So the entries
reachable in play are the ones somebody has physically found a reference to,
which is a constraint on the author rather than on the card: a person nothing
points at is a person nobody can look up.

`data/silo/items.py` is the seed, and it is the one place here that writes
prose *about* the generated corpus rather than quoting it: ten sentences with
holes in them, nine of which the alphabetically-first cleaning fills. The
notice names who was sent out, the key names their flat, the photograph in that
flat names who they married. Nothing about the objects is derived — the corpus
has none — but everything they say is.

Save and restore are on the device now, and a question is the one thing a
turn writes to the card: two bytes on the end of the archive's log, which the
next game reads before its first prompt. [`IF.md`](../../IF.md) has both.
## Counting was not an aggregate after all

"How many children does X have" was listed here as a question no path could
express. That was right about `follow` and **wrong about the graph**. The
reverse table is sorted, so every record for one object is contiguous: a count
is a binary search followed by a scan — a loop and a counter, not an aggregate.

> **This sits next to the `refuse` class above, and somebody should measure the
> seam before counting reaches the card.** Checked rather than assumed: none of
> the twelve `refuse` phrasings is a count over a single relation. They are
> counts of a *union* ("how many cousins"), a maximum, an intersection, and a
> count around the ring — all still out of reach, so the class is exactly as
> defensible as it was.
>
> The hazard is trigram distance, not logic. `how many people live on {s}'s
> floor` is trained as a refusal and `how many people were born on X's level`
> is now answerable, and those two share almost every term. That is the same
> near-neighbour misrouting the section above measures, where 32 of 63 missed
> refusals landed on `crew_is` for exactly this reason.
>
> **The hazard was real and cost one of the two counts its place.**
> `count_child_of` is in `relationpaths.PATHS` and the card answers it;
> `born_on count_born_on` is not, for the 11.7 points it takes off the refusal
> class. The measurement is [above](#what-shipping-the-counts-cost) — including
> what this paragraph got wrong about how a collision shows up in the scores.

`libgraph.COUNT` makes it a step. `count_child_of` is "how many children";
`born_on count_born_on` hops to a level and counts what points back at it.

| | steps | walk | in the phrasebook |
|---|---:|---:|:---|
| how many children does X have | 1 | 100% | yes |
| how many people were born on X's level | 2 | 100% | [no](#what-shipping-the-counts-cost) |

A count ends the walk, because a number has no edges — there is nowhere to hop
from three.

The second row is the distinction this file keeps having to make: **what the
graph can answer and what the classifier is taught to ask for are two different
lists**, and the second is shorter on purpose.

What is genuinely out of reach is narrower than "aggregates", and worth stating
precisely now that one of them has moved:

- ~~**a maximum**~~ — this said "the card reads ids, not birth years", and
  reading ids turned out to be [exactly what makes it
  work](#ranking-was-not-out-of-reach-either): the ids ascend with the year, so
  comparing them *is* comparing birth years. The sentence was right about the
  mechanism and wrong about which way it cut.
- **a count of a union** — "how many cousins" tallies the children of *two*
  parents' siblings, and one scan tallies one relation.
- **"related on any line"** — the paternal line is answered below; any line
  needs the ancestor sets rather than their tops.

### The eZ80 carries counting

Three pieces, and each was the size the paragraph above guessed. `GW_COUNT`
scans forward from the record `GW_FIND` lands on rather than returning it — 83
bytes, and it needs no second search because `GW_FIND` is a *lower bound*, so
the first record of a run is exactly where it stops. `libgraphcard.COUNT` is
`0xFE`, a spare kind byte beside `PLAIN`'s `0xFF`, so a count step is the same
two bytes as any other and the card does not grow. `PRNUM` prints a 24-bit
number in decimal, which the program had never needed: 332 bytes, unrolled over
the powers of ten because this machine has no divide.

A count costs a hop and then a scan. On a 150,000-edge table, 17,910 t-states
for the search and 860 for each record tallied, so a count of twenty is twice a
hop and a count of five hundred is twenty-five times one.

On this card, asked as a player would ask it:

| query | answer | instructions | card bytes |
|---|---:|---:|---:|
| how many children does Joshua U. Kim have | 7 | 485,950 | 2,866 |
| how many children does Aaron A. Baker have | 0 | 516,188 | 3,658 |
| *who is Joshua U. Kim's father* (a hop, for scale) | — | 519,414 | 8,871 |
| *how many were born on his level* † | 642 | 1,244,428 | 27,480 |

Every count is exactly what SQL says. A small count is **cheaper than an
ordinary question**, because the scan is shorter than the search that found the
subject.

† Measured on a card built before the level count was dropped from the
phrasebook, and kept because it is the only figure here for a *large* count:
642 records is 2.4x a hop, or 0.07 s. It is what the shipped card would cost if
that class were taught, and the walk still answers it — nothing routes to it.

Zero prints as `0.` rather than falling back to the article list. That is the
distinction the walk exists to preserve: the machine reached the man and found
nothing pointing at him, which is not the same as not having understood.

## Two subjects, not one

Every question above names one person. An investigation asks about pairs —
*is X related to Y*, *did X and Y work together*, *were they at school
together* — and a lookup is what you do once you already know whose record to
open.

`libgraph.common` is the smallest mechanism that answers them: **walk the same
path from both ends and compare the answers.** `founding_father` climbs a male
line until it reaches a founder, so running it twice and comparing settles
descent with no `sibling` table, no ancestor set and no join. Two walks and one
comparison of two 24-bit ids — and the walk is 1% of a query, so there is room
for a second one.

| | pairs | found | missed | false, over 1,500 unrelated |
|---|---:|---:|---:|---:|
| share a founding father | 400 | 341 | 59 | 0 |
| are on the same crew | 400 | 400 | 0 | 0 |
| were in the same class | 400 | 400 | 0 | 0 |

The pairs are drawn *because* they are connected. Two people picked out of ten
thousand share a crew about once in two thousand tries, so "always say no"
scores above 99% here and means nothing — the column that matters is `missed`.

**And the misses are the climb limit, not the comparison.** At `CLIMB_LIMIT` 6
it finds 342 of 400; at 8 it finds all 400. A pair fails when *either* person is
a generation too deep to reach a founder, so **one walk running out costs the
answer for two people** — the hop limit is twice as expensive on a pair question
as on a single one.

It also answers something narrower than "related", and the narrowness is the
honest part: a shared `founding_father` is a shared *paternal* line. Two people
with the same mother's mother do not have one, and this says they are unrelated.

**The card cannot ask this yet**, and the blocker is not the graph. The search
resolves one document and the classifier emits one path, so a question naming
two people has nowhere to put the second. That is a pipeline change — two
searches, two walks, one comparison — rather than a new capability, and the
capability is what the table above measures.

### The pipeline half, measured

`liboracle.subjects` is that change on the Python side: search, take the words
of what was found out of the question, search again. Over 400 pairs, with the
questions phrased three ways:

| | both found | in the order named | one only | wrong |
|---|---:|---:|---:|---:|
| pairs drawn at random | **99.5%** | 47.0% | 0.0% | 0.5% |
| pairs sharing a surname | **96.0%** | 52.5% | 0.0% | 4.0% |
| one-name questions | — | — | 100% | **0.0%** |

**The order is a coin flip and that is not a defect here.** BM25 has no reason
to prefer the name that was written first, and every question this shape can
ask is symmetric — X and Y share a crew or they do not. A question that was
*not* symmetric, "is X the father of Y", would need an order this cannot
supply, and there is no such class.

Two things had to be got right, and both were wrong first.

**`mask` is the wrong tool**, though it looks like the right one. It removes
every copy of the subject's words, so "is Alexander E. Wong related to Corey W.
Wong" loses *both* surnames and the second search goes looking for a man called
`corey w`, who exists and is somebody else. `residual` removes one copy of each
word instead. That distinction only bites on a corpus where 2,264 people share
a first and last name with somebody, which is to say on one that took the
trouble to be realistic about families.

**And BM25 does not decline.** Given `where was born` it returns whatever those
words touch, so the first version invented a second subject for every
single-name question. A second subject is now kept only if its own name is
still in what is left of the question — a check on whether somebody was
*named*, not on how strongly they scored, which is also the only such check
available: the second element of a `Search` result is a BM25 score in one
implementation and a phrase length in the other.

The last row of that table is the one that makes the rest usable. Nothing is
paid for a question naming one person, because `subjects` is called only when
the classifier has already said the question is of the two-person shape.

What is still missing is the eZ80's half — a second search whose answer goes
somewhere, a step kind, and a routine that walks twice — and the wordings for
it are in `relationpaths.CANDIDATES` rather than `PATHS`, because a `shared_`
label in `PATHS` would build an inert row and the card would answer it with
silence.

## What SQLite is doing

Not decoration — each of these earns its place:

| | |
|---|---|
| **generated column** | `apartment.address`, so `42 600 A` has one spelling |
| **foreign keys** | `residence → apartment`, `membership → cohort`, with `PRAGMA foreign_keys=ON` |
| **`STRICT`, `WITHOUT ROWID`** | typed columns, and the primary key *is* the storage |
| **`CHECK` constraints** | a bearing is a multiple of 30 below 720; a term cannot end before it starts |
| **views** | every derived relationship, so a conclusion is never a row |
| **recursive CTE** | `ancestor`, where the depth is a property of the pedigree |
| **`FILTER`** | the `person` view, pivoting `fact` rows back into columns |
| **FTS5** | full text over the leads, for finding a person by name |
| **`ANALYZE`** | see below |

**`ANALYZE` is not housekeeping.** Every kinship view is a three- or four-way
self-join of `edge`, and with no statistics the planner cannot tell a lookup
returning 2 rows from one returning 20,000: it chose a cross product and
`cousin` had not finished after three minutes. With `sqlite_stat1` in front of
it the same query takes 0.15s. Four hundred milliseconds, once, at the end of a
build.

The other planner lesson is in `schema.py`: **an aggregate is the end of a view
chain, never the middle.** `cousin` was originally written in terms of the
`sibling` view, which groups; SQLite will not push a join condition into a
`GROUP BY`, and the whole query fell off a cliff. Both `aunt_or_uncle` and
`cousin` are now written as chains of `child_of` for that reason.

## A murder nobody wrote

```bash
python data/silo/cases.py --seed 7              # the case sheet
python data/silo/cases.py --seed 7 -o CASE.bin  # the whole silo, with it in
python data/silo/cases.py --seeds 100           # the baseline
python data/silo/buildcard.py --skip-train --case 7   # on the shipped card
```

```
seed 7: the death of Brittney T. Crawford, Farms (Third Shift), 107 1030 A
  recorded as natural causes on the 13th; it was not.
  the circle (5):
    Destiny F. Moore    colleague  was next in line for the post ...
    Glenn M. Bonilla    neighbour  had the water dispute ...
    Jessica O. Short    colleague  was next in line for the post ...
    Lisa V. Morris      neighbour  had the water dispute ...  <- the killer
    Richard T. Green    spouse     stood to keep the flat ...
  the clues (7): notice in Cafeteria, file in Judicial, roster in the
    Sheriff's Office, log in IT, three notes on two rings
  survivors after every clue: Lisa V. Morris
  walkthrough: 132 commands, deadline turn 396
```

A Golden Age puzzle is a victim, a closed circle, motive, opportunity and
one lie, and this corpus holds every part. The victim is a death this year
the archive calls natural causes. The circle is the spouse, the household,
the neighbours, colleagues on the same shift and a committee — the views,
living only. Motive is one a relation. Opportunity is the duty list for the
night, and the lie is the killer's name on it, which the stair gate log
contradicts. The clues are documents placed down the stair as things, each
with a rule that marks it found, and nothing about the death goes into the
archive: the archive is the Voice, and `LOOKUP` will tell you natural
causes to your face.

**A case ships only if the clues leave one suspect standing.** `Case.
survivors` reads them the way a player would — a name on the duty list is
an alibi unless the gate log breaks it, a neighbour's note is an alibi — and
`generate` refuses a case where two survive. Then `libplan` finds a
walkthrough on the whole-silo world, so every clue is reachable before the
accusation, and the deadline is set from it. Over two hundred seeds none
is refused, the circle averages five, and **the spouse did it 5% of the
time** — which is the baseline the genre is measured against, and the
number that would make this a generator of one story if it were fifty.

That "none refused" used to be counted by `generate` alone, and four of the
first hundred seeds - 15, 21, 39 and 40 - then failed `World.check` when the
world was built: two suspects under one roof, a door that can name one of
them, and a killer left without a door. A flat two suspects share is now
one the killer is never drawn from, because an accusation at that door
could not say which of them was meant. Twelve of the hundred draw a
different killer for it, seed 7 not among them.

That is a bias, and it has a tell. A sixth of circles (33 of 200) have two
suspects under one roof, and those two are never the killer - so the mix
moved, measured over 200 seeds against what it was:

| the killer was | before | now |
|---|---:|---:|
| a neighbour | 50.0% | 44.0% |
| a colleague | 34.0% | 42.5% |
| a housemate | 8.0% | 7.0% |
| the spouse | 6.5% | 5.0% |
| on the committee | 1.5% | 1.5% |

The spouse's move is noise at this size; the neighbour and the colleague
are not. A player who notices that two Gordons behind one door are never
guilty has learned something about the generator rather than the case,
which a fair-play puzzle should not allow. It is left that way for now,
because the alternative is a door that resolves to a household and a fair
way to name one person in it - `ACCUSE` by name at the door, say - and that
is a change to the accusation, not to the generator.

**A second lie, on presence.** Even seeds draw it: the killer tells the
deputy they were home asleep at 0300, and either their department's rota
had them on shift then or the gate log has them on the stair. Every
innocent's alibi is the one their own `shift_is` allows, for every hour it
claims - the night shift on the duty list from 2200 to 0600, everyone else
home at 0300 by a neighbour's note, and never "all night", which would put
a Second Shift tenant at home at 2200 when the schedule has them eating -
and `_check_schedule` refuses a case where any claimed hour is not. Over a
hundred seeds, built: 50 duty-list cases, 35 broken by the gate log, 15 by
the rota, none refused. The odd seeds are word for word what they were
once the lone-door fix above was in; against the generator before it,
seeds 3, 15, 21, 23, 39, 43 and 75 have a different killer. Where anybody is at a given
hour is `libpresence`, and on the card an `ASK` at a door whose household
is all out at work, eating or on an errand is answered by a note.

**And it is on the card.** `buildcard.py --case 7` writes `CASE7.bin`, the
oracle binary carrying the whole silo and the case over `SILO.*` — 413 KB,
inside SRAM beside the accumulator — and plays its own walkthrough:

| | |
|---|---:|
| the walkthrough | 132 commands |
| instructions | 414,538 — less than one question |
| card bytes | 1,949 — the start-up reads, and not one for a move or a clue |
| the ending | won |

`tests/transcripts/case7.txt` is that walkthrough as the game said it, 573
lines, and `tests/test_transcript.py` replays it on any machine that has
the database — every word of the first generated mystery, pinned.

What version one is not: one lie shape; alibis by the duty list or a note;
documents from templates with holes; nobody ever out, because the corpus
has no clock. Each of those is the next measurement against the same
proof. (The first version also had no deadline on a case whose walkthrough
crossed the silo, because the clock was a byte; it is two now, and seed 7
closes its file on turn 396, three walkthroughs in.)

## Something to find

```bash
python data/silo/generate.py --plant 12     # and data/silo.key.json beside it
```

A corpus where everything is consistent is a phone book. Every query returns a
fact, no fact is more interesting than another, and the only reason to ask a
second question is that you wanted to know a second thing. That is the right
shape for measuring a machine and the wrong shape for using one.

`--plant N` seeds contradictions and writes down exactly what it seeded. **Off
by default** — every number above was measured without them, and a flag that
quietly changed the data under a measurement would be worse than no flag.

| kind | what is wrong |
|---|---|
| `impossible_father` | a father recorded as dying before his child was born |
| `purge` | a committee whose members were all sent to clean, within three years |
| `altered_parentage` | the `fact` table and the graph name different fathers |
| `outdated_residence` | a dead tenant the census still houses: `lives_at` kept, residence row open |

Each inverts an invariant `tests/test_silo.py` already asserted, which is the
design rather than a coincidence: a corpus is interesting exactly where it
violates something a reader assumes, and the assumptions were already written
down as tests. The test that says *no parent died before their child was born*
is the detector; for the fourth kind it is the test that says *the graph
carries the present and the table carries the history*.

The fourth is nobody's doing, which is what makes it worth planting beside the
three that are. The death was recorded and the housing list was not told, so
asking who lives at the door gets a name and asking when that name died gets a
year. True once and never updated is the commonest kind of wrong a record can
be, and a corpus whose only errors were forgeries would teach a player that
every contradiction is a conspiracy.

The third is the one worth having. `libgraph` walks edges and the `person` view
reads facts, and everywhere else they are written from one pass and **cannot**
disagree. Here they do, for a handful of people — which is what a falsified
record looks like from the inside: the card answers confidently, the database
answers differently, and neither is malfunctioning.

```
[impossible_father] Dylan W. Torres is recorded as dying in year 119,
                    1 year before Steven A. Torres was born.
[altered_parentage] The record gives Rachel W. Mathews's father as
                    John O. Wilson; the relations still lead to Eric T. Mathews.
```

### The machine cannot find any of it, and that is the point

Finding an impossible father means asking when someone died, asking when their
child was born, and *noticing*. Three steps, of which the card does two. This
repository has argued from the start that comprehension is out of reach on the
hardware; a planted corpus turns that from a limitation into a division of
labour.

Two things the planter learned the hard way, both now pinned by tests. Moving a
death earlier makes **every** child born after it impossible, so aiming at a
random child planted three contradictions and created ten — it aims at the
youngest now, and stops short of the one before. And the purge moved deaths
earlier too, manufacturing four more impossible fathers indistinguishable from
the planted ones; it respects its victims' children now.

One consequence is left in deliberately. A purged member who sat on a second
committee thins that one as well, so counting cleanings per committee finds
more clusters than were planted. A corpus where only the planted thing is
findable would teach a player to stop looking.

The key is a file beside the database rather than a table inside it, for the
obvious reason.

## Lives that add up

```bash
python data/silo/generate.py --demography 2
```

The default corpus is drawn, not lived. Seven fixed cohorts are paired
within themselves, a birth is placed against the younger parent only, a
second marriage is to anybody, a job is drawn at birth, and every death is
dealt out in one pass at the end. A careful player finds the results through
`LOOKUP`: a mother of 75, a man with two living wives, a Surgeon aged four.
In a fair-play mystery every implausible record is a false clue, and these
are louder than anything `--plant` puts in. A father who died a year before
his son was born is a quieter contradiction than a 75-year-old mother.

Version 2 keeps the cohorts and the pairing and changes the order: a death
is drawn when a person is, so a marriage can know it is a second one and a
birth can know which years both parents were alive.

- **Births inside both parents' windows.** Mother 18 to 42, father 18 to 55,
  after the wedding, before either death, and one a year per mother. A couple
  whose window is shut has no more children.
- **A birth lottery.** Every year after the founding has room for the flat
  rate that reaches `--people` by the present, and a cohort has as many
  children as fit. Births run evenly to year 219, so the living have infants.
  Below about 250 people the founders are too few to keep the line going.
  At seed 1, 100 asked for made 39, none of them alive. So version 2 refuses
  any corpus that falls more than 2% short of `--people`, the way version 1
  refuses a calendar it cannot fit.
- **Remarriage only after widowhood**, for a survivor widowed before 55, to
  an unmarried member of the same cohort within ten years of their age.
- **No job before sixteen.** Anyone under sixteen now, or who died before
  sixteen, has no occupation, department, shift or crew. The facts and edges
  are left out rather than written blank, so the `person` view reads NULL.
- **Department quotas.** The living workforce is held to weights by
  function, with Mechanical and Farms largest and Judicial smallest, by largest
  remainder.
- **Capped titles, by succession.** A Sheriff serves until death, and the next
  is appointed from the office's staff aged 30 to 60, so in the simulation the
  terms never overlap. The records carry no dates, though. `job` says Sheriff
  for every holder there ever was, and a player who compares birth and death
  years can find two Sheriffs alive and adult in the same year. The cap holds
  for the living: at most one Sheriff now. It is exactly one at every 10,000
  person seed measured, but a small office can run out of staff of
  appointable age. Seeds 1 to 10 at 600 people left two without a living
  Sheriff, and at 300 people, three. Judge and Quartermaster work the same
  way, and Deputy, Doctor and a few others have small caps.
- **Mortality as a hazard.** Infant and child terms, a constant, and a
  Gompertz term in age, loaded 1.6 times for Mining and 1.4 for Mechanical.
  One uniform draw per person, by inversion.

Seed 18 at 10,000 people, with the range over seeds 18 and 1 to 4:

| check | version 1 | version 2 |
|---|---:|---:|
| mother older than 45 at a birth | 40 (33-51), oldest 75 (58-82) | 0 at every seed |
| father older than 55 at a birth | 44 (39-72), oldest 72 (72-87) | 0 |
| people with two living spouses | 34 (29-34) | 0 |
| spouse records more than 15 years apart | 220 (192-236), widest 44 (44-53) | 0, widest 10 |
| living under 16 with a job | 94 (62-101) | 0 |
| died before 16 with a job | 47 (36-59) | 0 |
| living Sheriffs / Judges / Doctors | 46 / 21 / 28 (43-50 / 21-37 / 28-50) | 1 / 1 / 6 at every seed |
| children among the living | 3.5% (2.3-3.8%) | 21.6% (21.5-21.9%) |
| living under 4 | 0 (0-3) | 129 (129-134) |
| people | 10,000 | 9,999 (9,998-10,000) |
| living | 2,655 (2,558-2,683) | 3,002 (2,985-3,009) |
| generate and write | 2.9 s (2.7-3.4) | 3.1 s (2.8-3.3) |

Counts follow the issue that asked for this (#125): a spouse gap is counted
from both ends of the marriage, which is why version 1's figure is even.
Generation costs the same either way. The simulation is under a second, and
the rest is the SQLite write.

The price is a little realism elsewhere. 7.9% of version 2's deaths come
before thirty, against 2.1% in version 1, because the infant term is a
hazard rather than a 4% coin. The median age at death is 71 in both. Miners
and mechanics who died did so at 66.5 on average, against 70.2 for everybody
else, at seed 18. Over six seeds the two ranges are 66.3-66.6 and 70.2-71.0.

**The cases still draw.** `cases.py --seeds 100` on a version 2 corpus at seed
18 made 100 cases with none refused. The circle grew from 4.9 suspects (4 to
6) to 5.3 (5 to 7), and the spouse did it 7% of the time against 5%. One fix
was needed. A household with real children put them in the circle as
housemates and neighbours, 56 times in 100 cases, and eight of them were
the killer. The circle now takes only the living who have a trade. Everybody
in version 1 has one, so that filter changes no version 1 case, and
`tests/transcripts/case7.txt` still replays. Version 1 had the same fault on
a smaller scale: seven child suspects in 100 cases, one of them the killer.

What it is not:

- **No rank.** The issue asked for a head and a rank in every department.
  The cap gives one Sheriff, but "deputy to whom" would need a rank fact or
  edge, and that is a new relation for the card and the classifier.
- **No Mayor.** No department has the title. Adding it would change version
  1's articles.
- **No dates on an office.** A dead Sheriff's record says Sheriff, without
  the years served, so a reader sees overlapping Sheriffs that the
  simulation never had. A term would be a new fact, which is a schema
  decision.
- **No age 0.** A year is the smallest unit and births stop at year 219, so
  the youngest living person is one.
- **Departments drawn at birth.** The mortality loading uses that
  department. The quota pass afterwards moves a few of the living, which in
  principle gave some people a miner's hazard and an office job.

Version 1 stays the default, byte for byte. With the SQLite contents hashed
table by table, excluding `meta`'s generation timestamp and the new
`silo.demography` key, every table was compared against main at seven sizes
and came out identical. The sizes run from seed 7 at 60 people with
`--plant 3` to seed 18 at 10,000.

The small sizes are there because they caught something. The first draft
counted the generations it wrote, and sixty people do not reach the seventh.
So the empty `Generation N` articles vanished, every article id after them
moved, and `meta` said 3, all while the people were identical.

`tests/test_silo.py` pins two fingerprints: the 600-person version 1 world,
and the database written at 60 people, ids included. A future change cannot
move version 1 silently. Every other number in this
README was measured on version 1 and has not been re-measured on version 2.

## Years that happen

```bash
python data/silo/generate.py --demography 3     # --people is the living
```

Versions 1 and 2 draw a pedigree and then decide where everybody lived.
Nothing in them *happened*: everyone has one flat for life and a job from
the start, and the corpus knows who is related to whom but not who moved out
after the argument. Version 3 (`history.py`) founds the silo in year 0 and
runs it a year at a time to the present, and writes down what happened.
Parameters after SimSilo's `data/silo.toml` and `people.rs` (MIT, Copyright
(c) 2026 Michael Burns and Simsilo contributors).

`--people` means something different here. It is the living population the
Birth Lottery aims at, which is the silo's own rule, and not the size of the
archive. At 10,000 the archive holds everybody who lived in 220 years, which
is 38,139 people.

- **The founding.** 10,000 people in year 0, aged by the survival curve, so
  the founders are a stable population and not a cohort of 22-year-olds.
  The adults pair off, and each child goes to a founding couple who could
  have had it. A child no couple fits is a founder too, fostered by a
  household.
- **Death.** A hazard of `(0.0002 + 3e-5 e^(0.095 age)) × (1.5 − longevity)`.
  Longevity is a trait with mean 0.5 that children inherit from both
  parents. Under a year the hazard is `0.01 × (1.5 − longevity)`, and nobody
  is older than 100, at death or at the present. Fatal injuries load it
  for working Miners (+0.003 a year), the three machinery trades
  (+0.0005), carrying in Supply and Recycling (+0.00008), burns in the
  Cafeteria (+0.00004) and the fields (+0.00003). A small cleaning hazard
  falls on adults. Every death has a cause: natural, in infancy, killed at
  work, or cleaning.
- **Pairing.** Singles of 18 to 45, the widowed included, meet at a 3% chance
  a week. Each chooses among a sample of 24, weighted toward the same crew,
  class, committee and band of twelve levels and toward a close age, and
  within ten years. A partner related by a coefficient of relationship of
  0.05 or more, over four generations, is refused. That is the coefficient
  SimSilo's `kinship` computes, twice the coancestry, by Wright's path method
  (`history.Kinship`). Siblings are at 1/2 and first cousins at 1/8. First
  cousins once removed and half first cousins are at 1/16, so they are
  refused too. Second cousins, at 1/32, may marry.
- **The Birth Lottery.** Tickets are last year's deaths plus a quarter of the
  gap to the target, capped at the least of 260 per 10,000 of the target, 4%
  of the living, and 1.5 × target / 80. SimSilo's 260 is for its own 10,000.
  Left absolute, it topped a 20,000 silo out near 15,700. They are drawn by lot among partnered women of 20 to 40 whose
  husband is 18 to 55. Conception (90%, ours), miscarriage (12%) and
  stillbirth (2%) collapse into one 77.6% draw per ticket.
- **Careers.** An apprenticeship at 14, in a parent's trade 45% of the time
  and otherwise where staff are short. A job at 16 goes to a department
  short against its weight, and a crew comes with it. A surplus worker
  transfers from an overstaffed department to a short one at a 2% chance a
  week. Retirement is at 65, and the title stays on the record with a
  `retired` year beside it. Capped titles pass by succession as in version 2,
  but within the year: a holder serves until death or retirement.
- **Moves.** A couple takes a new flat with any children at home. A newborn
  is housed with the mother. A single 18-year-old leaves the parents' flat. A
  widow with no children at home moves out half the time. A child left
  with no adult goes to an adult sibling or grandparent. A flat emptied in
  one year is let from the next, so tenancies never touch.
- **Incidents.** Injuries at a yearly rate per worker: Mining 0.15, the
  machinery trades 0.05, Supply and Recycling 0.04, Farms 0.03 and
  Cafeteria 0.02. A crewmate is named as a witness. A fatal accident names
  the dead and up to three of their crew. A cleaning names the Sheriff and
  the Judge, and since #127 the adult kin and whoever last accused the
  cleaned. A storyteller adds a notable incident every third year: a
  rockfall takes a whole crew and a fire takes a corridor. Pump failures
  and the rest of the plant's are the plant's own, each with a cause; see
  "The plant" below. Thefts, disputes, ration loans and appointments are people's
  doing, and are drawn from their traits and who they meet; see "What
  people keep" below. Nobody under 16 is named in any role but a fire's
  resident. A theft once accused a baby who shared the victim's flat, and
  `History._event` now refuses that outright.

Every subsystem draws from its own `Random`, seeded `seed × 1000 + i`, where
`i` is the subsystem's place in `history.STREAMS`. Python's tuple hash is
salted per process, so it cannot seed anything. Incidents write reports and
change nothing else: a death at work or a cleaning is drawn by the death
stream, and the incident stream only picks who is named. So a silo with
incidents switched off has exactly the same people, and a test checks it.

### Jobs and levels, after SimSilo

Version 3's departments, titles and home levels come from SimSilo's
measured workers (`design.md:688-701`), its `roles.toml` and its
`levels.toml`, by way of `simsilo.py` and the hand-written mapping in
`economy.py` (issue #138, phase 2). Versions 1 and 2 still read
`generate.DEPARTMENTS`, and `V1_FINGERPRINT`, `V1_WRITTEN_AT_60` and
`V2_FINGERPRINT` in `tests/test_silo.py` hold them where they were.

The fourteen departments keep their names. SimSilo's twelve map onto them,
and a department name is in the voices, the rooms, the committees and the
authored entries; a new one would buy no accuracy. The department weights
are SimSilo's share of its 3,786 workers:

| SimSilo | workers | share | version 3 | weight | workers, seed 18 |
|---|---:|---:|---|---:|---:|
| farms, animals | 1,007 | 26.6% | Farms | 24 | 1,451 |
| maintenance | 753 | 19.9% | Mechanical, Electrical, Water Treatment | 12 + 8 + 3.5 | 726 + 483 + 212 |
| kitchens, processing, porters | 751 | 19.8% | Cafeteria, Chemical, Supply | 7 + 2 + 12 | 424 + 121 + 725 |
| admin | 452 | 11.9% | IT, Judicial | 5 + 3 | 303 + 182 |
| education | 400 | 10.6% | Nursery | 10 | 605 |
| sanitation | 244 | 6.4% | Recycling | 6 | 363 |
| medical | 133 | 3.5% | Medical | 3.5 | 212 |
| mine | 29 | 0.8% | Mining | 3 | 182 |
| sheriff | 17 | 0.4% | Sheriff's Office | 1 | 61 |

Every department is within 0.02 points of its weight at seed 18 and seeds
1 to 4, out of 5,967 to 6,050 workers. Three rows differ from SimSilo on
purpose. Mining is 3 and not 0.8, because 0.8% of a 600-person silo is
four miners and no crew, and the mine is where the Shaft Foreman, the Mine
Depth Review Board and the rockfalls live. Version 2 had Mining at 12,
which made the deadliest trade the third largest. The 2.2 points Mining
takes come off Farms. Admin's 11.9 is IT and Judicial's 8, and the pump and
plumbing shops are Water Treatment, so maintenance's three come to 23.5.

SimSilo's 74 roles, 73 names (`baker` is in two departments), become 48
new titles, appended after version 1's, which are kept verbatim. A role a
version 1 title covers maps to it (`physician` is a Doctor, `driller` a
Drill Hand), and the mayor's, judicial and IT offices, which are
departments here, map to none: `economy.ROLE_TITLE`. Every title is an
article with a `part_of` edge, so a title is unique silo-wide. SimSilo's
`dispatcher` is a Freight Dispatcher, because the Sheriff's Office has a
Dispatcher. Its `cleaner` is a Sweeper, because a cleaning here is an
execution, and a Cleaner would share its word with the fate in BM25 and in
a player's reading.

A title is drawn by weight within its department (`TITLE_WEIGHTS_V3`), so
the shares inside one are SimSilo's too. At seed 18:

| | SimSilo | weights | seed 18 |
|---|---:|---:|---:|
| porters in Supply (Runner, Porter, Freight Dispatcher, Landing Keeper) | 245 to 250 | 50% | 47.8% |
| animal keepers in Farms | 81 to 926 | 8% | 9.9% |
| sanitation in Recycling | 244 to the recycler | 79% | 79.1% |
| kitchen hands in the Cafeteria | 305 to processing | 75% | 74.5% |

Seven departments move to SimSilo's band for their work, and seven already
sat in theirs:

| department | versions 1 and 2 | version 3 | SimSilo's band |
|---|---:|---:|---|
| Medical | 82, the Mids | **18, Up Top** | Hospital 17-19 |
| IT | 34 | **31** | IT 29-33 |
| Recycling | 108 | **100** | recycling 100-101 |
| Supply | 61 | **102** | warehouse and library 102-107 |
| Chemical | 96, the Mids | **130, Down Deep** | chem plant, Mechanical Upper 127-133 |
| Water Treatment | 118, the Mids | **136, Down Deep** | treatment train 134-140 |
| Mining | 138 | **142** | the mine adit, Deep 141-144 |
| Cafeteria 1, Sheriff's Office 3, Judicial 5, Nursery 12, Farms 70, Electrical 126, Mechanical 140 | | unchanged | |

That leaves five departments Up Top, four in the Mids and five Down Deep,
so "which section" still has three answers worth scoring. `questions.py`
reads the version from `meta`, so "which level is X's department on" is
scored against the version's own table. The authored Generator Three log
(Level 140) and the cistern pump report (Level 142) still sit where
SimSilo's generators and sumps are. Two authored entries do not move with
their departments: the solvent report has its fume hood on Level 96, and
the screen-fitting note sends screens back to Level 34. They are shared by
every version and version 1's card is built from them, so they are left
as they are; under version 3 they read as work done away from the office.

Carrying, burns and the fields now kill as SimSilo says they do, so the
dead at work are no longer only miners and machinists. Killed at work,
seed 18 with seeds 1 to 4 in brackets, and the rate over all five seeds
against the loading:

| department | before | after | per 1,000 worker-years | loading |
|---|---:|---:|---:|---:|
| Mining | 122 (102-122) | 138 (96-138) | 2.99 | 3.0 |
| Mechanical | 84 (75-93) | 91 (75-91) | 0.52 | 0.5 |
| Electrical | 68 (44-68) | 29 (29-72) | 0.51 | 0.5 |
| Chemical | 10 (10-26) | 14 (7-17) | 0.45 | 0.5 |
| Recycling | 0 | 11 (4-11) | 0.10 | 0.08 |
| Supply | 0 | 9 (8-14) | 0.07 | 0.08 |
| Cafeteria | 0 | 7 (3-7) | 0.05 | 0.04 |
| Farms | 0 | 9 (7-12) | 0.03 | 0.03 |

Electrical's 68 to 29 at seed 18 is the seed, not the change: its range
over the five seeds is 29 to 72. A Recycling injury is new too, at 0.04 a
worker-year, 3,089 of them at seed 18.

### The population holds, untuned

Living at seed 18, against a target of 10,000. Versions 1 and 2 are drawn at
10,000 people in all, so for them the target is the archive, not the living:

| year | version 1 | version 2 | version 3 |
|---:|---:|---:|---:|
| 0 | 50 | 42 | 10,000 |
| 20 | 1,100 | 1,054 | 9,959 |
| 40 | 1,858 | 1,904 | 9,962 |
| 60 | 2,718 | 2,635 | 9,982 |
| 80 | 3,290 | 3,091 | 9,978 |
| 100 | 3,405 | 3,071 | 9,967 |
| 120 | 3,505 | 3,054 | 9,966 |
| 140 | 3,620 | 3,034 | 9,988 |
| 160 | 3,651 | 3,034 | 9,983 |
| 180 | 3,753 | 3,034 | 9,991 |
| 200 | 3,494 | 3,038 | 9,976 |
| 219 | 2,720 | 3,039 | 9,982 |

From year 60 on, version 3's living stayed between 9,932 and 10,020 at
seeds 18 and 1 to 4: within 0.7% of the target, with nothing tuned. It sits
about 20 below the target on average, which is where the rule balances. A
ticket succeeds 77.6% of the time, so the births equal the deaths only when
a quarter of the gap makes up the shortfall.

The rule scales. At 20,000, seed 18, the living run from 19,941 to 20,000
over the 220 years, on 131 of the 144 levels. That was measured once and is
not a test, because it takes 17 s. Much past 20,000 the silo runs out of
floors before the Lottery runs out of tickets.

Below about 250 the rule cannot hold a silo. The cap of 1.5 × target / 80,
in whole tickets, gives fewer births than the deaths: at 100 that is one
ticket a year against 1.3 deaths. At 150, every one of seeds 1 to 10 died
out, at 200 one did, and at 250 none did. So version 3 refuses a present more
than 15% off the target, as version 2 refuses a short archive. The message
says to ask for at least 250 only when the request was small.

### Lives, against SimSilo

For everyone born in years 0 to 120, all of whom are dead by the present:

| | version 1 | version 2 | version 3 | SimSilo |
|---|---:|---:|---:|---:|
| life expectancy at birth | 71.4 | 68.0 | 78.1 (77.7-78.1) | 78 |
| modal age at an adult death | 83 | 74 | 84 (84-87) | 85 |
| alive at 65 | 74.1% | 69.4% | 85.2% (84.1-85.2%) | 85% |
| alive at 80 | 28.2% | 29.7% | 56.5% (55.3-56.5%) | 53% |
| births a year, years 60-219 | 45.4 | 44.7 | 128.2 (127.9-128.9) | about 135 |
| deaths a year, years 60-219 | 45.1 | 41.9 | 128.1 (127.9-129.0) | about 135 |

Seed 18, with the range over seeds 18 and 1 to 4 in brackets. The mode moves
between 84 and 88 from seed to seed because the curve is flat at the top.
Births and deaths run lower than SimSilo's because the same 10,000 live
longer here than e0 = 78 implies: 10,000 / 78 is 128.

SimSilo's jobs (above) moved these by less than a seed does. Before them,
the same column read 78.0 (77.7-78.0), 87 (85-88), 84.9% (84.5-84.9%),
56.0% (55.5-56.0%), 127.7 (127.7-128.9) and 127.8 (127.8-129.1). The new
fatal shares add about 40 deaths at work in 220 years to some 28,000, which
is not enough to move e0; the careers stream drawing titles by weight
reshuffles every later draw, and that is the rest.

The age pyramid at the present, at seed 18:

| age | version 1 | version 2 | version 3 |
|---|---:|---:|---:|
| 0-9 | 21 | 391 | 1,180 |
| 10-19 | 142 | 428 | 1,261 |
| 20-29 | 314 | 428 | 1,308 |
| 30-39 | 492 | 413 | 1,277 |
| 40-49 | 500 | 397 | 1,237 |
| 50-59 | 528 | 369 | 1,186 |
| 60-69 | 375 | 310 | 1,031 |
| 70-79 | 221 | 186 | 854 |
| 80-89 | 62 | 72 | 527 |
| 90-99 | 0 | 8 | 120 |
| 100 | 0 | 0 | 1 |

Version 3's is the shape a stable population has: flat to fifty, then
falling.

### Lives that still add up

Every check #125 asked for, at seed 18 with seeds 1 to 4 in brackets.
Versions 1 and 2 are as measured above:

| check | version 1 | version 2 | version 3 |
|---|---:|---:|---:|
| mother older than 45 at a birth | 40 | 0 | 0 at every seed, oldest 40 |
| father older than 55 at a birth | 44 | 0 | 0, oldest 50 |
| people with two living spouses | 34 | 0 | 0 |
| spouse records more than 15 years apart | 220 | 0 | 0, widest 10 |
| living under 16 with a job | 94 | 0 | 0 |
| died before 16 with a job | 47 | 0 | 0 |
| working Sheriffs / Judges / Doctors | 46 / 21 / 28 | 1 / 1 / 6 | 1 / 1 / 6 at every seed |
| children among the living | 3.5% | 21.6% | 19.0% (18.9-19.5%) |
| living under 4 | 0 | 129 | 397 (383-410) |
| people | 10,000 | 9,999 | 38,139 (38,064-38,154) |
| living | 2,655 | 3,002 | 9,982 (9,967-9,984) |
| generate and write | 2.9 s | 3.1 s | 27.5-30.4 s |

Generation takes 27.5 to 30.4 s, against version 2's 3.1, and the higher
figure is not clean. It was taken on a shared machine at a load average of
18 on 8 cores, when the simulation alone took 8.9 s against 7.0 to 8.0 s on
a quieter run. The write is the rest of it: the archive is 3.8 times the
people and 3.8 times the edges (543,508). SimSilo's jobs cost nothing
measurable: on one machine minutes apart, generate and write took 17.3 s
with them and 17.4 s without.

The simulation was 14 s before a profile found the founding comparing every
household against every child with a dataclass `__eq__`. Profiled again
after the kinship fix, nothing in it stands out: the yearly death draw is
2.9 s of 19.5 s under the profiler, and the path-method kinship is 0.5 s.
2.2 million person-years cost about 3 to 4 µs each.

Version 3 runs ten or eleven generations deep, where the drawn versions have
seven. `founding_father` climbs `father_is` to a founder, and
`CLIMB_LIMIT` of 8 reaches generation 7. At seed 18, then, 25,488 of the
30,406 people who are not founders reach theirs, which is 83.8%. The other
4,918, in generations 8 to 11, find none, so the hop limit shows in this
corpus again. `tests/test_silo.py` asserts both halves: every generation up
to 7 answers and every one beyond does not.

### What happened

Events at seed 18, with seeds 1 to 4 in brackets, as #134 measured them.
Since #127 thefts and disputes are no longer the storyteller's: there are
about 70 thefts and 130 disputes a year where there was one of each every
four or five years. See "What people keep".

| kind | events |
|---|---:|
| Injury | 40,394 (40,394-40,684) |
| Fatal accident | 308 (284-308) |
| Sending to clean | 91 (86-96) |
| Theft | 62 (47-65) |
| Dispute | 49 (45-57) |
| Rockfall | 41 (32-41) |
| Fire | 38 (37-40) |
| Pump failure | 25 (25-41) |
| Transfer | 6 (2-7) |

Injuries rose from 37,145 (37,080-37,516) when Recycling's carrying went in,
at 0.04 a worker-year, and Farms grew from 22 to 24. Fatal accidents rose
from 284 (256-295) with the new fatal shares (see "Jobs and levels, after
SimSilo"). The storyteller's kinds did not change; their counts moved with
the seed's draws.

Transfers are rare because a 16-year-old is hired where staff are short, so
a department seldom has a whole worker of surplus. A person lives in 2.2
flats on average.

Every event is a row in `event` (year, kind, place, cause), with its
participants in `participant` (event, person, role). Only the notable ones
become articles: everything but injuries, which are 98.5% of the log, nobody's
motive, and as articles each cost an FTS row, edges and lead sentences.
A notable event's title already carries its kind and year ("Rockfall in Year
132"), so its one edge out is `event_at`, to its place. Every participant has
a `took_part_in` edge to it, so the walk can go from a person to the pump
failure and back out to its crew. Events carry no `fact`
rows, because the `person` view is every subject with facts, and an event
there would be a person nobody bore. A retirement is a `retired` fact and a
`retired_in_year` edge.

The residence history is the `tenancy` table, half-open, with one row per
flat. `residence` keeps the last row per person, which is what `lives_at`,
`moved_in_year` and every view already mean. So the graph still carries
only the present, as the section on `lives_at` asks. These three tables are
new rather than a new shape for `residence`. `CREATE TABLE IF NOT EXISTS`
adds them to an older file, so `SCHEMA_VERSION` stays where it is. Bumping
it would move the `meta` row version 1 is pinned on.

### Does a case have a motive now?

```bash
python data/silo/generate.py --demography 3 --db silo3.db
python data/silo/cases.py --db silo3.db --seeds 100                   # the baseline
python data/silo/cases.py --db silo3.db --seeds 100 --motive-report   # the motive
```

The first made 100 cases from 100 seeds, none refused. The circle is 4.6
suspects (4 to 6), against 4.9 in version 1 and 5.3 in version 2, and the
spouse did it 12% of the time, against 7% for the same generator on the
corpus before SimSilo's jobs (5% before #135). That gap is the corpus, not
the change. The case seeds all draw from one pool of about a hundred
victims, the last year's dead, and the share of them with a living spouse
runs from 39% to 60% between corpora. Over twelve corpora of 200 cases
each, the spouse did it 11.3% of the time with SimSilo's jobs (7.0 to
17.5%) and 10.4% without, a paired difference of +0.9 ± 0.7 points, which
is not significant. Seeds 18 and 1 happen to be the two largest
differences in that set. Retirees are left out of the colleague tier, because they keep a department
and shift on the record without working them. They can still be suspects as
a spouse, a housemate or a neighbour.

The number #126 asked for is how many suspects in a circle were named in an
event with the victim, injuries included. It is **0.00 per case**: no
suspect in any case of 100 (0.01 before SimSilo's jobs, one suspect in one
case, and never the killer). The log, as it stands, does not discriminate a
motive.

The reason is who the victims are. A case kills somebody who died of
natural causes in the last year, which in a population with e0 = 78 means
somebody of 82.0 on average (77.6 before), most of them retired. 67 of the
100 victims are named in any event at all (58 before), and the latest is a
median 26 years before the death (29), mostly an injury with a witness long
since dead. The suspects are the living who were close, and their events
are their own: 2.70 of the 4.6 in a circle (2.39) are named in some event,
just not one with the victim. An event
shared with the victim needs a victim who still works, or an event kind that
lasts, such as a grudge, a debt or an inheritance. Neither was in the log
then. They are now; see "What people keep" for the same report after.

### The card

`buildcard.py` builds a version 3 card, and `buildworld.py --floors all`
builds the walkable silo. Both at seed 18, against version 1. The two cards
share one classifier, trained on version 1's questions, because the
classifier's labels are `relationpaths.PATHS` and do not change with the
corpus:

| file | version 1 | version 3, every event an article | version 3, notable events only | version 3, SimSilo's jobs |
|---|---:|---:|---:|---:|
| `SILO.bin` | 59.0 KB | 58.9 KB | 58.8 KB | 58.8 KB |
| `SILO.IDX` | 5.0 MB | 8.8 MB | 7.1 MB | 7.1 MB (+7,709 bytes) |
| `SILO.DAT` | 1.2 MB | 9.4 MB | 5.2 MB | 5.2 MB (+5,496) |
| `SILO.GRF` | 2.1 MB, 142,749 edges, 21 relations | 10.6 MB, 729,473 edges, 26 relations | 7.9 MB, 541,587 edges, 24 relations | 7.9 MB (+27,977), 543,508 edges, 24 relations |
| `SILO.NAM` | 0.2 MB, 23,302 names | 1.1 MB, 121,376 names | 0.8 MB, 84,039 names | 0.8 MB (+3,276), 84,403 names |
| articles scored in SRAM | 13,302 of 502,016 | 83,302 | 46,030 | 46,264 |
| `buildworld --floors all` | 358,956 bytes, 187 rooms, 2,088 doors | 862,772 bytes, 223 rooms | 864,938 bytes, 223 rooms, 4,680 doors | 862,513 bytes, 223 rooms, 4,680 doors |

Only the version 1 column is re-measured since dwelling leads stopped being
stored (#169): a dwelling's lead is its title and a floor-to-section lookup,
so `SILO.DAT` keeps one marker byte for it and the device writes the sentence
(`libcompose.py`, `buildwikibin._emit_compose`). Version 1's `SILO.DAT` went
from 1,236,596 to 1,162,204 bytes, `SILO.IDX` is the same 4,992,888 because it
still indexes the sentence, and the binary grew 390 bytes. The other columns
are as they were written.

The second column is the first draft, which made an article of every
injury. With only the 574 notable events as articles, the event log is 3,238
edges: 2,664 `took_part_in` and 574 `event_at`. At the 14.6 bytes an edge
both cards pack at, that is about 47 KB of `SILO.GRF`, against 2.4 MB
before. Retirements are 25,469 edges more. What is left of the growth is
people: 38,009 of them against 10,000.

The last column is this version as it now stands, built with the same
classifier as the one before it so the two differ only in the corpus:
44,459 bytes more in all. The 48 new titles are 48 articles and 48
`part_of` edges, about 9 KB at 167 bytes an article and 14.6 an edge. The
rest is a slightly larger archive at this seed, 38,139 people rather than
38,009, and 620 notable events rather than 574: 2,699 `took_part_in` and
620 `event_at` edges.

The world still fits its one-byte room ids, with 32 to spare against
version 1's 68, because 65 floors are opened against 29. Seven departments
are on other landings and the room count is unchanged. Before SimSilo's
jobs it placed 6 things rather than 10. That was not the history's doing:
`items.py` builds its puzzle on the first cleaning by name, and at this
seed that person never married, so the seven things that need a spouse
were dropped, as `items.seed` reports. Now the first cleaning is somebody
else, and all 10 are placed, 7 of them naming something on the card. The
world is 2,499 bytes smaller all the same, against 865,012 for the code
before SimSilo's jobs (864,938 when the column before was measured; #135
added 74). A world is mostly names beside doors: the living's names are
1,904 bytes shorter at this seed, and the department rooms, which now list
SimSilo's titles, are 570 bytes longer. No new relation is in
`relationpaths.PATHS`, so the classifier cannot yet be asked about an
event. The card carries the edges, and the walk reaches them through
`LOOKUP` and the record listing.

What it is not:

- **No separation.** SimSilo has separation at about 2.6% a year. `spouse_of`
  and the `spouse` fact have no end year, and `membership` is keyed by
  person and cohort, so the end of a marriage cannot be written. A divorcee
  who remarried would read as two living spouses. Deferred until a marriage
  has an end in the schema.
- **No crew history.** `crew_is` and the crew `membership` row are the
  present crew, with the year it was joined. A transfer is an event, but the
  crew somebody left is not a row.
- **A birth does not move a family.** A flat has no size, so a bigger
  allocation would mean nothing. The newborn moves in with the mother.
- **No planting.** `--plant` with `--demography 3` is refused. `plant._purge`
  moves deaths earlier, which would leave a participant named in an event
  after their death, or a tenancy that outlives its tenant: contradictions
  nobody planted and the key would not list. Making it history-aware means
  moving or dropping those events and tenancies with the death.

## What people keep

```bash
python data/silo/generate.py --demography 3 --db silo3.db
python data/silo/cases.py --db silo3.db --seeds 100 --motive-report
```

Version 3's event log said what happened to whom, and a case could find no
motive in it: 0.01 suspects a case had shared an event with the victim. A
Christie plot runs on what people keep, such as the debt, the grudge and the
inheritance. So `motives.py` gives version 3's people those things, formed
only between people who actually meet: a crew, a household, the flats on
either side and across the corridor, and a committee. Parameters are after
SimSilo (MIT, Copyright (c) 2026 Michael Burns and SimSilo contributors),
adapted to a yearly tick.

- **Traits.** Thrift, temper, piety and curiosity. A founder draws each
  from N(0.5, 0.15), and a child gets the mean of its parents plus
  N(0, 0.08), clipped to [0.05, 0.95], as SimSilo's `Genome::inherit` does.
  Child and mid-parent correlate at 0.70 to 0.73, trait by trait, in the
  600-person test corpus. They are drawn on
  a stream of their own, so switching the incidents off moves none of them,
  and they are written to the `trait` table as levels of 0 to 3. They
  decide who does what. Temper drives disputes, and want of thrift drives
  borrowing. The two together drive theft, and thrift drives repayment.
  Piety and curiosity decide whether an heir hands in a forbidden thing.
- **Theft.** SimSilo's rate is 0.005 a week at full discontent, times
  discontent squared, for adults whose mood is below 0.3, and half of
  thefts are caught. We have no mood, so discontent is the mean of temper
  and the want of thrift, plus 0.15 times the grudges the person already
  holds, counted up to 1. A thief robs somebody they meet, three times as often somebody
  holding a thing, and takes the thing half the time. If caught, the victim
  holds a grudge of 0.6 against the thief, and the thief holds one of 0.3
  (SimSilo's weight for the cells) against whoever reported them. If not
  caught, the report names only the victim, and the thing passes to the
  thief.
- **Disputes and loans.** A dispute happens at 1.5% a year at the mean
  temper, scaled by (temper / 0.5)², with somebody met, weighted toward the
  hot-tempered. Each party holds a grudge of 0.5. A ration loan happens at
  2% a year at the mean thrift, scaled by ((1 − thrift) / 0.5)², from
  somebody met, weighted toward the thrifty. It is repaid each year at
  0.15 + 0.5 × thrift, or it ends with a death.
- **Passed over.** When a capped title is filled, the eldest of the others
  in the pool was next in line. They hold a grudge of 0.4 against the
  appointee, from an `Appointment` event naming both.
- **Cleanings.** The report of a sending now names the adult kin and
  whoever last reported the cleaned for a theft. The kin hold a grudge of
  1.0, SimSilo's weight, against that accuser, or against the Sheriff when
  there is none. Cleanings are still drawn by the death stream, and the
  third caught theft is not one. An incident that killed people would move
  the Lottery.
- **Fading.** SimSilo fades a grudge at 2% a week, two thirds of it a year,
  so a motive would be gone before a case could find it. Ours halve every
  ten years. A pair's grudge is live while its summed strength is at least
  0.25: 20 years for a cleaning, 10 for a quarrel, 2.6 for the cells. A
  debt is live while it is outstanding.
- **Things.** A canon of 294 things per 10,000 is dealt to the founders: 100
  watches, 60 books and 40 relics from before (the Pact forbids those two),
  80 ration cards in somebody else's name, and 14 store keys. At a death a
  thing goes to the living spouse, then the eldest living child, and
  otherwise to the store, which issues it again the next year. A forbidden
  thing nobody inherits is found by somebody the dead knew. An heir or a
  finder keeps a forbidden thing at 0.8 × (curiosity + 1 − piety), and
  otherwise hands it in to be destroyed. An heir keeps drawing on a ration
  card at 1 − piety. Every holding is a row in `possession`, half-open, with
  how it came: founding, inherited, found, issued or stolen. They do not
  wear out, which SimSilo's heirlooms do.
- **Secrets.** A thing held against a record that says otherwise. That is
  `plant.py`'s shape, but lived rather than planted. The `secret` table has
  three kinds. One is a thief holding what the theft report says was never
  recovered. One is a book or relic the Judicial register says was handed
  in and destroyed. One is a dead spouse's or parent's ration card the
  Supply ledger says was drawn on last year. Each row is the fact and the record, in
  words. No case reads them yet.

The tables are `trait`, `item`, `possession`, `grudge` (holder, target,
year, cause event, weight), `debt` (debtor, creditor, year, cause event,
settled, how) and `secret`. The card carries three new relations, for the
live ones only. `bears_grudge_against` and `owes` go from a living holder to
a target who is alive or died in the last five years, and `owns` goes from
a living holder to a thing. Each has a lead sentence citing its event ("She
bears a grudge against X, from the Dispute in Year 214"), the latest event
behind the pair's grudges. A theft, dispute, loan or appointment becomes an
article only when something cites it, as an injury never does: a live edge,
or a case's Judicial file. For the second, every pair of one of the last
year's natural deaths and somebody alive, with any grudge or debt between
them ever, has its latest event made an article (`Ledger._citable`), by the
same rule `cases._motives` picks it with. Every thing is an article.

Since this went in, version 3's incident stream draws differently. Thefts
and disputes left the storyteller's `STORY`, and `STORY_RATE` went from 1.0
to 0.5 to keep rockfalls, fires and pump failures at the same rate, so the
injuries and rockfalls of a given seed are not the ones #134 measured.
Nobody is born, dies, marries, works or moves differently.

At seed 18, with seeds 1 to 4 in brackets:

| | |
|---|---:|
| thefts | 15,214 (14,099-16,149) |
| disputes | 28,473 (26,891-27,901) |
| ration loans | 37,093 (36,344-37,163) |
| appointments with somebody passed over | 230 (219-227) |
| grudges ever held | 72,579 |
| live `bears_grudge_against` edges | 2,910 (2,736-2,842) |
| live `owes` edges | 440 (392-448) |
| things held by the living (`owns`) | 210 of 294 (205-210) |
| secrets still kept | 56: 23 stolen, 16 kept, 17 drawn (50-62) |
| events made articles by a live edge or a case's file | 2,372 (2,188-2,284) |

Measured on main after #142 and #147, which changed version 3's careers and
so everybody's history after them.

### Does a case have a motive now?

Motive narrows the circle and the alibis decide it. Nothing a player can
see about motive may single out the killer. With a ledger in the corpus:

- **A motive** is any grudge or debt ever held between the victim and a
  suspect, either way round, faded and repaid included, read from the
  `grudge` and `debt` tables rather than the live edges.
- **A case needs two motive-holders** in the circle, and somebody without
  one. Victims are this year's natural deaths in the seed's shuffled order,
  unweighted; one whose circle does not qualify is passed over. Within each
  tier of the circle, motive-holders come first.
- **The killer** is drawn uniformly from the motive-holders, not weighted
  toward a live grudge. Each of them has to be able to be the killer:
  housed, and alone behind their own door (#135). A circle where a
  motive-holder shares a door is passed over. Naming such a person made a
  tell. They were never the killer, and only 2 of 24 held a live grudge
  against 53 of 225 of the rest. So in the file the live holders were the
  likelier killers: 32 cases against 24.3 by chance.
- **The Judicial file names every motive-holder**, sorted by name, each in
  the same words with the latest event between the two. At seed 0 it names
  three: "Bryan U. Francis, named with the deceased in the Dispute in Year
  204 (37), over water rations", the same for Heather X. Medina with a
  dispute of Year 181, and for James F. Mcdowell, the killer, with one of
  Year 199. It gives no strength, says nothing of who held what, and does
  not say whether the grudge is live. Every event it cites is an article,
  so `LOOKUP` reaches it.
- **The proof is unchanged.** Every innocent still has an alibi, and
  `survivors` reads them as before.

Version 1 has no ledger, so it makes the cases it made. The sheets and clues
of seeds 0 to 29 on the version 1 database hash the same as main's, and
`case7` is unmoved.

The first design read only the live edges, and the review measured what
that cost, on the corpus before #142. In 72 of 100 cases the file named
exactly one person, and it was always the killer. Only 26 of the 131 deaths
could be a victim, which gave 22 different victims, one of them 12 times.
Requiring two live holders would have left four victims.

Over 100 seeds at seed 18 and 10,000, main and now:

| | main | now |
|---|---:|---:|
| cases made / refused | 100 / 0 | 100 / 0 |
| circle | 4.6 (4 to 6) | 4.8 (4 to 6) |
| the spouse did it | 12% | 10% |
| motive-holders in the circle | everybody | 2.46: 2 in 62 cases, 3 in 30, 4 in 8 |
| the file names exactly two | - | 62 |
| the file names exactly one, the killer | - | 0 |
| live holders in the circle | 0 | 0.57 |
| the killer is a live holder | - | 30, against 25.5 by chance |
| the killer is the only live holder | - | 18 of the 31 with one, against 14.0 by chance |
| suspects named in an event with the victim | 0.00 | 2.46 |
| victims named in any event | 67 | 100 |
| the victim's latest event, before the death | median 26 years | median 8 |
| victims' mean age | 82.0 | 80.0 |
| different victims | 65 | 43 |

A door says a live grudge aloud ("I have not forgiven them"), so the live
holders are the tell to measure. If the killer were likelier to be live,
the door would give them away. Nothing in the draw makes them likelier:
the killer is uniform over the very names the file gives. Over these 100
seeds the killer was a live holder in 30 cases where a uniform draw
expects 25.5, about one standard deviation over. Over 400 seeds it was 79
against 74.3, under two thirds of one, so nothing is fixed for it. Victims are 43
different against main's 65, because a death needs two motive-holders, all
of them able to be the killer, in reach.

### What it costs

The card at seed 18, built as #134's was, with the same classifier, on
main and on this branch:

| | main | with #127 | |
|---|---:|---:|---:|
| `SILO.IDX` | 7,142,079 | 7,308,205 | +166,126 |
| `SILO.DAT` | 5,213,765 | 5,889,435 | +675,670 |
| `SILO.GRF` | 7,916,245 | 8,073,207 | +156,962 |
| `SILO.NAM` | 759,637 | 782,713 | +23,076 |
| edges | 543,508 over 24 relations | 554,167 over 27 | +10,659 |
| articles | 46,264 | 48,828 | +2,564 |
| `buildworld --floors all` | 865,975 bytes | 865,975 bytes | 0 |
| `generate.py --demography 3` | 16.8 s, 16.8 s | 23.1 s, 23.8 s | +6.6 s |

The motive edges themselves are 3,560: 2,910 grudges, 440 debts and 210
things. The rest of the new edges, 7,099, are `took_part_in` and
`event_at` for the events they and the case files cite. Per living person,
that is 16 bytes of graph and 68 of text. The generation times were taken
back to back, alternating, on one machine. The first draft
named the Sheriff in every caught theft, and the Sheriff's lead came to
17,686 bytes. The device reads 2,048 packed. A test now holds every lead
under 2,048.

The doors speak the new edges too. `libtestimony.PATHS` has four more, one
hop each: "I have not forgiven them", "We owe them", "They have something
against us" and "They owe us". They are tried after family and before the
flat next door, because a witness who says "next door" when they mean "I
have not forgiven them" hides the one thing worth asking. A card without the
relations leaves them out, so version 1's cards are unchanged.

Over the same 100 cases, `libtestimony.testify` run on the card's edges says
this when a suspect's door is asked about the victim:

| | the 246 with a motive | the 229 without |
|---|---:|---:|
| "I have not forgiven them" | 34 | 0 |
| "We owe them" | 2 | 0 |
| "We are married" | 27 | 33 |
| "Somebody from my department" | 88 | 120 |
| committee, class | 3 | 12 |
| "Not a name I know" | 92 | 64 |

So 36 of the 246 motive-holders say something at the door that the file
does not: their grudge is live. See the table above for whether that
points at the killer. The live ones under-count, because a forward
hop lands on the first edge only. That is the device's rule
(`libtestimony.Path`), so a door says a grudge only when the victim is the
first person its household holds one against.

What it is not:

- **Traits do not choose the voice.** A door's register is its
  department's, which the device reads from `works_in`. A register by temper
  needs a trait on the card and a new branch on the device. Deferred.
- **Secrets are data.** Nothing in a case reads the `secret` table, and the
  Voice's seals (#102) do not choose among them yet.
- **No wear, and no third offence.** Things do not wear out. A third caught
  theft is not a cleaning, for the reason above.
- **A victim with fewer than two motives in the circle is skipped, not
  given them.** A year with no such death would be refused, with the reason.
  At 10,000 none of 100 seeds is.

## The plant

```bash
python data/silo/generate.py --demography 3 --db silo3.db
sqlite3 silo3.db "SELECT * FROM requisition"
```

A pump failure used to have its cause drawn from a hat: a seal, a bearing,
or silt. SimSilo has the numbers to give it a cause a player can trace: its
plant wears, its shops make the spare parts the plant is mended with, and a
repair goes only as far as the scarcest part allows. `upkeep.py` runs that
plant a year at a time (issue #138, phase 3), on SimSilo's `assets.toml`,
`parts.toml` and the condition rule in its `assets.rs` (MIT, Copyright (c)
2026 Michael Burns and SimSilo contributors), by way of `simsilo.py` and
`economy.UNITS`.

- **The units.** 86 of them, from 24 of SimSilo's asset classes. They are
  Generators One to Three, the Backup Generator, Sump Pumps 1 to 12, Lift
  Pumps 1 to 20, Chillers 1 to 10, Air Handlers 1 to 20, two Treatment
  Trains, two Digesters, the five shops and eleven single units, from the
  Fish Tanks to the Mine Works. SimSilo's one 275 MW generator is three sets
  here, each with a third of its hours and parts, so the authored log of
  Generator Three stays true. That log also says Generator One was taken
  down in year 206, so from then on it wears, uses and fails nothing
  (`economy.OUT_OF_SERVICE`). Each unit is kept by a department, and sits on
  that department's home level when the level is inside SimSilo's band for
  the unit, and otherwise on the band's first level. The generators share
  Mechanical's Level 140, and the sump pumps start the Deep at 141. Nine
  classes are left out. Grow lights, hydroponics, structure and domestic
  fittings are per square metre or per person, with no unit to name, and
  no department here keeps a composter, the mushroom house, the UV lamps,
  the freeze dryer or the cryobank. SimSilo's still is the Distillery, since
  "still" is an adverb in every question, and its servers are the Server
  Room, one letter from the Cafeteria's Server.
- **The parts.** The 21 counted parts the units' bills name, from Bolts and
  Nuts to Circuit Boards. Each is made by one of four shops.
- **A year.** First, a department's hours against its units' upkeep, scaled
  from SimSilo's 10,000 to the target. At 2,086 hours a worker-year a
  department that has any staff at all is fully staffed. Then each part:
  the shop makes up to the year's use plus a 90-day stock, and no more than
  1.25 times the year's use times (0.5 + 0.5 × the shop's condition). The
  store meets what it can of the year's use. Then each unit's condition
  moves by `wear × (2 × effort − 1)`, where effort is the staffing, times
  the share of its scarcest part the store met, times (0.5 + 0.5 × the
  condition of the shop that mends it). That is SimSilo's rule, taken per
  year: a unit holds on half of everything and loses ground below that.
- **Knocks.** Each shop loses half its condition with a 2% chance a year: a
  fire, a cracked bed or a seized grinder, reported as a `Shop accident`.
  This is ours, not SimSilo's, as the cleaning is. It is the one constant
  here that can make a shortage, and it was set before anything was
  measured and not moved after.
- **Failures.** A unit fails with a yearly chance of its share of the
  plant's upkeep hours × (1 + 4 × (1 − condition)). In good order that is
  SimSilo's storyteller rate of one incident a year (`incidents_per_year`),
  spread over the plant by hours. The cause is the part on the unit's bill
  the store was shortest of, "Sump Pump 7, for want of leather cup seals",
  when any was short. Otherwise it is a worn part, drawn by what the bill
  costs the shop in hours, so a generator trips on its relays more often
  than on its bolts. The report names up to three of the crew that keeps the
  unit: the crew at the unit's place among its department's units, counted
  round the department's crews in name order. Pump failures keep their old
  kind. The others are `Generator trip`, `Chiller failure`, `Air handler
  failure`, `Treatment failure` and `Breakdown`. The storyteller no longer
  writes pump failures, and its rate falls from 0.5 to a third so rockfalls
  and fires stay as common as they were.
- **Requisitions.** A failure for want of a part is a row in `requisition`:
  the unit, the part, how many, the crew member who asked, and the
  Quartermaster in office, who decides. It is refused when the store held
  less than one of the part at the start of the year, and the report then
  names the Quartermaster as `refused`. Otherwise it is filled late.

Every "for want of" has a `part_ledger` row in its year with less used than
was needed, and a requisition citing the same report. Every refusal is by
the Quartermaster of that year, against a store that was empty. Tests hold
all of these, on a silo knocked twice as often so that there is something to
hold. The plant draws on a stream of its own (`plant`) and reads the staff,
the crews and the Quartermaster without changing them, so switching it off
changes no birth, and a test checks that too.

The card gets each unit and part as an article. Their edges are
`located_in` a level, `kept_by` a department, `maintains` from the crew
that keeps it now, and `made_in` a department for a part. Each plant report
has a `concerned` edge to its unit, and a `short_of` edge to the part when
one was short. Those are five new relations. The tables are `asset`,
`part`, `asset_ledger` (a condition a unit-year), `part_ledger` (demand,
made, used and stock a part-year) and `requisition`.

### Calm, as SimSilo is

With no knocks the plant is SimSilo's baseline: every part ends every year
at 90 days of use, every unit stays at 1.0, and nothing is ever short
(`design.md:966-969`, which says 80 to 90 days). A test holds it over four
seeds. What the shops make in a calm year, against what SimSilo's whole
baseline makes:

| part | SimSilo | here | scale |
|---|---:|---:|---:|
| Ball Bearings | 70 | 68 | 0.97 |
| Electric Motors | 27 | 26 | 0.96 |
| Bolts and Nuts | 40,000 | 2,970 | 0.074 |
| Pipe Fittings | 12,000 | 390 | 0.033 |
| Circuit Boards | 4,500 | 46 | 0.010 |

Bearings and motors go into the units named here, so the two agree. Bolts,
fittings and boards go mostly into the grow lights, the hydroponics, the
structure and the homes, which are left out.

### Failures by class

Over 219 years at seed 18, with seeds 1 to 4 in brackets, against what a
plant in good order expects from its share of the hours:

| class | expected a year | expected | seed 18 |
|---|---:|---:|---:|
| generators (three) | 0.152 | 33 | 22 (30-42) |
| sewage digesters | 0.091 | 20 | 22 (15-21) |
| chillers | 0.091 | 20 | 17 (16-28) |
| treatment trains | 0.073 | 16 | 26 (16-23) |
| sump pumps | 0.066 | 14 | 16 (7-18) |
| fish tanks | 0.061 | 13 | 21 (8-21) |
| Machine Shop | 0.061 | 13 | 17 (13-22) |
| mine works | 0.049 | 11 | 17 (8-10) |
| air handlers | 0.049 | 11 | 12 (5-14) |
| lift pumps | 0.049 | 11 | 7 (9-12) |
| recycler | 0.037 | 8 | 9 (4-12) |
| chem plant | 0.037 | 8 | 5 (6-12) |
| Electronics Lab | 0.024 | 5 | 8 (2-7) |
| the other eleven | 0.159 | 35 | 43 |
| all | 1.000 | 219 | 242 (204-263) |

SimSilo has no discrete failures to set these against. Its plant only loses
condition, and `docs/evidence.md` measures no failure by asset. The one
figure it has is the storyteller's, one incident a year at full calm across
its five kinds, of which a pump outage is one. A plant in good order fails
here at that rate. The excess, 242 at seed 18 and 263 at seed 1, is units
mended by a knocked shop, or short of a part.

### Shortages, and the knocks behind them

| | seed 18 | seed 1 | seed 2 | seed 3 | seed 4 |
|---|---:|---:|---:|---:|---:|
| knocks | 21 | 28 | 20 | 20 | 17 |
| years any part was short | 8 | 24 | 8 | 25 | 0 |
| failures | 242 | 263 | 225 | 210 | 204 |
| of them for want of a part | 5 (2.1%) | 32 (12%) | 11 (4.9%) | 15 (7.1%) | 0 |
| requisitions refused | 5 | 31 | 9 | 12 | 0 |
| requisitions filled late | 0 | 1 | 2 | 3 | 0 |

One knock never ran a store dry. A shop at half its condition still makes
0.94 of a year's use and is mended back in five to ten years, so the
90-day stock covers the gap. The runs of short years in these five seeds
came after two or three knocks to the same shop within a few years: the
store ran out one to three years after the last knock. The longest any one
part stayed short is 17 years (seed 1), then 9 (seed 3) and 8 (seeds 18
and 2); at 300 people over seeds 1 to 4 it is 6, and a test holds it to 8.

An earlier version of this rule had a trap in it, and this measurement
caught it. A shop mends itself, and the Machine Shop also makes the bolts
that mend it. At condition 0 its tools are worth 0.5, so it makes only
1.25 x 0.5 = 0.625 of a year's bolts, its effort stays under the half it
needs to climb, and it sat at 0 for good: at seed 3 for forty years, and
at 300 people with a knock rate of 0.04 it was 621 of 740 failures short.
SimSilo's 0.2 floor on condition (`materials.hand_work`) does not cure
that (tools of 0.6). The Machine Shop's tools are therefore floored at
1.05 / `CAPACITY` = 0.84, which lets it make a full year of bolts with 5%
to spare; with it the same silo has 21 of 297 failures short. The result
changed at seeds 1 and 3 only (failures 292 to 263 and 229 to 210, for
want of a part 84 to 32 and 24 to 15); seeds 18, 2 and 4 are identical,
because their Machine Shop was never knocked to nothing. The knock rate
was not tuned for these runs, and is not tuned away from them either.

### What happened, with the plant

Events at seed 18, with seeds 1 to 4 in brackets, on main and on this
branch. The people are the same at all five seeds, by the fingerprint of
every simulated field, so "Lives, against SimSilo", the age pyramid and
"Lives that still add up" do not move. Thefts, disputes, loans and
appointments are drawn on the motives stream and do not move either.

| kind | main | with the plant |
|---|---:|---:|
| Injury | 40,451 (40,330-40,830) | 40,424 (40,338-40,833) |
| Fatal accident | 308 (284-302) | 308 (284-302) |
| Sending to clean | 91 (86-96) | 91 (86-96) |
| Rockfall | 50 (31-41) | 49 (32-50) |
| Fire | 41 (28-35) | 27 (33-45) |
| Pump failure | 26 (27-39) | 23 (17-28) |
| Generator trip | - | 25 (31-45) |
| Chiller failure | - | 17 (16-28) |
| Air handler failure | - | 12 (5-14) |
| Treatment failure | - | 48 (31-43) |
| Breakdown | - | 117 (76-116) |
| Shop accident | - | 21 (17-28) |
| Transfer | 6 (2-7) | 6 (2-7) |

Injuries, rockfalls and fires move only because the incident stream no
longer draws pump failures, so every later draw on it is a different one.
Rockfalls and fires together come at a third a year either way, 73 in 219
years; they were 91 at seed 18 on main and are 76 now.

### Does a case have a motive now? Again

`cases.py --seeds 100`, with and without `--motive-report`, at seed 18 and
10,000:

| | main | with the plant |
|---|---:|---:|
| cases made / refused | 100 / 0 | 100 / 0 |
| circle | 4.8 (4 to 6) | 4.8 (4 to 6) |
| the spouse did it | 10% | 10% |
| motive-holders in the circle | 2.46 | 2.46 |
| the killer is a live holder | 30, against 25.5 by chance | 30, against 25.5 |
| suspects named in an event with the victim | 2.46 | 2.47 |
| suspects named in any event | 4.48 | 4.44 |
| the victim's latest event, before the death | median 8 years | median 9 |
| different victims | 43 | 43 |

The cases are the same cases. A case is drawn from the grudges and debts,
and the plant makes neither. A plant report shares a victim with a suspect
when both were on the crew named, or the victim was the Quartermaster who
refused. That happened once in 100 cases: 2.46 suspects a case to 2.47.
Victims are 80 on average and mostly retired, and only the working are on a
crew. A refused requisition becomes a motive only when phase 7 makes it a
grudge.

### What it costs

The card at seed 18, built with the same classifier as #127's, on main and
on this branch:

| | main | with the plant | |
|---|---:|---:|---:|
| `SILO.bin` | 60,248 | 60,310 | +62 |
| `SILO.IDX` | 7,308,205 | 7,323,626 | +15,421 |
| `SILO.DAT` | 5,889,435 | 5,948,609 | +59,174 |
| `SILO.GRF` | 8,073,207 | 8,091,094 | +17,887 |
| `SILO.NAM` | 782,713 | 785,674 | +2,961 |
| edges | 554,167 over 27 relations | 555,369 over 32 | +1,202 |
| articles | 48,828 | 49,157 | +329 |
| `buildworld --floors all` | 868,488 bytes | 868,488 bytes, the same file | 0 |
| `generate.py --demography 3` | 25.3 s, 23.7 s | 24.6 s, 24.1 s | none measurable |

That is 95,443 bytes in all, against the plan's estimate of 66 KB. The
plan counted 220 failures and took off 38 storyteller pump failures. At
seed 18 there are 263 plant reports, 242 failures and 21 knocks, and they
replace 26 storyteller pump failures and 15 rockfalls and fires the new
draws did not make. With the 86 units and 21 parts, that is 329 more
articles at 236 bytes apiece. A plant report's lead names its unit, the part
and up to four people, so it runs longer than the 167 bytes the plan
assumed. The edges are 14.9 bytes each. The generation times were taken
back to back, alternating, on one machine; the plant's yearly ledger is
0.07 s of a 17.4 s simulation.

What it is not:

- **A refusal is not a grudge yet.** The requisition table names who asked
  and who refused, but nobody holds anything against the Quartermaster.
  That is phase 7.
- **The doors do not speak of it.** No `libtestimony` path walks
  `maintains`, `kept_by` or `concerned`, so a door cannot say "my crew keeps
  that one". That is phase 5.
- **No hand work.** See the forty-year run above.
- **Hours do not bind.** In every year of every seed measured here, each
  department had more than the hours its units' upkeep asks, so a
  short-handed crew is never the cause of a failure. The rule is there for
  a department that empties.
- **Materials are not a ledger.** A shop never runs short of steel or
  copper; SimSilo's steady state is flat over 220 years
  (`design.md:583-591`). The plan had circuit boards unmakeable. They are
  made here, as SimSilo's baseline makes 4,500 a year, because a founding
  store of one year's use, 46 boards, that is never refilled would leave
  every server, generator and the Electronics Lab short from year two.

## Reproducing it

The database is not in git — 42 MB of derived data that three seconds rebuilds
exactly. What is committed is the generator, and `--seed` is the whole
provenance:

```bash
python data/silo/generate.py --seed 18 --people 10000   # the default
python data/silo/generate.py --seed 7  --people 2000    # same shape, smaller
```

Generation sizes scale with `--people`, so a small corpus is the same shape as
the full one rather than a prefix of it — a prefix would be all founders and
would answer no kinship question at all.

The card is seven files in this directory, in the order they run:

| | |
|---|---|
| `schema.py` | the database — tables, views, and what is not a table |
| `generate.py` | the simulation, and the writer |
| `history.py` | `--demography 3`, a silo lived a year at a time |
| `economy.py` | version 3's titles, their weights, its home levels and its plant, mapped from SimSilo |
| `motives.py` | what its people keep: traits, things, grudges, debts and secrets |
| `upkeep.py` | its plant, a year at a time: wear, parts, shops, failures and requisitions |
| `authored.py` | written entries, into the same tables — optional, and re-run after `generate.py` |
| `questions.py` | what a graph walk can reach, against ground truth |
| `relationpaths.py` | templated questions, labelled with the path they mean |
| `plant.py` | contradictions to find, and the key that says which |
| `buildcard.py` | classifier and card — the one place that knows the order |
| `../../libnames.py` | the name index the card is looked up by, and its reference reader |
| `benchcard.py` | the emulator, and what a hop costs |

`sweep.py` is beside them but not part of a build: it makes its own corpora, at
several sizes, to measure what changes between them.

`authored/` holds the entries themselves, one document per `.txt` file with its
title on the first line. They are the only prose in this corpus a person wrote,
and they are in git because nothing regenerates them.

`tests/test_silo.py` builds a 600-person corpus and checks that it is coherent
(nobody is their own ancestor, no parent died before their child was born,
nothing is dated after the present year) and that the three readings of it
agree — the graph edges, the SQL views, and the fact tables. It runs every
check against all three `--demography` versions. It skips itself if Faker is not
installed, so nothing else in the repository needs Faker. CI installs the
pinned Faker through `requirements-dev.txt`. Until version 2 went in, it did
not, and CI had never run these tests.
