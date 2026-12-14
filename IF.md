# A world, rather than an oracle

```bash
python buildif.py -o SILO.bin
```

Six rooms down the stair of Silo 18, four things to carry between them, and a
turn loop. It is small on purpose: the question issue #62 asks is whether the
machine can *hold* an Interactive Fiction and what a turn costs, and neither
needs three hundred rooms to answer.

```
Level 1 Landing
The top of the stair. A sealed hatch above you has not been opened in living
memory, and the light through the screen is the colour of dust.

> down
The Cafeteria
Long tables, and the great screen along the far wall showing the hills
outside. Nobody sits at the tables nearest it.
You can see ledger.

> x ledger
A ration ledger from year 188. The back of it has been drawn on.

> take ledger
Taken.
```

## A turn reads nothing

That is the whole reason this is a separate program from the search card.

| | a question | a move | asking a person |
|---|---:|---:|---:|
| card bytes | ~4,600 | **0** | **0** |
| instructions | ~470,000 | ~4,700 | ~7,000 |

The oracle's figures are fine for a question and hopeless for a step. A player
takes a step every few seconds and most steps are `DOWN`, so a move has to be
free, and the only way it is free is if nothing about it touches the card.

So the world is tables in the image and a small mutable overlay in RAM. Nothing
is read, because there is nothing to read: it is all already there.

**Talking is in the same column as walking, and that was the design
constraint.** A game about asking questions in which asking a person cost what
asking the archive costs would be a game nobody talked in - so a person is a
table in the image and answers for nothing, and the card is reserved for the
one thing that is supposed to feel expensive.

The parser grew a third word slot and a noise-word table, so every command now
pays a table scan per word that it did not before. Measured on the same world
either side of the change, a move went from **4,603 instructions to 4,746** —
143 instructions, about 3%, to buy `ASK MARNES ABOUT ALLISON` and `TAKE THE
LEDGER`. It was worth checking rather than assuming; a scan per word per turn
sounds like it should cost more than that, and the reason it does not is that
the noise table has seven entries and most commands are two words.

## The parser is a word table, and that was measured

`examples/parser/` scores both approaches on the same commands:

```
           encoder   char acc    train     eval
    flat (current)     99.3%    97.9%    85.9%
  8 position bands    100.0%   100.0%    98.4%
        word table         -   100.0%   100.0%
```

Accuracy is not what decides it. Asked about a word neither was given, both
models answer with a confident `OK` or `NO` and the table declines:

```
> xyzzy
I do not know the word 'XYZZY'.

> take zorkmid
I do not know the word 'ZORKMID'.
```

A player types a noun the author never wrote about every few turns. Naming it
back is the only useful reply, and a bare argmax cannot produce it — the same
gap `data/silo/` closed by [teaching a refuse class](data/silo/README.md).

### What a thing may be called

`SPLIT` takes two words and stops copying either at twelve characters, so a
thing named `ration book` or `identification` is one the parser can never
resolve. Nothing said so, and the failure was quiet twice over — the build
succeeded, and `DESCRIBE` then listed the thing in the room every turn:

```
> take identification
I do not know the word 'IDENTIFICATI'.
```

The truncation in that reply is the only evidence on screen that the *world*
was built wrong rather than the player spelling it wrong. `World.check()` now
refuses both, and `libworld.MAX_WORD_LEN` is where the limit lives because it
bounds what an author may write as much as what the parser may read.

That limit now covers a person's name and a topic's words too, for the same
reason and with the same message: both are looked up in the same `LOOKUP` over
the same twelve-character slots.

### Three words, and a table of the ones that mean nothing

`ASK MARNES ABOUT ALLISON` is four words and the shortest natural phrasing of
the only command that names two things. So the splitter fills three slots and
drops the noise between them — `ABOUT`, `THE`, `A`, `AN`, `TO`, `AT`, `FOR` —
by looking each word up in a table and writing over it if it hits.

Dropping them in the splitter rather than in `DO_ASK` is what keeps the count
at three. Every natural wording puts a preposition between the person and the
topic, so either the splitter loses it or every slot in the program widens by
one to carry a word only one command ever uses. It pays for itself elsewhere
too: `TAKE THE LEDGER` now works, and did not before.

The model is not wrong there in a way more training would fix. It is being
asked a question with no answer and returning its best guess, because that is
the only thing it can do.

## What is mutable, which is what a save file is

| | |
|---|---|
| `rooms` | name, description, six exits — 12 bytes, in the image |
| `things` | name, description, where it starts, portable — 8 bytes, in the image |
| a thing's name | **one word, at most `MAX_WORD_LEN`** — the parser's limit, not a style rule |
| `SUBJECTS` | one pointer a thing, to the line `CONSULT` types at the archive — in the image |
| `people` | description, default line, where they start — 7 bytes, in the image |
| `lines` | person, topic, gate, flag to set, text — 7 bytes, in the image |
| `HERE` | the room the player is in — **1 byte, in RAM** |
| `WHERE[]` | where each thing is now — **1 byte each, in RAM** |
| `FLAGS[]` | one bit a proposition — **in RAM** |
| `ASKED[]` | what has been asked about — **1 byte a topic, in RAM** |
| `HEAT` | how much attention that has cost — **1 byte, in RAM** |
| `CLOCK` | how many turns have been taken — **2 bytes in a 3-byte cell, in RAM** |
| `SEALED[]` | which records the archive is declining — **1 byte a topic, in RAM** |
| `ALTERED[]` | which records it is serving rewritten — **1 byte a topic, in RAM** |
| `ACCUSED` | whether the one accusation has been made — **1 byte, in RAM** |
| `LESSON` | whether the first changeover has been told in full, and the first ring stood on — **1 byte, two bits, in RAM, only in a world with `bells`** |
| `PWHERE[]` | where each person is now — **1 byte each, in RAM** |
| `HEARD[]` | what each of a case's people has been asked — **1 byte a name, in RAM, only with an interview** |

Only the bottom ten change. The image is identical on every copy, so a saved
game is the overlay and nothing else: **13 bytes** for the six-room world as it
was, **85** for the mystery with its four people and five topics, one
contiguous run so that writing it is a single `mos_fwrite` rather than three
and a format.

`ASKED` is inside that run rather than beside it, and the reason is not
symmetry. A restore that put the player back on the stair but forgot what they
had already been told would re-explain everything and fire every `C_ASKED`
rule a second time — a worse bug than losing the save, because it looks like
the game working.

It is also the one thing in the overlay that only grows. No action clears it
and no opcode could: `A_CLEAR` can put a flag back, and a mystery whose record
of what the player has learned can be rewound is not a fair one. Monotone
state is enforced by there being no instruction for the alternative rather
than by nobody having written one.

`SAVE` and `RESTORE` move exactly that run, [below](#save-restore-and-the-one-file-that-outlives-a-game).

## The free-SRAM figure, re-measured

Issue #62 budgeted the second scope against **388 KB** of free SRAM. That was
arithmetic over the *oracle's* memory map — 512 KB less the program, the
accumulator, the unpacking scratch and the stack.

A world binary does not share that map. It has no accumulator, no unpacking
buffers and no classifier, so:

```
SILO.bin  4,713 bytes   6 rooms, 4 things, 0 people, 0 lines
  overlay 76 bytes - the whole saved game
  image ends at 041269h, 515,479 bytes of SRAM unused
  108 reachable states
```

**503 KB**, not 388.

This file quoted 3,124 bytes and 13 of overlay for the same six rooms, and
both had drifted before any of this: the tree built 4,242 bytes and 73 of
overlay immediately before the change that added people. Measured against
that rather than against the prose, **people, topics, attention and the third
word slot cost this world 471 bytes and 3 bytes of overlay** — and it has
nobody to ask and nothing to ask about, so that is the price of the machinery
existing at all rather than of anything in `worlds.py`.

The lesson is the smaller one and worth writing down: a number in a document
is not a measurement, and the delta that matters was 471 rather than the 1,589
the stale figure would have implied. Both are nothing against half a megabyte
spare. Only one of them is true. The two programs were always going to be separate
binaries and the estimate quietly assumed one. What the 388 KB figure is
actually about is a world that lives *inside* the oracle card's program, which
is the "terminal found in the world" item and a different arrangement.

At 12 bytes a room and 8 a thing, 505 KB is more rooms than anybody will write.
Prose dominates and [#67](data/silo/README.md) already measured that a card
holds far more of it than an author will produce.

## Rules, and the three shapes of four they close

`data/silo/README.md` names four things a graph path cannot express, and the
reason is principled rather than accidental: composition works in both
directions and stops at aggregation, ranking and set intersection.

A rule is a flat list of conditions that must all hold, and a list of actions
to take when they do. That is the smallest step past a path, and it is worth
being exact about what the step buys:

| a path cannot | a rule | |
|---|---|---|
| a count over a set | **yes** | `CARRYING 2` — a question about a set, not about any one thing |
| an intersection of two sets | **yes** | two `HAVE` conditions ANDed: not two things, *these* two |
| state that outlives the question | **yes** | `FLAG` set in one room and read in another |
| a maximum over a set | **no** | ranking needs a loop, and a flat condition list has none |

Three of four. The fourth is not an oversight — a condition list is evaluated
once per rule and never iterates, so "the oldest person on X's crew" is exactly
as far out of reach as it was. Closing it wants a loop opcode, which is a
different instrument and a bigger one.

**And a fair-play mystery does not want it.** Ranking a set is what the
*player* does; the machine serves the clues and checks one answer. `ACCUSE
<person>` is a byte compare, and the deduction happens in a head the hardware
does not have to model. The division of labour the eZ80 forces turns out to be
the one the genre already wanted — a librarian, not a detective — which is why
the loop opcode is still not here and is no longer the obvious next thing.

```
> take badge
> take wrench
Your hands are full. Whatever else you find down here is going to have to
wait, or something you already have is going down the stair without you.
The badge and the wrench together look like a story you would rather not
have to tell a deputy.
```

Both of those are rules. The first is a count and the second a conjunction, and
neither is a question the silo card could be asked at any length.

A rule is length-prefixed so that skipping one is an addition rather than a
walk over its parts. Flags and the one-shot markers are a **byte apiece rather
than a bit**: bits are eight times smaller and want a shift and a mask at four
call sites, and there is half a megabyte of SRAM spare — the sixty bytes are
not worth four places to be wrong, and a restore that replayed every event the
player had already seen would be the bug that saved them.

## The question is the plot

Three of the four shapes a path cannot express were closed by a condition
list. The one the condition list could not reach at any length is not
aggregation — it is *what the player wanted to know*, which was not state at
all until now.

```
> ask jahns about allison
Jahns looks at the screen rather than at you. 'She went out. That is the
whole of the record and it is enough.'
Jahns does not answer that one. She looks at you for a moment longer than
she needs to, and then back at the hills.
```

The second paragraph is a rule, and its conditions are `ASKED allison` and
`WITH jahns`. Neither is a fact about the map or the inventory. Together they
are a question and who was standing there when it was asked, which is the
first thing in this program that the card could not have been asked and the
map could not have recorded.

| | | |
|---|---|---|
| `C_ASKED n` | topic `n` has come up | of the archive **or** of a person |
| `C_HEAT n` | attention stands at `n` or above | one byte, saturating |
| `C_WITH n` | person `n` is in the room | |
| `A_HEAT n` / `A_COOL n` | attention up and down | |
| `A_SEND p r` | move a person | not `A_MOVE`: a person is not a thing |

Both directions of the counter exist because a world with only `A_HEAT` is one
the player can only lose. There has to be somewhere to lie low, or the counter
is a countdown wearing a different name.

It saturates at both ends rather than wrapping. 200 and 200 is 255, not 144 —
a counter that rolled over would hand the player an escape from every
consequence by asking enough questions, which is exactly backwards.

### One table, two ways of asking

A topic is one index whether it is put to a person or to the card. That is the
point rather than a saving: a player who reads the incident report about the
cistern pump and a player who asks Knox about it have learned the same thing,
and a world that recorded those separately would need every rule written
twice.

### Why the hook is the document, not the classifier

The obvious place to notice a question is where the question is understood.
It is the wrong place, and the repository already has the number that says so.

`liboracle` gets the relation right **84.0%** of the time on phrasings the
model has not seen. A plot that advanced only when the classifier agreed would
stall one turn in six, for a reason the player cannot see and cannot act on —
which is not an unreliable oracle, it is a broken one.

The *document* is not a guess in the same way. BM25 over titles resolves the
entity without help, and `liboracle.entity` says why: the mention carries the
rare words while the frame around it — "where was", "who wrote" — is common
enough that idf discounts it to nothing. So `NOTICE` hangs the plot off which
article was reached, which is the reliable half of the machine, and leaves the
classifier doing the job it is actually measured at.

That is the whole of the wiring: one scan of a table of `(article, topic,
attention, seal)` rows, between the search and the answer.

## A record that declines, and declines the same way twice

```
archive> pump
Incident Report 214-11: Cistern Pump Failure
The cistern pump on Level 142 stopped without warning.

archive> allison
RECORD SEALED BY ORDER OF JUDICIAL. THIS ACCESS HAS BEEN LOGGED.
```

Unreliability was accidental before this: 54% of Simple English Wikipedia
articles carry no infobox, so a chain that hops onto one of them stops. That
is a machine with gaps, and `liboracle` already does the honest thing with it
by reporting where the walk stopped.

A seal is the other kind, and it is chosen. A topic can carry text the archive
prints *instead of* the record — and the topic is still marked asked and still
charged its attention, because the refusal is the thing the player learned.

`data/silo/plant.py` established the principle for the corpus and this is the
same one at the terminal: **a record that is wrong in a fixed, discoverable
way is interesting, and one that is unreliable at random is noise.** A stable
lie is a clue. That is also the fair-play contract, and it is worth stating as
a rule rather than a hope — the archive may decline, but when it states a fact
that fact holds, except where it has been sealed and says so.

## Fair play, checked rather than promised

A fair-play mystery makes a promise the author cannot keep by reading their
own source: that the ending can be reached, and that every clue it rests on
can be found first. The state space is where that promise lives, so it is
checked there.

```bash
python buildif.py --world mystery -o MYST.bin
```
```
MYST.bin  7,335 bytes   6 rooms, 4 things, 4 people, 8 lines
  overlay 85 bytes - the whole saved game
  92,064 reachable states
  solved in 6: down, ask marnes about allison, down, take badge, east,
               ask walk about allison
```

`World.explore` walks the game rather than the map. A state is where the
player is, what everything is holding, which flags are set, which rules have
fired, what has been asked and what that cost. Every command is an edge.

**It models the device rather than an idealisation of it.** Rules are one pass
a turn, not a fixpoint, because `RULES_RUN` walks the table once and a rule
made true by a later rule does not fire until the next turn. `LOOK` is
therefore a move — it is the turn that costs nothing and lets a cascade finish
— and a walkthrough that needs one will contain one. That fidelity is what
makes `test_the_mystery_can_be_won` meaningful: it takes the solver's own
answer and plays it through the emulator, and the two have to agree.

### The reduction that makes it finish, and why it is sound

The first run of this did not finish. The state space is dominated by
inventory permutations: three portable things in six rooms multiplies
everything else by 343.

Dropping a thing changes exactly three conditions. `C_HAVE` goes false,
`C_CARRYING` falls, and `C_HERE` goes true. **The first two can only ever stop
a rule firing, never start one** — so the only way putting something down can
*open* anything is through a `C_HERE` that names it, and for every other thing
which floor it is lying on is a distinction the rule language cannot make.

So drops are modelled for exactly the things some `C_HERE` observes. On the
mystery, which has none, that is the difference between not finishing and
92,064 states in under a second.

| | states |
|---|---:|
| `worlds.silo()` — six rooms, four things | 108 |
| `worlds_mystery.mystery()` — plus four people, five topics, a counter, and one accusation | 92,064 |

### What it finds

An unwinnable game gets noticed in playtesting. The bugs this is for are the
quiet ones:

| | |
|---|---|
| a goal no state satisfies | the game plays for an hour and cannot be won |
| a line behind a gate nothing sets | reads as the author cheating |
| a room, thing or person nothing reaches | authored content nobody can see |
| **a rule no state fires** | no error, no output, nothing to notice at all |

The last one is not hypothetical. A rule in `worlds_mystery` was written to
charge attention for reading a sealed record and keyed on a flag that nothing
set. It had no error and no symptom, and this is what found it.

`libworld.World.check` catches the rest before anything is emitted — a person
standing in a room that does not exist, two topics claiming one word, a
person with no default line, and the one that actually gets made: an ungated
line written *above* a gated one for the same pair, so the fallback always
wins and the specific line can never be spoken.

## People are a table, and the table is the oracle's shape

```
> ask walk about allison
'Allison who,' says Walk, in the voice of somebody who knows exactly which
Allison.

> ask marnes about allison
'She was IT,' says Marnes, and puts the cup down.

> ask walk about allison
The boots go still. 'She fitted the landing screen the week before. On her
own. You have read the order on that wall.'
```

Three lookups and a linear scan over `(person, topic, gate, sets, text)` rows,
first match wins. That is the oracle's own shape — resolve the subject,
resolve what is being asked, look it up — at a hundredth of the cost, because
the table is in the image and the card is not touched.

Ordering is the whole of the conditional mechanism. The author writes the most
specific line first; there is no condition list on a line, because a line that
needed one is a rule.

`sets` is how a conversation teaches the world something. `C_ASKED` records
that a subject came up; `sets` records that a *particular person answered it*,
which is the difference between having raised a name and having been told
something. In the transcript above it is what makes the third command print a
different sentence from the first.

### Every person needs a refuse class

```
> ask knox about allison
'Down here we fix what is in front of us,' says Knox. 'You want somebody who
reads.'
```

That is the person's default line, and it is not optional — `check` refuses a
person without one. It is the same finding as the parser's, in a voice: a
model asked about a word it was never given answers with a confident `OK`, and
a person who answered confidently about a topic the author never considered is
worse, because the player cannot tell invention from testimony and will act on
it. A deflection in character is worth more than a guess.

### A person is not a `Thing` with `portable=False`

It would have saved eight bytes. A thing that cannot be carried is scenery and
is listed as "You can see screen."; a person is listed by the sentence that
puts them in a room, is asked rather than taken, and moves under `A_SEND`
rather than `A_MOVE` — so nothing can pick one up. Sharing the table would
have cost every message that mentions one.

## The card, standing in a room

```bash
python buildwikisearch.py --db data/silo.db --source silo --out dist/SILO
# and a binary that carries the world as well as the card:
#   buildwikibin.build(num_docs, world=worlds.silo())
```

```
> east
IT, Level 34
Racks of machines behind glass, and a bench where a screen sits with its
back off.

> use
The screen wakes. Type a name to look it up, or LEAVE to stand up again.

archive> cistern pump failure
Incident Report 214-11: Cistern Pump Failure, Level 142
At approximately 0340 on the eleventh day of...

archive> leave
IT, Level 34
```

### Carrying a name to it

`CONSULT <thing>` is the other way in, and the one the world is built around.
Ten thousand people are on the card and the world can carry none of them — but
it can carry a *name*, on a ledger or a work order or a death notice, and a
`Thing.subject` is that piece of paper:

```
> consult ledger
Pump Failure
The cistern pump on Level 142 stopped without warning.

> take screen
That is not something you can carry.
```

**The player never sat down.** That is the load-bearing difference: after `USE`
the classifier owns `INPBUF` and `TAKE` is not a command until you `LEAVE`,
whereas after `CONSULT` the world is still listening. The thing *is* the
question rather than a way into a prompt, so the entries a player can reach are
the ones they have physically found a reference to.

Two of the four shipped things name something and two do not, which is the
distinction the verb exists to make — a wrench is a tool. And there are two
refusals, at different layers:

| | |
|---|---|
| `The screen has nothing to say about that.` | the **thing** names nothing |
| `Nothing on the card matches that.` | the **archive** has never heard the name |

The world answers the first and hands the second over, because they are
different facts and it would be wrong for the world to answer the second.

One `World` is built twice — standalone and carried — and only the second has a
card, so `check()` deliberately allows a subject in a world with no terminal.
It refuses an empty one (the emitted table cannot tell that from *none*) and
one longer than the console reads, since `CONSULT` copies it into the very
buffer a player types into.

The wiring is one parameter: `emit_world_routines(..., ask_label=...)`, the
card's ask path in the merged binary and a stub that says there is no terminal
in the standalone one. Passed in rather than defined twice, because
`Z80Builder.label` overwrites silently.

**It goes the other way round from how #62 pictured it.** The issue described a
world with a terminal inside it. The world is 4,050 bytes and the oracle
program is 38,912, so the terminal is not the small thing — the world is, and
`buildwikibin.build(..., world=...)` is what carries it. A world costs the
oracle binary about 6 KB, [re-measured below](#what-a-world-costs-the-oracle-binary-re-measured).

### What "the two input paths can coexist" turned out to mean

Not that both fit. They share `INPBUF`: one line, read by whichever parser a
mode byte selects, and neither writes to it. `ATTERM` is that byte, and the
whole of the switch.

What nearly went wrong is narrower and worth recording. `Z80Builder.label`
assigns into a dict:

```python
def label(self, name: str) -> None:
    self.labels[name] = self.addr()
```

A name defined twice resolves to whichever was emitted last, and **nothing says
so**. Both programs had a `PROMPT` and a `BANNER`, so the merged binary printed
the oracle's `?` while the player was walking about — a bug with no error, in a
build that otherwise worked. `test_the_two_programs_define_no_label_twice`
spies on `label` during a merged build and asserts the count, because that is
the only way to see it.

## The map was already in the database

`worlds.py` hand-authors six rooms. `data/silo/buildworld.py` reads a world out
of `data/silo.db` instead, and it is short because the map has been in there
since the schema was written:

```bash
python data/silo/buildworld.py --floors 2 -o SILO.bin
```

| in the corpus | in the world |
|---|---|
| `next_along` — thirty minutes clockwise, and it wraps | `EAST`, and `WEST` back |
| `next_out` — one ring outward, and it does not | `NORTH` out, `SOUTH` in |
| `located_in` — a dwelling's level, a department's level | the stair, and the door off it |
| `article.lead` | every room description |
| `residence.until IS NULL` | the name beside the door |

`data/silo/schema.py` stores those two adjacencies as edges rather than
arithmetic **because the machine that walks them has no modulo**. A card walks
them to answer "who lives next door"; a world walks them to go east. Nothing
here recomputes `(bearing + 30) % 720`, and
`test_the_geometry_is_read_rather_than_recomputed` is the test that can tell
the difference — it deletes one edge and checks the exit went with it.

Nothing here writes prose either. Every description is a lead the corpus
already carries, so editing an article moves a room.

### The wall was the room id, and a dwelling is not a room

The section above measured 505 KB of SRAM free and observed that at 12 bytes a
room, that is more rooms than anybody will write. It is, and **it was not what
stopped you**: `libworld.NOWHERE` is `0xFF`, so a room id is one byte.

```
144 landings + 14 departments        158 rooms
one residential floor                 72 rooms
                                     ---
                                     230 rooms, and 255 is the ceiling
```

One floor fit and two did not. The silo has twenty-nine opened floors, and
the two ways out this file named — a two-byte room id, which costs every
exit a byte, or paging floors off the card, which costs a turn the one thing
a turn must never cost — were both answers to the wrong question. What a
player wants from a dwelling is the name beside the door, and a one-sentence
room they cannot enter is not a room.

So a dwelling is a **door**: a word and a sentence on its floor's ring, in
the image, with no overlay byte because nothing about a door ever changes.

```
> west
Level 2, the ring
The corridor runs all the way round the stair: 72 doors on 3 rings, a number
painted on every one. The stair is east.

> knock 600A
Apartment 2 600 A is a dwelling on Level 2 of Silo 18, ring A, in Up Top.
The names beside the door are Edward Y. Butler, Michelle U. Patterson and
William N. Butler.
```

That is the shipped corpus, and the three names are the reason a door says
*names*: a flat is a household, and the first version of this named whoever
`residence` happened to list last.

`KNOCK` scans only the doors of the room the player is in — `DOORTAB` has a
row a room — so `600A` on every floor is the design rather than a collision,
and the scan is bounded by one floor however many there are. `EXAMINE`
reaches a door too, after the nouns. `libworld.Door` and `World.check` hold
a door to one word the parser can carry, unique on its ring, and not also a
thing or a person.

```
python data/silo/buildworld.py --floors all
187 rooms, 2088 doors, 10 things (7 of them name something on the card)
  302,677 bytes of image, 82 of overlay
  0 rooms nothing leads to
  room ids left: 68
```

**The whole silo walks**, with 68 room ids to spare for whatever an author
adds, and a knock on a door of a 72-door ring costs 6,689 instructions and
no card bytes — against a move's ~4,700 and a question's ~480,000. What it gives up is walking *round* the
ring: `next_along` and `next_out` are still the card's business, where "who
lives next door" is a question, but a world no longer turns them into
`EAST` and `NORTH`. The doors still come out of the `apartment` table in
bearing order, and `test_the_doors_are_read_from_the_apartment_table` is
the test that can tell: it walls off one flat and checks the door went with
it.

A 187-room world still reads nothing: `io_bytes == 0` holds on the whole
silo exactly as it did at six rooms, because a move is a table lookup
whatever the size of the table.

### Ten things, and nine of them are one case

The corpus has no objects, so a seed cannot be derived — only *placed*, and
derived **about**. `data/silo/items.py` is ten hand-written sentences with
holes in them, and the corpus fills the holes:

```
> x notice
A carbon of a cleaning notice, year 148. Sent out: Alexandra H. Anderson.
There is no reason given on it, which is the form.

> x key
A flat key on a wire loop. The paper tag is soft with handling and reads
107 800 A.
```

Each names the next place to stand. The notice is in Judicial and names a
person; the key is in the Sheriff's Office and names their flat; the photograph
*in* that flat names who they married; the slate in the Nursery names their
class. Consulting any of them at the terminal on Level 34 asks the card.

The case is the alphabetically first cleaning in the corpus rather than a
sample, so the same database always seeds the same silo — two builds of one
card must not disagree about what is in the drawer.

**The constraint that shapes the list is smaller than it looks.** A thing's
name is one word and every name in a world must be unique, so there is no such
thing as seventy-two ledgers, one per flat. Ten distinct objects is not a small
version of a big idea; it is the only shape this parser has.

Two items can legitimately fail to be placed — a corpus with no cleaning in it,
and the photograph when that floor was not opened with `--floors` — and both go
in a build log rather than quietly, because nine things out of ten is
indistinguishable from a world that was always meant to hold nine:

```
158 rooms, 9 things (6 of them name something on the card)
  not placed - photo: nowhere to put it - 107 800 A is not a room in this world
```

One of the ten is the control. A wrench names nothing, because `CONSULT WRENCH`
has to be able to say so.

### The chain, walked

Every other test holds one link — the seed is placed where it belongs, the case
fills the holes, `CONSULT` copies a subject into `INPBUF` — and none of them
says the links join. That is the arrangement that passes while the thing it
describes does not work, so one test builds the whole apparatus and plays it:

```
> east            take notice     Judicial, level 5
> east            take key        Sheriff's Office, level 4
> east            IT, level 3 — the terminal
> consult notice  Alexandra Anderson is an entry in the archive...
> consult key     2 100 A is an entry in the archive...
> west > east > east              round ring A to the flat the key named
> take photo
> consult photo   Ronald Gordon is an entry in the archive...
```

Three questions and twenty-five moves. The cost assertion is an **equality**
rather than a bound: the same three questions asked after twelve more moves
read the same number of bytes, so the moves cost nothing at all rather than
nearly nothing — a bound would pass a world that paged.

The card is made by the test rather than being `data/silo.db`, which is 42 MB,
gitignored and wants Faker. That is a real limit and worth stating plainly:
this walks the *mechanism* over a corpus invented for it, and nothing in CI
walks the corpus that ships.

## Two checks the prose needed

**A whole playthrough, kept.** `tests/test_if.py` asserts phrases — fifty-three
tests, out of a world that says several thousand words — and is blind to the
half of an Interactive Fiction that *is* prose. `tools/transcript.py` replays a
session and compares the lot:

```bash
python tools/transcript.py                       # replay every one
python tools/transcript.py --update tests/transcripts/silo.txt
```

The file is the game's own output. `READ_INPUT` echoes what it accepts, so a
run already comes back looking like a session at a terminal, and the commands
are recovered by reading the `> ` lines back — there is no second file of
commands to keep in step. A diff is not by itself a bug; it is the change being
*seen*.

It found one thing on its first run: `DO_INV` prints "You are carrying" once
per item. Consistent with `DESCRIBE`, not what a player expects, and now
pinned.

**And it made a second one visible by omission.** Every thing row has carried a
description pointer since this file was written, and no code path ever read
offset 3 of one — four descriptions sat in the image, indexed and unreachable,
because there was no verb that showed them. `EXAMINE` / `X` / `READ` is the
cheaper of the two resolutions; the other was to stop emitting the text, and
`worlds.py` had already written four descriptions worth reading. It works on
what you are carrying as well as what is in the room: picking a thing up has
not stopped you being able to look at it.

**A rule that can never fire.** `World.check()` refuses every argument that
indexes nothing, and none of those is the bug an author ships. That one is a
key in the room it unlocks: arguments all in range, conditions that can never
all hold, no error. `World.reach()` is a monotone fixpoint whose result is
deliberately a **superset** of what a player can bring about, so a rule outside
it is certainly dead and a rule inside it is only probably live. Erring the
other way would report locked doors that are not locked, and an author who has
seen one false alarm stops reading the report.

Some contradictions are exact rather than searched — `AT 3` with `AT 5`,
`FLAG 2` with `NFLAG 2`, and `HAVE k` with `HERE k`, which reads as a plausible
sentence and is impossible because `where[k]` is `CARRIED` *or* a room.

## What a world costs the oracle binary, re-measured

| | bytes | |
|---|---:|---:|
| the search program, no world | 4,842 | |
| carrying `worlds.silo()` | 16,632 | +11,790 |
| carrying `worlds_mystery.mystery()` | 20,377 | +15,535 |

The first delta was 4,434 for as long as this file claimed a world costs the
oracle binary under 5 KB. Save, restore and the archive's log took it to
5,512 — a kilobyte, most of it the four routines that talk to the card and
the buffer a save goes through — the Voice's four actions and two conditions
another 134, and doors, testimony and the accusation the rest. Names as
nouns and `HELP` ([below](#a-name-is-a-noun)) took it from about 6 KB to
9,567: 1.7 KB of resolver, 0.7 KB of manual, half a kilobyte of buffers.
`GO TO` ([below](#the-stair-costs-time-not-keystrokes)) took it to 11,062:
the route search, the walk, the stair's table and two bytes a room of
scratch. The casebook ([below](#the-casebook)) added 728 to 11,790:
its routines, its messages and a line of manual, and no table for a world
with no case. That is still the small half, by a factor of three.
The second is what people, topics, dialogue and the attention counter add
on top, and most of it is prose rather than code.

## A clock, and a deadline the solver can be held to

Attention moves only when the player asks. Everything above fires because of
something the player did, and a mystery needs the other kind of pressure -
the thing that happens because turns passed, whether or not anybody was
there. The cleaning is at the end of the week. The suspect leaves on the
next shift.

`CLOCK` is two bytes in the overlay and `C_TURN n` is one condition: the
clock stands at `n` or above. It reads as **the number of commands already
taken** - the opening pass sees zero, the pass after the third command sees
three - and `RULES_RUN` ticks it after the pass, saturating at 65,535 for
the reason `HEAT` saturates: a clock that rolled over would hand back every
deadline that had passed. It was a byte, and a silo is 144 levels tall: the
first generated case crossed it in 132 commands and could not be given a
deadline at all. A condition's argument in the rule table is two bytes to
carry a deadline that size, and zero in its high byte for everything else.

```
> look
> look
> look
There are boots on the stair.
```

That is `TURN 3`, on the third command and not the second, and
`tests/test_clock.py` holds the device and `explore` to the same count.

It is in the overlay rather than beside it for the reason `ASKED` is. A
restore that reset the clock would give the player every deadline a second
time, which is a worse bug than losing the save because it looks like the
game being generous.

**What it changes about fair play is the question.** `solve` used to ask
whether the goal could be reached. With a rule that sets `LOST` on the
deadline and a goal that needs `NFLAG LOST`, it asks whether the goal can be
reached *in time*, and returns `None` when the clues do not fit inside the
clock - which is the promise a Golden Age mystery makes and the one no author
can check by reading their own source.

The price is the state space. `explore` clamps the clock at the latest
deadline any condition reads, exactly as it clamps attention, so a world with
no deadline has a clock that never leaves zero and `worlds_mystery` is still
92,064 states. A world with a deadline at turn N multiplies its space by about
N. That is fine for six rooms and the reason [#108](../../issues/108) wants
a different instrument for two hundred.

### Shifts, and who is out

The clock is also a time of day. A turn is a quarter of an hour, the game
opens at 0600 as First Shift comes on, and the corpus's three shifts run
0600, 1400 and 2200 for eight hours each - so a shift is 32 turns, a day 96,
and seed 7's walkthrough sees four shift changes. `C_SHIFT n` is the
condition: shift `n` is on duty now. Nothing is stored for it; `TIMEOFDAY`
divides the clock on the device and `libworld.shift_of` in the model.

A cycle has no clamp, so `explore` cannot keep it finite the way it keeps
`TURN`. Both ways out were measured on `worlds_mystery` with Walk keeping
First Shift in IT (`tools/shiftcost.py`): the cycle as state refused past
2,500,000 states at 116 seconds, on its way to about 96 times the 92,064 it
has without; a horizon of 8 turns was 11,066 states in 0.3 seconds, 24 was
1,018,960 in 70. So `explore` bounds a shift-reading world at a horizon -
one shift unless told otherwise - and says so. The `Search` records where
it was cut, `None` from its `solve` means "not reached within 32 turns"
and nothing stronger, and `buildif` reports a rule on a shift that has not
come round as exactly that rather than as unreachable, and does not refuse
the build over a goal it could not prove unwinnable. `reach` was already the ceiling,
since every shift comes round, and `libplan` steps a cycle for free.
`explore(cycle=True)` is the exact model, for a world small enough to pay.

Where the corpus's ten thousand are is `libpresence`, after SimSilo's
`timeline.rs` (MIT, Michael Burns and SimSilo contributors): at work on
their shift, eating in the Cafeteria the hour after, out on an errand one
waking hour in eight by a byte hash of who and when, and home otherwise.
It is a query and not state. `ASK <door>` runs it on the card before the
household is asked anything - one hop to the flat, the reverse table's run
for it, a hop to each member's shift - and if every member is out:

```
> ask 600A about notice
Nobody answers. A note on the door says the shift ends at the bell.
```

On the shipped card (`tools/knockcost.py`, Level 2's ring) the check adds
about 390 card bytes and 3,800 instructions to an ask that answers - 44,997
and 4,201 against 41,154 and 3,809 before it - and the first ask of a game
pays about 820 bytes and 9,000 instructions more, once, to find the three
shifts in the name index. A door nobody answers is cheaper than one that
does: about 12,300 instructions and 540 bytes, since nobody is asked
anything. All of it is inside a question's ~4,600 bytes and ~480,000
instructions. `KNOCK` reads the name beside the door and nothing else, so it
and every move still read no card at all.

## The accusation, and a walkthrough for a world too large to search

```
> accuse jahns
Jahns looks at the hills for a long time. 'She asked to do it alone,' she
says. 'And I let her. You can write that down.' Marnes already is.
```

`ACCUSE <person | door>` names the culprit, once. `World.culprit` is a
person's name or the household on a door, the verdict is a flag either way
— `won` or `lost` — and `ACCUSED` is a byte in the overlay so that a restore
does not hand the one shot back. The engine does not gate an accusation on
evidence: an accusation on turn one is legal, and it wins. What stops
`solve` reporting that as the walkthrough is the goal, which names the
clues beside `won`; the mystery's is *screen fitted alone, badge in hand,
mayor accused*, and its shortest solution is eight commands, not one. The
generator will prove the clues are enough. The engine only keeps the count.

It tripled the mystery's state space — 30,688 to 92,064, every state not
accused, won, or lost — which is a fact about `explore` and the reason the
second half of this section exists.

### `libplan`: built backwards, checked forwards

`explore` is exact and pays an exponential search for it, and the whole
silo passes its cap in the first corridor. A fair-play mystery on 187 rooms
still has to be proved winnable, and a proof needs a *witness* — a
walkthrough the emulator can replay — rather than a state count.

`libplan.plan` builds one by asking the goal what it needs. A flag needs
the rule or the line that sets it; a rule needs its conditions; a line needs
the person, their room and the gate; a thing needs the room it lies in and
a `take`; a room needs a route; an accusation needs the culprit. Each need
becomes a few commands, and **every command is stepped through the exact
model** — `World.step` is the transition `explore` follows — so what comes
out is not a plan that ought to work but a sequence that did.

| | `explore` | `libplan` |
|---|---:|---:|
| the mystery, six rooms | 92,064 states, shortest walkthrough | a walkthrough, 8 commands |
| 200 landings, 13 things, a chain of flags | refuses at 200,000 states | under a second |

Sound, not complete. A walkthrough it returns reaches the goal, and
`tests/test_plan.py` replays it through the emulator to hold the model to
the device. A need it cannot express comes back named — *flag 7: no rule or
line sets it*, *no route to the Vault* — which is a report and not a
verdict. `explore` is still the verdict where it fits, and this is the
instrument where it does not.

## Case Zero: a murder nobody wrote

Everything above was for this. `data/silo/cases.py` draws a death, a
circle, a motive a relation, a duty list with one lie and the log that
breaks it, out of the corpus by seed; places the clues down the stair of
the whole-silo world as things with rules that mark them found; proves
the clues leave one suspect standing and refuses the case otherwise; and
has `libplan` find the walkthrough that ends in `ACCUSE` at the killer's
door. Over a hundred seeds none was refused and the spouse did it 5% of
the time. `buildcard.py --case 7` puts it on the shipped card — 413 KB, the
walkthrough won in 414,538 instructions and 1,949 card bytes, which is the
start-up reads and nothing else — and `tests/transcripts/case7.txt` pins
every word of it. [`data/silo/README.md`](data/silo/README.md#a-murder-nobody-wrote)
has the case sheet and the limits of version one. What is left of Case
Zero is a boot on hardware.

## Testimony from records

```
> ask 600A about 630A
'Robert N. Cook? Next door to us.' says a voice on the other side of the
door, in the flat tone of somebody from Mechanical.

> ask 600A about notice
'Alexandra H. Anderson? Not a name I know.' says a voice on the other side
of the door, in the flat tone of somebody from Mechanical.
```

Four people have lines written for them. This is how the other 9,996
answer. A door's household is a person on the card, the name the player
holds up is another — a topic's title, a carried thing's subject, or the
door beside it — and what the first says about the second is *which path
on the graph joins them*, if one does. A father is one hop; a sibling is a
hop up and a scan down; next door is my flat, the flat beside it, and
whoever lives there. Nothing is written per person. `libtestimony.PATHS` is
seventeen sentences, one a path, and the graph fills in who.

**Two hops is what a witness knows.** Parents, children, a spouse, the
people under the same roof and next door, the crew, the class, the
committee — every one of those is within a few steps of anybody, and beyond
them a household says it does not know the name, which is the refuse class
in a voice. A player who wants more about somebody has to find somebody
closer, which is what an investigation is.

**The register is the department.** One more hop, to `works_in`, picks how
the household sounds — `REGISTERS` has a line for each — so the same fact
comes back in fourteen voices, which is what makes a corpus of ten thousand
feel populated rather than templated.

Both titles go through the name index, so the world never learns a document
id and a door in a world with no card says nobody answers and is right. On
the shipped card, the whole silo carried by the oracle binary:

| | instructions | card bytes |
|---|---:|---:|
| `ask 600A about 630A` — next door, three steps | 32,965 | 2,997 |
| `ask 600A about 600B` — across the corridor | 40,750 | 3,795 |
| `ask 600A about 100A` — a stranger, every path tried | 93,076 | 9,558 |
| a question, for scale | 465,179 | 2,494 |

The stranger is the expensive one, because every path is walked before the
door gives up, and it is still a fifth of a question. `tests/test_testimony.py`
holds the device to `libtestimony.testify`, the same walk over the plain
edge list, for every person against one household.

What is not here is presence — a household is behind its door whether or
not anybody is home, because the corpus has no clock. That is step three of
[#101](../../issues/101), and the doors are what it will move.

## The archive as records

```
archive> lookup edward y butler
Edward Y. Butler
  born: Year 203
  born on: Level 2
  schooled with: Class of 203
  crew: Mechanical First Crew 3
  father: William N. Butler
  generation: Generation 6
  ...
```

That is the name a door on Level 2 gave the player, looked up at the
terminal, and nothing in the answer was guessed. `LOOKUP <name>` runs no
search and no classifier: the typed name is normalised and hashed the way
`libnames` does it, binary-searched in `SILO.NAM` — nine-byte records, two
24-bit hashes and a document id, fourteen probes for ten thousand names —
and the record is the forward edge table's lower bound for that document
and a scan while the subject holds, a title read per edge. `libgraph.record`
on the device, and `liboracle.HELD`'s own words for the labels.

The classifier is 62% of a question and wrong one time in three on a wording
it has not seen. In a mystery a wrong answer is indistinguishable from a lie,
so the deterministic surface has to exist beside it: a name gets the record,
a question gets the Voice, and the player learns which to trust. Measured on
the shipped silo card:

| | instructions | card bytes |
|---|---:|---:|
| `lookup alexander e wong` | 12,904 | 4,031 |
| `lookup amanda wilson` — four of them, listed | 5,505 | 1,238 |
| `lookup zzqqxx` | 2,024 | 144 |
| *who is alexander e wong's father*, for scale | 465,179 | 2,494 |

Thirty-six times fewer instructions than a question, and no accumulator at
all — the search's byte per article is what made a name cost the corpus, and
the index costs it nothing. The card bytes are higher, and the reason is
plain: a record is thirteen edges and each object's title is read off the
card, 256 packed bytes at a time. A title table beside the text would take
that to a few hundred bytes, and is the obvious next thing if it matters.

**A name that is not enough is listed, not guessed.** `First M. Last` also
keys under `FIRST LAST`, because that is how people say names, and 2,264 of
the ten thousand share one. The device prints who shares it under a heading
and stops — the honest answer to the middle-initial problem #56 measured,
where two people were one document and the graph was right about the wrong
person.

**And the Voice hears it.** In the merged binary a lookup goes through the
same `NOTICE` a question does: the subject is marked asked, charged its
attention, logged, and a sealed or altered record is what the archive says
instead. Without that a lookup would be the way round the Voice.

## The Voice, which does things to the record

```
archive> order
Standing Order 11: Screen Fitting (as amended, year 218). A screen may be
fitted by one person where a second is not available. Judicial.
```

That is not the standing order. The one on Walk's wall says two, the player
has read it, and the archive started saying otherwise on the turn the two
clues met. Until now a seal was authored — `Topic.censor` was a fact about
the topic, fixed for the whole game — and the archive's unreliability was
something that had happened before the player arrived. This is the other
kind: the Voice reacting to what the player did.

| | |
|---|---|
| `A_SEAL n` / `A_UNSEAL n` | the archive declines topic `n`, or stops declining it |
| `A_ALTER n` / `A_TRUTH n` | the archive serves topic `n` rewritten, or as written |
| `C_SEALED n` / `C_ALTERED n` | a rule can read either, so a person can react to a seal the player has not yet run into |
| `Topic.alter` | what the archive prints while the topic is altered |
| `Topic.sealed` | whether it starts sealed; `None` means "if it has censor text", which is what every earlier world meant |
| `World.seal` | what a sealed topic prints when it has no censor text of its own |

Two bytes a topic in the overlay, because a restore that unsealed everything
the Voice had closed would be the Voice forgetting it had been threatened. A
seal wins over an alteration: a record that is closed cannot also be read
wrong. And both have an undo, for the reason `A_COOL` sits beside `A_HEAT` —
a world where the archive can only close is one the player can only lose.

**The altered text is in the image, not on the card.** The obvious design
was a second article and a swapped id, and it is wrong: a false record that
can be found by searching for it is not a false record, it is a second
record. Like a seal, an alteration is prose the archive prints *instead*,
and nothing the search does can reach it.

**And it is still fair.** `plant.py` set the rule for the corpus — a record
that is wrong in a fixed, discoverable way is a clue, and one that is
unreliable at random is noise — and the mystery keeps it: the amendment
fires on a rule the player caused, it contradicts a sentence they have
already read in a room description, and it is the same amendment every
time. The archive may decline, and when it states a fact that fact holds,
*except where a rule has changed it and the world says so somewhere*.

The mystery uses both. At five on the attention counter the deputy comes up
the stair and the pump report is sealed — a record that was never about
Allison, because the Voice reacts to the *asking*. With both clues in hand
the standing order is rewritten. Neither costs the search a state: both
ride on rules that already fired in states the search already told apart,
so `worlds_mystery` is still 92,064 states, and `tests/test_voice.py` pins
that beside a world of its own where the clock drives all four actions in
a fixed order.

What is not here is the hedge — the margin between the classifier's top two
logits, surfaced on the device as *"if I have your meaning"*, which
`liboracle` already renders on the host. That wants the classifier in the
binary, which is the silo card and not this fixture, and it is the rest of
[#102](../../issues/102).

## Save, restore, and the one file that outlives a game

```
> save 2
Saved.
> restore 2
Restored.
The Mids Stair
```

A saved game is the overlay and a four-byte header, `SV` and a stamp, in one
`mos_fwrite` to `SILO1.SAV` through `SILO9.SAV`. The stamp is the *shape* of
the world hashed — rooms, things, flags, rules, topics, people — and not its
prose, because editing a room description must not invalidate every saved
game, while a save from a world with a different shape would load into this
one without complaint and put the player somewhere that does not exist. A
restore that finds any other header, or fewer bytes than the file should
hold, says so and touches nothing.

**Neither verb is a turn.** Both come back through `NOTURN`, which is also
where an empty line goes now — the rules do not run and the clock does not
tick — so a game saved and restored plays on *exactly* as one that was not.
`tests/test_save.py` holds it to that by playing the same commands both ways
and comparing the output from the restore onward, byte for byte. `FIRED` and
`ASKED` coming back with the rest is what makes that true: a restore that
forgot either would re-explain everything and send the deputy up the stair a
second time, and it would look like the game working.

### The archive's log

The archive says it is logged. It is:

| | |
|---|---|
| `SILO.LOG` | two bytes a question the card saw — the clock, and the topic, or `0xFF` for a record the world has no name for |
| `LOGGED` | its length, read when a game starts and kept in step by every question |
| `C_LOGGED n` | a condition: the log holds `n` questions or more, this game or before |

A walk writes nothing and a question writes two bytes, appended with
`FA_OPEN_APPEND` — the one FatFs mode `libhost` had to learn for this, and
one `tools/mostest.py` now probes on hardware beside `mos_load`.

**`LOGGED` is outside the overlay on purpose.** The file is the truth and the
byte is its length, so a restore leaves it alone: the archive does not forget
what it was asked because the player wound the clock back, and the rule that
noticed the second question fires again after a restore to before it. That is
the Voice's memory and it is the shape series memory wants — a game that
opens on a card another game has already written to starts with `LOGGED` at
that game's count, and a rule on `LOGGED 2` fires before the first prompt.
The standalone world binary reads the same file, so what the oracle binary
was asked is known to a world that has no terminal to ask.

`explore` counts the log from zero, which is a fresh card, and clamps it at
the largest count any condition reads. A rule keyed on it is therefore one
the solver reaches by asking, and one the device may also fire on the opening
pass — both are what the author meant.

### The questions file, which is the other log

| | |
|---|---|
| `SILO.ASK` | the line as typed, one a line, for every line nothing could do anything with |

Four things qualify: a word the parser has no entry for, a question no
record on the card matched, one the classifier refused, and one the search
could not tell two records apart on. Each is a line the author did not
foresee, and together they are the only training data in this repository
that nobody wrote — `tools/wordings.py` asks a model for strangers'
phrasings because one hand cannot vary its own register, and this is what
an actual stranger typed. A question the card answered is not kept: the
file is what the machine could not do, not what the player did.

It is not the log and does not count toward `LOGGED`. The log is what the
archive was asked *about*, two bytes a question, and a question about
nothing has no topic to record. `tests/test_voice.py` holds the two apart.

### A tie is a question back

```
archive> standing order
More than one record matches:
Standing Order 11
Standing Order 12
Specify.
```

Two records that earn the same score from the same words are two records
the query does not tell apart, and the scan's first-wins tie rule hands the
lower id to whatever runs next. In the listing build that is harmless —
all three are printed and the reader chooses. In a world it is a plot hook
firing on a coin the player cannot see, and in an oracle it is an answer
about somebody the player may not have meant. So `AMBIG` runs between the
scan and `NOTICE`, names the tied records, and asks. Nothing is marked
asked, the log gets a question about nothing, and the words go to
`SILO.ASK`.

Only an exact tie. A near miss is a judgment, and `libsearch` orders ties
by id exactly as the card does, so the two agree on what tied. An author
whose two records share every rare word has made a query the card will
always bounce, and `tests/test_specify.py` is the shape of that mistake.

## A name is a noun

```
> knock morris
Which Morris: Robert U. Morris or Lisa V. Morris?

> accuse lisa morris
There is a long silence at the door of Lisa V. Morris. Then: 'The gate log.
I thought nobody read the gate log.' The deputy is already on the stair.
```

The word table has no word for Lisa V. Morris, and the first player of a
generated case (`tools/detective.py`) had to be taught that `107 1000 A` is
the door marked `1000A` on Level 107's ring before it could accuse anybody.
A player thinks in people. So `KNOCK`, `ASK ... ABOUT`, `ACCUSE` and the
archive's `LOOKUP` take a name, and `buildwho.py` resolves it.

**Only after the tables miss.** Every verb tries its own words first - a
person, a door, a topic, a thing - exactly as before, and comes to a name
only when they have all said no. That is why `case7.txt` plays byte for byte
as it did, and why `knock 999z` still says there is no door marked `999Z`.

**Against what the world already holds.** Two sources, both image: the
household on every door of the room the player stands in, and `World.names`
- the victim and the circle, each with the door of their flat and the flags
their documents raise when picked up. A whole name (`Lisa V. Morris`, or
`Lisa Morris` for a title of that shape) fits anybody either holds. One word
fits only somebody *met* - their door is in this room - or *read about* -
one of their flags is set. Both are derived from `HERE` and `FLAGS`, which
the overlay already keeps, so a name adds nothing to a save file and the
per-case table is bounded at `libworld.MAX_NAMES`, 32; a case uses six to
nine.

**A tie is a question back, here too.** Two people one word fits are asked
about, in the order `World.resolve` finds them, and it is not a turn. A
name that fits nobody is named back - `You do not know anybody called 'ZZ
QQ'.` - and a one-word miss is the verb's own refusal. A tie and a miss
both append the line to `SILO.ASK`, like any line nothing could act on.

**At their door, a name is the door.** A name resolves to a person and
through their door to a room. Named where the door is, the verb acts on the
door and nothing else: `knock lisa morris` is `knock 1000a`, and `accuse
lisa morris` is `accuse 1000a` - the household compared with the culprit,
an empty flat refused with "Nobody answers." So a name can never mean more
than its door. The victim is filed at her flat, which after a death is
empty or her widower's; naming her there is that door's accusation, and
the first version, which compared the person instead, spent the one shot
where the door refused it. Named anywhere else, the game says where they
live and spends nothing: the one accusation is not used up by a name said
on the wrong floor, nor by a tie or a name that fits nobody.

**"Met" means "in this room".** One word reaches the households on the
doors around the player and the case's people whose door is here - the
names written beside the doors they are looking at - and nobody they spoke
to two floors up. Nothing records a meeting; it is where the player
stands.

**A whole name is a test of who is in the case.** `World.names` holds the
victim and the circle, and a whole name reaches any of them from anywhere,
before a document has been read: `knock destiny moore` on the first turn
says where she lives, where a stranger's name says nobody is called that.
So a player who guesses names can learn who the persons of interest are
before the Judicial file says so. It does not say which of them did it -
every one resolves alike, and the accusation is still the door's - and the
file names them all a few levels down the stair, so it is a shortcut to the
cast, not to the culprit. Gating whole names on the flags too would close
it, and would also make `knock lisa v. morris` fail for a player who read
her name on a door; this keeps the door.

**`ASK` without `ABOUT`.** `ask 600a notice` still works word by word. Two
words that fit nobody - `ask morris rice` - are a person and a topic run
together, so the game gives the form back (`ASK ... ABOUT ...`) and it is
not a turn. `World.step` takes `accuse
<name>` where the device does, and `explore` does not enumerate it - a name
is another way of saying a door it already follows - so the state count of
every world is what it was.

**And the card for the rest.** After `ABOUT`, a whole name the world does
not hold is handed to the testimony as typed, and the card's name index
resolves it among all ten thousand: `ask 600a about dylan smith`. At the
archive, a one-word `LOOKUP` the world can make whole is looked up as the
whole title; anything else is hashed as typed, as before.

Measured on Case Zero's standalone binary, standing on Level 107's ring of
72 doors (`tests/test_names_as_nouns.py` holds a bound on the same shape):

| | instructions | card bytes |
|---|---:|---:|
| `knock 1000a`, for scale | 6,249 | 0 |
| `knock lisa v. morris` | 19,115 | 0 |
| `knock lisa morris` | 18,924 | 0 |
| `knock bonilla`, one word, read about | 32,672 | 0 |
| `knock morris`, a tie, asked back | 35,427 | 14 written |
| `accuse lisa morris` | 19,976 | 0 |
| `lookup alexander e wong` at the archive, for scale | 12,904 | 4,031 |

A whole name costs about 12,800 instructions more than the door it names,
which is what `LOOKUP` costs on the card - and it reads nothing. Most of it
is the ring: seventy-two households tried by their first letters, and the
one or two that pass normalised and compared. One word costs twice that,
because the last word of every title has to be found before it can be
ruled out. The fourteen bytes are the tie's line going to `SILO.ASK`. A
plain move still reads and writes nothing.

### A door has an address, and a tie has an answer

The documents print a dwelling as `47 430 A`, and the first local play-test
(#129, three seeds) stopped at that wall on every seed: no verb took what the
game printed. Issue #172.

```
> go to 430a
Which 430a: Level 2, the ring, Level 5, the ring, Level 8, the ring, Level 10,
the ring or somewhere else?
> 47
Level 47, the ring
...
> go to 430a
The door 430A is here on the ring. KNOCK 430A to call.
> east
> knock 47 430 a
430A is on Level 47, the ring.
```

**An address is a door.** `47 430 A`, `47 430A`, `level 47 430A`, `430A on
level 47` and - on that ring - `430 A` are one door: the room whose name
begins `Level 47` and the mark the other words run together make. It is
tried before any name, in `WHO_SEEK` on the device and `World.resolve` in the
reference, so every verb that takes a door takes it: `KNOCK`, `ASK`,
`ACCUSE`, `SHOW ... TO`, and `GO TO`, which walks there. Level numbers are
compared as written (`047` is not `47`), and one word is never an address:
`430A` is a door mark, and the verbs' own tables already read it.

**`430A on level 47` is read before `430A`.** A verb tries its own door table
on its first word, and this ring may have a `430A` of its own, so a line that
says `ON LEVEL` is not given to it (`AD_ONLEVEL`, `libworld.names_level`):
`accuse 430a on level 10` on a ring with a `430A` of its own was a way to
spend the one accusation on the wrong household.

**Away from its ring an address says where the door is, and no more.** `430A
is on Level 47, the ring.` It is not a turn, and the accusation is kept. It
does not say who lives there: the household is told at the door, as it is
beside it, and an address reaches every ring - so what it says is what `GO
TO 430A` already did, which lists every ring that has the mark. `WAIT UNTIL
... IS HOME` takes a name and not an address (`WHO_SEEKN`).

**Already there says what to do.** `GO TO` a door, an address or a person
whose door is on this ring is not a tie and not an error: `Eric Morris's door,
430A, is here on the ring. KNOCK 430A to call.` `Eric Morris's door` is a
name too: a trailing `'S DOOR` is dropped from the phrase (`POSSESSIVE_DOOR`).
And the room the player stands in is first in a tie of rooms, so the list
includes it if it fits.

**The line after a tie is first tried as its answer.** `Which Morris: Lisa V.
Morris or Kevin P. Morris?` - `kevin`. An answer is whatever, put before the
name asked about or on its own, makes it fit exactly one: `47` for `430A` is
`47 430A`, which is a ring the list may not even show. It is written over the
name in the line that asked, so `ask morris about 600a` is asked again whole
(`TIE_ARM` keeps the line and where the name was in it, which `WHO_PHRASE`
leaves; `TIE_ANSWER` runs on every line before it is split). Anything that
does not make one fit is a command, as it always was, and a tie is answered
once. `libtravel.answer` is the reference, and the two fuzz tests draw
answers at random.

**A home is knocked on.** The first time the player stands on a room with
doors on it, one line after the room: `People's homes are not for entering;
KNOCK a door by its mark.` It is the second bit of `LESSON`, the byte the bell
already costs, so a save is no longer. `World.ring_lesson`, which needs
`bells`, is on in every generated case, and `case7.txt` differs by that line.
`HELP` says it too, and Tab after `GO` offers the marks on this ring.

## The stair costs time, not keystrokes

```
> go to it
On the stair you passed porters, going up under loads.
IT
IT is headquartered on Level 34 of Silo 18 and employs technician, server
warden, cable runner, analyst, screen fitter.
You can see log.
```

`case7.txt` wins in 132 commands and 106 of them are `down`. `GO TO` takes
a level (`go to level 34`), a department (`go to judicial`), a ring (`go to
level 107, the ring`), a door's mark (`go to 600a`) or a person (`go to lisa
morris`, which is the ring their door is on), and one command walks there.
`GO NORTH` is `NORTH`; with `TO` a place is tried first and a direction
only if nothing is called that, so `go to down deep stair` is a room and
`go to down` is still `down`. Going nowhere is not a turn: a bare `go`, a
place nobody is called, somebody with no door, "already there" and "no way
there" cost the clock nothing, like a tie. `libtravel.py` is the reference
and `buildtravel.py` the device.

**A place is resolved the way a name is.** Every room's name goes through
`WHO_NORM` and `WHO_MATCH` and onto `WHO_ADD`'s list exactly as a person's
title does, so `go to judicial` is a room, `go to level` is a tie asked back
(`Which Level: Level 1, Level 2, Level 3, Level 4 or somewhere else?`), and
`WHO_PHRASE` was already dropping the `TO`. A door mark comes next - `1000A`
is on several rings, and asks which - and then a person, through `WHO_SEEK`
and the door they live behind. A route is a breadth-first search over the
exit bytes, a byte a room for the parents and the queue, with the route
written over the queue once it is found.

### What a journey costs, which is what walking it costs

SimSilo's stair (`data/silo.toml` `[layout]`) is 0.04 minutes a metre, a
level is 12 m, and a climb of `d` metres takes `1 + d/480` times as long a
metre as a short one: half a minute a level, and 314 minutes - 21 turns -
for the whole stair. A step down has always cost a turn, which is SimSilo's
half minute rounded up to the clock's quarter hour (`TURNS_PER_LEVEL`).

So the two disagree by thirty times, and fair play picks the side. A journey
must never be cheaper in game time than the walk, and the step cannot be
made cheaper without moving every deadline and `case7.txt` with them. **A
journey is the walk**: the same step moves along the route, each its own
rule pass and tick, 141 turns from Level 1 to 142 and not 21. SimSilo's
unrounded figure is below that for every climb under 1,210 levels, so on a
silo of 144 it never binds, and `test_travel.py` holds it so that a cheaper
step one day would find out. The deadline is the budget it always was: the
case's file closes at three times the planner's walkthrough in turns, and
travel spends turns exactly as fast as feet do.

What that buys is that travel cannot do anything walking cannot. Every
state a journey reaches is a state the step moves reach in the same turns -
`test_every_journey_lands_in_a_state_explore_already_has` checks it from
every state `explore` finds on a world with a deadline - so `explore` does
not enumerate `GO TO`, for the reason it does not enumerate `accuse <name>`,
and its counts do not move: 108 for `worlds.silo()`, 92,064 for the
mystery. `libplan.plan(world, travel=True)` routes with `go to <room>`; the
default steps, so the walkthrough the deadline is set from, and `case7.txt`,
are what they were.

**A journey stops when something happens.** A rule that prints or moves the
player mid-way - `TR_SAID`, set by `A_PRINT` and `A_GOTO` - ends it on that
landing: the message, then where they stopped, not a turn more. A deadline
that falls mid-journey fires on the turn it would have on foot, and the
player is standing where a walker would have been.

| case 7 | commands | turns | instructions | card bytes |
|---|---:|---:|---:|---:|
| `case7.txt`, on foot | 132 | 132 | 414,486 | 0 |
| `plan(world, travel=True)` | 21 | 132 | 461,220 | 0 |

| one command, on case 7's 187 rooms | instructions | card bytes |
|---|---:|---:|
| `down`, for scale | 4,641 | 0 |
| `go to cafeteria`, one room | 34,674 | 0 |
| `go to level 34`, 33 rooms | 119,203 | 0 |
| `go to level 107, the ring`, 107 rooms | 182,219 | 0 |
| `go to level 142`, 141 rooms | 209,633 | 0 |
| `go to level`, a tie asked back | 214,379 | 13 written |

About 80,000 of every one is finding the place - every room's name
normalised and fitted, every ring's marks looked up - and about 900 a room
is the walk: a rule pass, a tick and, until somebody is passed, a look for
whom the step passed. Travelling to Level 142 costs a third of walking it,
and case 7's walkthrough by travel costs 11% more than on foot, because its
six journeys pay the search six times. Precomputed normalised room names
would take most of the 80,000 off for about 3 KB of image, and have not
been needed. The thirteen bytes are the tie's line going to `SILO.ASK`. A
journey reads nothing. `CASE7.bin` went from 364,475 bytes to 366,899.

### The stair as a place

On arrival a journey says at most one line about whom the player passed.
It is derived, not stored - no overlay byte - from `libpresence` over the
hour and the levels each step crosses, landing to landing:

| | on the stair when | |
|---|---|---|
| a person the case names | their shift moves them - home to work as it comes on, work to the Cafeteria as it goes off - for SimSilo's time for that climb | named only once known (`World.knows`) |
| a shift | the half hour it comes on or goes off (`STAIR.shift_window_h`) | `Second Shift, coming on` |
| porters | the waking day errands are run in | going the other way, under loads or empty |

The line is the first sighting in time: the first step that passes anybody,
and on that step the first row of the table that holds. `ENCTAB` is the
table, a row a way of being on the stair, built from `libtravel.rows`.

**A named corpus person would cost card reads, so they are not read.** The
device could find anybody's shift, workplace and home through the card the
way `ASK <door>` checks presence - about 390 bytes a household and 820 more
on a game's first ask - but a journey that read the card for every person
it might pass would make the stair the expensive thing a move must never
be. So the case's people carry `Name.shift` and `Name.work`, written at
build time from the corpus, and the other ten thousand are passed as the
shift they are on. The victim is passed by nobody.

**And no case names anybody yet.** A sighting comes from the person's real
shift, and a case's documents need not agree with it: case 7's duty list
is drawn without being held to the shifts, and the first version of this
told a player it passed Lisa V. Morris on the stair at 14:00 - the killer,
whom the roster has on post all night - and an innocent the neighbour's
note has home all night. A world names people on the stair only when it
opts in (`World.sightings`), and `cases.SIGHTED` opts a lie shape in only
once `_check_schedule` holds its documents to the shifts a journey can
see. None is in it, so a case's stair has shifts and porters on it and
nobody by name.

**A sighting is a fact a case could use.** `libtravel.on_stair(world, turn,
level)` is the same table asked the other way - who is on the stair there
and then, known or not - which is what a clue of the shape "the killer was
seen going down at three" would be checked against. No case uses it yet,
and walking reports no sightings: a case that made one a clue would have to
report it on foot as well, which moves `case7.txt`, so that is the case's
change to make.

`tests/test_travel_fuzz.py` holds the device to the model on random
stairs, rings, door marks, case people, deadlines, shift-gated messages and
a trap that sends the player back to the top, the whole of every reply at
a time: where a journey ends or stops, what stopped it, whom it passed, the
tie, the refusal. Its slow half explores small worlds round the whole day
and checks every journey lands in a state found by walking.

## The casebook

```
> notes
...
Lisa V. Morris:
- Judicial file: had the water dispute, the one the ring still talks about.
- Duty list: on post from 2200 to 0600.
- Gate log: Level 107, 0310, through, down. No return logged before 0600.
Richard T. Green:
- Judicial file: stood to keep the flat, which a widow keeps and a divorcee
does not.
- A neighbour's note: home all night.

> suspects
...
Lisa V. Morris: motive the water dispute; alibi Duty list: on post from 2200
to 0600.
Richard T. Green: motive the flat; alibi A neighbour's note: home all night.
```

A case hands the player a roster, a file, a log and notes across 144 levels,
and nothing kept track for them. `NOTES` lists every motive, alibi and
record in the documents they have picked up, a line each, under the person
it is about. `SUSPECTS` waits for the Judicial file and then gives a line a
suspect: the motive in a few words and the alibi held. Neither is a turn.

A second version also counted the records held that named each suspect,
and in the duty-list shape the gate log names only the killer - so the
count was 1 on one line and 0 on the rest. It is gone; the records are
under `NOTES`, and the test that holds every suspect to one shape now
also takes each line apart and finds nothing left in it but the person,
their motive and their own alibi.

**It puts down what the documents say, never which of them disagree.** The
first version stood a claim beside the record that broke it and wrote
"contradicted by the gate log" under the suspect, and since a case is
proved to break exactly one alibi, that line was only ever the killer's -
the notebook solved the case. Now every line stands alone and every person
is listed in the same shapes, the killer's as much as an innocent's;
`tests/test_casebook.py` masks the names and texts and checks it, for
every set of documents a player could hold. Setting "on post from 2200 to
0600" beside "Level 107, 0310, through, down" is the player's work.

**In the documents' own words.** A line is not a paraphrase. The writers in
`data/silo/cases.py` compose each document out of a phrase they keep on
the clue (`Clue.quote`) - "on post from 2200 to 0600", "home at three in
the morning", the gate log's entry either side of the name - and the
casebook repeats that phrase, so the two cannot drift. The test splits
every notebook line into its times, levels and claims and finds each one
in the text of a document of its kind that names its person, over forty
seeds of every lie shape and thirty of the shipped corpus.

The motive is the file's own phrase too (`cases.motive_of`, which writes
the file). On a version 3 corpus the file names only those with a grudge
or a debt against the victim, citing the event, so the notebook gives a
motive line only to them and `SUSPECTS` lists them and nobody else - the
persons of interest as the file has them - with the event's title as the
motive's few words.

**Derived, never kept.** `cases.casebook` turns the clue table into rows
in the image: who, what kind of line, its text, and the flag the
document's rule already sets when it is picked up (`libworld.Note`). The
device reads those flags out of `FLAGS`, so the casebook adds no overlay
byte and a save file is what it was; `World.stamp` does not see it either.

**Taken, not read; documents, not testimony.** A document's flag is set
when it is picked up, so a document read where it lies and left is not in
the notebook, and a door's testimony comes off the card with nothing to
record that it was heard - covering either needs overlay this was asked
not to spend. And reading is free here in a way it is not elsewhere: a
document taken and never `READ` is summarised by `NOTES` all the same, and
`READ` costs a turn where `NOTES` costs none, so the notebook is a way to
read without the clock knowing.

**No pager.** The longest `NOTES` a case makes is about two dozen lines
wrapped at 76 columns - case 7's is 22 - which a 25-line screen only just
holds. A `-- more --` would wait on `MOS_GETKEY`, the same call the line
editor reads with, and a scripted player (the emulator's input, the
detective) would have its next command eaten by it, so it waits for a
hardware session to say whether the screen needs it.

| case 7, after the walkthrough, every clue held | instructions | card bytes |
|---|---:|---:|
| `notes`, six people and twelve lines under them | 42,030 | 0 |
| `suspects`, five lines | 20,891 | 0 |

`CASE7.bin` went from 366,899 bytes to 368,233: 1,334 bytes for the
routines, twelve rows of nine bytes and their text. A plain move pays one
jump more in the dispatcher and still reads nothing.

## An interview, not a lookup

```
> go to lisa v. morris
...
> ask 1000a about the night
'Where I was that night is written down,' says Lisa V. Morris. 'Find it, and
you will not need me to tell you.'

> go to sheriff's office
...
> take roster
...
> go to it
...
> take log
...
> go to lisa v. morris
...
> ask lisa morris about the night
'You asked me that already.' 'I was on post from 2200 to 0600,' says Lisa V.
Morris. 'It is on the duty list.'

> ask 1000a about brittney t. crawford
'Brittney T. Crawford? We were neighbours.' says Lisa V. Morris.

> show log to 1000a
Lisa V. Morris reads the entry twice. 'Level 107, 0310, through, down. No
return logged before 0600. A gate log says who went through a gate. It does
not say why.'

> show roster to lisa morris
Lisa V. Morris finds their own name on the duty list. 'On post from 2200 to
0600. The dispatcher signed it, not me.'
```

A door's testimony answers from the records, is true or "I don't know",
and never changes. The people a case names now answer some things out of
the image first, at their door, by door word or by name: where they were
on the night, what they were to the victim, and what they make of a
document held up to them with `SHOW <thing> TO <person>`. A question asked
twice is answered "You asked me that already", and the same answer.
`libinterview.py` is the reference and `buildinterview.py` the device.

**Nothing said at a door tells the player more than the documents in their
hands.** That is the whole design, and it is checked rather than hoped:

- *The night* is the person's claim in their alibi document's own words
  (`Clue.quote`, the phrase the casebook repeats) - but only once that
  document has been picked up. Before it, everybody says the same thing:
  that it is written down somewhere. Said aloud from the start it would
  have been an oracle: in the presence shape the killer's claim is a
  statement to the deputy that nobody else made, "home asleep at 0300"
  against the innocents' "home at three in the morning", and asking the
  circle in turn would have found the one who said it differently.
- *A document shown* is answered in one form of words for its kind -
  `cases.SHOWN_LINES`, the duty list's, the gate log's, the rota's -
  filled with the person's name and the document's quote, by everybody it
  names; anybody it does not name hands it back (`NOT_MINE`). Whether a
  document names somebody is on its face, so the reply is fixed by what
  the player already holds. The killer shown the gate log deflects - "A
  gate log says who went through a gate. It does not say why." - in words
  an innocent named in a gate log would say. Nothing admits anything; the
  confession is the accusation's.
- A document must be carried to be shown, so the killer can only be
  confronted with the breaking document once the player has found it.
- *The victim* is the relation, which the card's testimony says too.

`cases._check_interview` is the proof's half for this, run on every case
built: every answer with names, quotes and relations masked is one form of
words for its question and document kind, killer and innocent alike, and
a claim is said only once the document it quotes has been held - the
gate is a flag the pickup sets and nothing clears - and never behind
another document's flag. A confession written for the killer alone, a
claim ungated, or a claim gated on the wrong document is refused.
`tests/test_interview.py` holds the replies to the same rule from the
outside, for every set of documents a player could hold in all three lie
shapes.

**`SHOW` sets a flag.** Every answer to a document that names somebody
sets a flag of its own, taken from below the clues' - so a goal can ask
for the killer confronted with the gate log, and `libplan` will walk it:
take the log, go to the door, `show log to 1000a`. `explore` follows a
`SHOW` that sets a flag, by door word, and nothing else - an answer
changes `HEARD` and nothing a rule or the goal reads - so a world with no
interview explores as it did (92,064 for the mystery). A small case world
- an office with the gate log, a landing, a ring of two doors - is 6
states without its interview and 9 with one `SHOW` that sets a flag, the
three rooms over again with the flag set, and its shortest walkthrough
is the planner's. A whole silo is past `explore`'s cap with or without
it, as it always was, and `libplan` is the instrument there. Case 7's goal is not
changed, so its walkthrough and `case7.txt` are what they were; a goal
that also wants the killer confronted is 346 commands from the planner,
inside the deadline of 396.

**Memory is a byte a person.** `HEARD`, in the overlay after `PWHERE`, has
a bit a question - the night, and each of the first seven names - so a
restore remembers what was asked. It is only there in a world with an
interview: case 7's overlay went from 89 bytes to 95, one for each of its
six names, and every other world's from what it was to what it was. The
count `C_ASKED` keeps is per topic and the same for everybody, which is
why it could not say who had been asked.

**Manner, on version 3.** A suspect's temper, piety and curiosity (#141)
pick a manner by rule - the strongest of the three at level 2 or above,
temper first on a tie: curt, formal or rambling - and the manner adds a
sentence after whatever they say ("They do not open the door any wider
than that."), never a word of it. Version 1 has no traits, and its
suspects keep the plain register. The proof masks the manner's sentence
like a name.

A manner is a fact about a person, and a temper makes a grudge likelier,
so it was measured before it was believed. Over 200 cases of a version 3
corpus (`--demography 3 --seed 18`):

| | suspects | plain | curt | formal | rambling |
|---|---:|---:|---:|---:|---:|
| the killer | 200 | 11% | 58% | 16% | 15% |
| the other motive-holders | 295 | 9% | 59% | 20% | 13% |
| the rest of the circle | 465 | 17% | 49% | 20% | 14% |

The killer is curt as often as anybody else the file names. A curt
manner is a little likelier in somebody with a grudge than without one,
which says "motive" and nothing more, and the file says that outright.

| case 7 (`data/silo.db`, `--demography 1 --seed 18`), standing at 1000A after the walkthrough | instructions | card bytes |
|---|---:|---:|
| `look`, for scale | 4,873 | 0 |
| `knock 1000a` | 6,175 | 0 |
| `ask 1000a about the night` | 8,398 | 0 |
| `ask lisa morris about the night` | 22,457 | 0 |
| `ask 1000a about brittney t. crawford` | 21,346 | 0 |
| `show log to 1000a` | 12,199 | 0 |
| `show log to lisa morris` | 25,105 | 0 |
| `show notice to 1000a`, which does not name her | 6,448 | 0 |

`ask 1000a about the night` was 23,081 instructions before, all of it the
parser failing to find a word called `NIGHT` before the door said nobody
answers. A name costs what it always did on top of the door. `CASE7.bin`
went from 368,233 bytes to 372,194: 26 answers of eight bytes, 2,766
bytes of their text, and the routines. A world with no interview carries
`SHOW` and its messages and none of the rest - `SILO.bin` grew 433 bytes -
and asks as it did. The walkthrough is 414,603 instructions either side
of the change, and a plain move still reads nothing.

**What it does not do.** A case's person answers at their door whatever
the hour: presence is the card's (`libpresence`), and the standalone game
has no card, so nobody is out. Pressing - asking again and again raising
the household's attention until the door stays shut for a shift - is not
here; it is new state that `explore` and the planner would both have to
carry, and is the next piece of #145. A person with no line for a question
shrugs in the standalone game, where the merged binary asks the card.
`ASK` of a `Person` in an authored world is unchanged: their dialogue has
no memory.

### A motive is a topic, a role is a place, a dead man is asked once

The file says where the documents are kept (#175), and three things were
missing from what a player could do with it.

```
> go to archivist
Judicial ...
> ask 830a about the post
'The post? That is not in the Judicial file against my name.' says Debbie Q.
Arnold.
> ask 800a about the second room
'The second room? It is in the Judicial file against my name. We shared a
flat.' says Kimberly I. Wright.
> ask tony mcknight about the night
Tony R. Mcknight is dead; ask their household.
```

**Motives are topics.** The words a motive is asked by are one fixed list,
the same in every case (`cases.MOTIVE_TOPICS`): version 1's `FLAT`, `SECOND`,
`WATER`, `POST`, `VOTE`, and the kinds of event a version 3 file cites,
`THEFT`, `DISPUTE`, `RATION`, `APPOINTMENT`, `SENDING`. They are
`World.interview_words`, one `IV_WORDS` entry each beside `NIGHT`. A case
whose file names no one to a word still answers it, so asking which motives
the circle has tells the player nothing: before the file is held every word
shrugs the same way, and after it a word nobody is tied to says what a person
the file does not tie to it says. An answer is fixed by two things the file
prints: whether it ties this person to that motive - then their relation to
the victim, said as it is at the door - or not, and whether the file has been
picked up. Two motives that begin with one word (two `Dispute in Year N`) are
one question, and whoever the file ties to either is tied to it. Nothing in it
is the killer's, so `cases._check_interview` holds the killer's masked answer
to an innocent's *for the same motive and the same tie*, over every seed
(`tests/test_places_by_role.py` reads the tie off the file's own text), and
refuses a case where a motive in the file has no word to ask it by, or where
a topic word is also a surname, a door's mark or a document (`World.check`
refuses the first two as well: a topic is read first, so it would shadow them).
A topic is not a bit of `HEARD`: asked twice it says the same again.

**Roles are places.** `GO TO ARCHIVE` or `ARCHIVIST` is Judicial,
`QUARTERMASTER` Supply, `DEPUTY` the Sheriff's Office, and `GATE` is IT, where
the gate log is kept - and, once the log is held, the level the log names
(`Role.flag`). A role is one word tried after a room's name and a door's mark
and before a person (`libtravel.destination`), so it is never a tie and it
cannot take a name's place. `ASK <role>` is a turn that says no one answers to
the word and what to type (`ROLELINES`); `ASK QUARTERMASTER` fits the twelve
letters a word keeps. There is no person at the archive or the quartermaster's
in a standalone case, so there is nobody to send the question to.

**The victim.** The one row the victim has is the night: asked about it, they
are dead, and the household is the one to ask. Their household's own answers
are the circle's, as ever.

None of it is overlay: the words, roles and lines are image, and
`tests/test_places_by_role.py` holds `overlay_bytes` to what it was. Tab
offers a role after `GO TO`, and a motive after `ABOUT` once the file is held.
## The clock, said aloud

```
> time
It is 0615. The next changeover is at 1400.
> wait until 1500
Time passes.
A bell rings through the stairwell: the changeover. Boots on the stair, and
the Cafeteria will be full for the next hour.
It is 1500. The next changeover is at 2200.
```

(The wait was for 1500 and said the bell that rang on the way, then waited on:
a bell changes nothing, so it stops neither a wait nor a journey.)

The silo has had a clock since #121 and shifts and presence since #135, and a
player could see none of it: no `TIME`, no `WAIT`, nothing that said a bell
had rung (#161). `libtime` is the reference and `buildtime.py` the device;
`tests/test_time.py` and `tests/test_time_fuzz.py` hold them to each other.

**Two voices, kept apart.** The narrator says only what the player perceives
and is always reliable, which fair play depends on. The Voice (#102) is a
character, unreliable by design, and nothing in this section is its.

**`TIME`** is the hour and the next changeover, off `CLOCK` through
`TIMEOFDAY`. It is not a turn, reads no card, and runs no rule. The clock
the game opens on has already ticked once, so the first prompt says 0615:
that is the clock `KNOCK` reads, which is the clock `TIME` must agree with.

**`WAIT`** is one turn: a rule pass and a tick, `LOOK` without the
description. **`WAIT UNTIL`** the changeover, an hour (`0600`, any quarter) or
a case person `is home` repeats it - the same `RULES_RUN` a step takes - and
tests the target after every tick, so it is charged exactly what waiting turn
by turn is. It stops early on a rule that prints or moves the player, the way a
`GO TO` journey stops, and ends on the time line. A bell is said and waited on. It
is never cheaper than the single waits, so every state it reaches is one they
reach: the argument `GO TO` makes, and `World.explore` likewise does not
enumerate it. `WAIT` is `LOOK` in the model; `World.step` takes `wait` and
`wait until ...` and `tests/test_time.py` holds that every one lands in a
state `explore(cycle=True)` found. `libplan.plan(world, wait=True)` waits for a
shift by the changeover rather than a `look` a turn: two waits and two looks
for a goal that wants Third Shift, against sixty-four looks.

*Home* is the rota's answer, `libpresence.scheduled`: not on shift, and not in
the Cafeteria the hour after. An errand is a hash of the person's corpus
document, which the standalone world does not hold, and which no document a
case can write says anything about either. A name is resolved as `GO TO`
resolves one (`WHO_SEEK`, with `IS HOME` trimmed off the line), for the people
in `World.names` only; one word needs the person to be known.

**The bell.** On the turn a shift changes the narrator says one line about
where the player is, derived from the room and the hour and stored nowhere:

| Where | What it says |
|---|---|
| a landing on the stair | `Boots on the stair as Second Shift goes on and First Shift comes off.` |
| the Cafeteria | `As Second Shift goes on, First Shift files in, and the Cafeteria fills.` |
| a ring with doors | `Doors close along the corridor behind Second Shift; First Shift is on its way to the Cafeteria.` |
| anywhere else | `The bell rings, and Second Shift relieves First Shift.` |

The first changeover of a game says it in full instead, and the `LESSON` byte
in the overlay records that it has, so a restore does not teach it twice.
**It names no one.** A shift is a role; the narrator may say who is about,
by shift, and never introduces a person - the sightings rule of #148. It is
narration, not a rule's print, and it changes no state, so a `GO TO` journey or
a `WAIT UNTIL` says it on the landing where it rang and walks or waits on. The
model's `GO TO` (`libtravel.go`) therefore needs no clock for it, and reaches
the state the walk on foot reaches.

**It is opt-in** (`World.bells`, `cases.BELLED`, as `sightings` is), and every
generated case opts in. A changeover falls every 32 turns, and `case7.txt`'s
walkthrough is 132 turns long: four fall inside it, at clocks 32, 64, 96 and
128, and the transcript was regenerated with them. The Cafeteria notice does
not state meal hours yet: that is a change to the document text `case7.txt`
prints.

**`WAIT UNTIL <name> IS HOME` works at that person's door and nowhere else.**
Away from it the reply is `You would have to wait at their door.`, no turn,
and the same for everybody, so it cannot be used to read a shift before the
rota is read. At the door it is the check `ASK` makes there, errands included
where the card has them, so it equals knocking every turn.

`TIME` and `WAIT` cost 1,430 bytes of binary on the 44-room test stair, the
bell 522 more and one byte of overlay. `TIME` is about 3,200 instructions, a
turn of `WAIT UNTIL` about 400, and `WAIT UNTIL THE CHANGEOVER` from the
opening 12,000. Nothing reads the card.

## Tab finishes what you know

The verbs had grown past what anyone remembers, and what each takes - a door
mark, a name, a place, a paper - is a thing the player has to read the manual
to know. The line editor now helps, and only with what the player has been
told.

```
> go to level 107, the ring
> knock <Tab><Tab>
1200A  1200B  1200C  1230A  1230B  1230C  100A  100B  100C  130A  130B  130C
200A  200B  200C  230A  230B  230C  300A  300B  ...
> accuse li<Tab><Tab>
Lisa X. Green  Linda Q. Butler  Lisa N. Moody  Lisa V. Morris
> go to sher<Tab>
> go to sheriff's office 
> dwon
I do not know the word 'DWON'.
Did you mean DOWN?
```

On the ring of Level 107 the households beside the doors are met, so a Tab
finishes them; the same `accuse li` on Level 1 offers nobody, because nothing is
beside a door and no paper held says a name.

**What a Tab draws on** is the words typed before the one begun. After no
word, the verbs. After `KNOCK` or `ACCUSE`, the door marks of this ring, the
households beside them and the names the player knows. After `ASK <x> ABOUT`,
`NIGHT` (an interview's word), the motive words (the same in every case) once the Judicial file is
held, households and known names; after `GO TO`, every room, which `GO TO`
resolves without being told anything, and the roles (`ARCHIVE`, `GATE`); after `SHOW`,
what is carried, and after `SHOW <x> TO` a person; after `TAKE` and `DROP` and
`EXAMINE`, what is lying here and what is carried. The table is
`libcomplete.CONTEXTS`; a verb a build has not got - `TIME` and `WAIT` are
#161's - is left out of it by `libcomplete.contexts`, so extending the table is
one line when the verb exists.

One match fills in, in the case the line was begun in, and a space after it.
Several fill what they share, and a second Tab lists them, two spaces apart
and wrapped at the margin, twenty and then `...` - a ring is seventy-two doors
and as many households. Anything else typed makes the next Tab a first again.
The line is wiped and redrawn the way a backspace does it: nothing here sends a
cursor key or a screen code.

**It is a fair-play surface, so it is held like one.** A name is offered under
the rule `KNOCK <surname>` already answers to (#144): the household beside a
door on this ring, a name whose door is here, or a name a held document says.
It is the same `WHO_KNOWN` on the device and `World.knows` in the reference.
`tests/test_complete.py` checks, for every set of papers a player could hold
in all three lie shapes, that nothing offered is not written in a held paper
or beside a door here, that away from a door exactly the papers' names are
offered and no more, that who did it is nothing to a Tab (the culprit swapped
for an innocent changes no offer), and that the killer is offered exactly when
an innocent is, under one rule. The issue asked that the circle not be
listed before the Judicial file is held, and it is not listed *as a circle*:
in the duty-list shape the roster and two notes name all six, and a player who
holds them has all six names in their hand, which a Tab may therefore finish.

**`?` and `WHAT`** list what is lying here, what is carried, the door marks,
the households and people about, and the names known - a section each, only if
it has anything - and say how to ask for more. **`HELP <verb>`** is that verb's
forms and one example, the example built from this world's own first door and
first thing (never a person, who would be a name not yet told). **A word a
letter or two off a verb** - one for a word of three or fewer, two for longer,
a swap of neighbours counting one, so `DWON` is `DOWN` - is named back after the
usual refusal. `?`, `WHAT`, `HELP` and a near miss are not a turn, and a word
nobody is near still is. **Up** puts back the last line sent from a
one-line buffer.

**Nothing is overlay and `case7.txt` is the file it was**, because scripted
input never presses Tab. `libagonio.emit_console(complete=True)` is what asks
for the keys, so the oracle and the search card are emitted as they were, and
a Tab at the archive's screen is dropped.

`libcomplete.Editor` takes the keys `READ_INPUT` takes and must print the
characters and leave the line the device does; `tests/test_complete.py` runs
random keystrokes through both, on random worlds and in random states put on
the device as saved games, as `test_names_fuzz` does for the resolver.
`AgonHost` types a Tab and an up arrow (`AGON_TAB_KEY`, `AGON_UP_KEY`), and two
keys that are not keys: `AGON_PEEK` notes the line the editor holds, `AGON_HALT`
stops the run with it half typed.

| | instructions | card bytes |
|---|---:|---:|
| `knock ` Tab, Level 107's ring: 72 marks, 72 households, six names | 31,811 | 0 |
| ... and the second Tab, which lists | 62,863 | 0 |
| `accuse l` Tab | 31,579 | 0 |
| `ask 1000a about ` Tab | 26,155 | 0 |
| `go to lev` Tab: 187 rooms | 82,921 | 0 |
| `take ` Tab | 1,216 | 0 |

A candidate costs about two hundred instructions: copied, compared, counted.
It is a key press, not a turn, and well inside what a person waits for. The
merged binary grew 4,695 bytes (12,223 to 16,918): 1.7 KB of routines, 1.5 KB
of help text, 0.6 KB of tables, 0.4 KB of buffers, and the editor's two keys.

**What only an Agon can say.** MOS's own `mos_EDITLINE` reads Tab as 0x09 and
cursor up as 0x0B (and left as 0x08, which this editor already took for a
backspace), and `mos_getkey` is assumed to hand a program the same codes.
Nobody has run this on a card: the emulator types what it is told to, so
whether those two codes arrive is the one thing it cannot confirm.

## What it does not do yet

A corpus person the world does not hold - not on this ring, not in the
case - is reachable by name only where the card is already answering;
`GO TO` them through the card's `lives_at` edge is the same walk with a
card read in front of it, and waits for a case that needs it.

No daemons, no containers, no ranking. No screen mode and no status line:
`PRWRAP` decides where a line ends, and nothing here has ever told the
terminal anything.

People are still not `Thing`s and cannot be: `where[]` is a byte apiece, which
would turn a 13-byte save into 10 KB. They stay on the card and are reached
through the objects that name them.

`libworld.Person` does not change that arithmetic and is not an attempt to.
A `Person` is an authored character with lines written for them, and four of
them cost four bytes of overlay; the corpus's ten thousand are records, and
they stay on the card where they can be read and not carried. The two are
different kinds of thing that the word "person" happens to cover, and the
resident one is bounded by how much dialogue anybody writes rather than by how
large the silo is.

Attention is not shown to the player. It moves the world and the player infers
it from boots on the stair, which is the right register for this fiction and
is also the reason there is no status line to put it on.

`C_ASKED` tests a topic against zero. The count is stored, because the byte is
spent either way and a threshold opcode would want it already there, but
nothing exposes it — "asked three times" is one `cp` away and has not been
needed. It is a count a topic, not a person: the interview's memory is
`HEARD`, a bit a question a person.

The state search grows with the flags a world actually uses, and `explore`
raises rather than guesses when it passes 200,000 states. Three hundred rooms
would want a different instrument; six and four people want this one.

Those are what is left of #62's second scope.
