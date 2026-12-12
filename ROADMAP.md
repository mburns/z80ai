# Roadmap: a series of fair-play mysteries on a card

Where this is going, and in what order. The target is an Interactive Fiction
set in a Silo-like community: a series of fair-play mysteries in the Golden
Age shape, an archive with a Voice that is an unreliable narrator on purpose,
and ten thousand people any of whom can be asked about - on an Agon Light
with an SD card.

The starting point was measured rather than hoped, and it said where the
effort goes. A question on the silo card is about 480,000 instructions and
4,600 card bytes; a move is 4,700 instructions and none. Neither is what a
player will feel. What they would have felt, at the start, was the
classifier being wrong one time in three on a wording it had not seen, a
world that stopped at 255 rooms, and four people to talk to. Two of those
three are now gone, and the third is the one still open.

Each item is an issue. The order is roughly dependency order; the case
generator is last because it is what the rest is for.

## Where it stands

**Case Zero is closed.** `data/silo/cases.py` draws a murder out of the
corpus by seed, proves the clues leave one suspect standing, and refuses
the case otherwise; `libplan` finds the walkthrough; `buildcard.py --case 7`
puts the whole silo and the case on the shipped card as `CASE7.bin`, 413 KB,
and plays it. `tests/transcripts/case7.txt` pins every word of it.

    200 seeds built, none refused, circle 4.8, the spouse guilty 5% of the time
    132 commands, 414,538 instructions, 1,949 card bytes, won
    187 rooms, 2,088 doors, 99 bytes of overlay

**Everything is emulator-verified and nothing has run on hardware.** The
surfaces a real Agon would be the first to exercise are the MOS file calls
a save and the archive log make (`tools/mostest.py`'s `WRITTEN` probe,
`FA_OPEN_APPEND`) and `CASE7.bin` itself. `tools/mostest.py` is kept
current so that one boot covers the lot; its `WRITTEN` line has no
hardware answer beside it yet.

Everything on this page that is ticked is on `main`. Shifts and presence
by schedule (#135) merged; motives (#127) are open as #141.

**Motives now narrow the circle** on version 3 (#127): a case needs two
or more suspects with a grudge or debt ever held with the victim, the
Judicial file names them all alike, and the alibis decide among them.
Version 1 still gives everybody a motive. **The next thing** is putting
the secrets (`data/silo/motives.py`) into a case, for the Voice's seals.

## Engine

- [x] **A clock the world can read** - `C_TURN` and a deadline the solver
      can be held to; then the time of day off it, `C_SHIFT`, and presence
      by schedule for the corpus's ten thousand, so a household is out when
      its door is asked during its shift. [#101](../../issues/101)
- [x] **The Voice acts** - `A_SEAL`, `A_UNSEAL`, `A_ALTER`, `A_TRUTH`, and
      rules that read what it has done; the mystery seals a record and
      rewrites another. [#102](../../issues/102)
- [ ] **The Voice hedges** - the margin between the classifier's top two,
      surfaced on the device as its tell. The rest of #102; wants the
      classifier in the binary.
- [x] **The whole silo on one byte** - a dwelling is a door on its floor's
      ring, knocked on by its number and never entered; 187 rooms and 2,088
      doors, no overlay. Paging the stair turned out not to be needed.
      [#103](../../issues/103)
- [x] **Save, restore, and a card the world writes to** - `SAVE n` and
      `RESTORE n` move the overlay in one write, neither is a turn, and the
      archive's log is the series memory: a game opens knowing what the card
      was asked before. [#104](../../issues/104)
- [x] **The archive as records** - `LOOKUP <name>` on the card: a name index
      of two 24-bit hashes a title, binary-searched, and the record printed
      from the graph with no search and no classifier. 12,904 instructions
      against a question's 465,179. [#105](../../issues/105)
- [ ] **Two subjects on the eZ80** - the second search, a `SHARED` step, a walk
      that runs twice. [#106](../../issues/106)
- [x] **Testimony from records** - `ASK <door> ABOUT <name>`: the household
      behind any door answers about any name from the graph within two hops,
      in its department's voice, or says it does not know. Nothing is written
      per person. [#107](../../issues/107)
- [ ] **The VDP is idle** - status line, the stair, the wall screen, sound.
      [#111](../../issues/111)

## Tooling

- [x] **The accusation** - `ACCUSE <person | door>`, one shot, `won` and
      `lost` as flags the goal reads. The mystery is won by accusing the
      mayor, and not by guessing. [#112](../../issues/112), first step
- [~] **Fair play at scale** - `libplan` builds a walkthrough backwards from
      the goal and steps it through the exact model: 200 rooms in under a
      second where `explore` refuses. Unique culprit and difficulty are the
      generator's, still to come. [#108](../../issues/108)
- [x] **Wordings from strangers** - `tools/wordings.py` asks a model for
      wordings in character and writes a review file. Playtest telemetry is
      the other half. [#109](../../issues/109)
- [ ] **Paperwork by the ton** - a document generator per department, and the
      Legacy as a Wikipedia subset. [#110](../../issues/110)

## Content

- [x] **The Fair Play Case Generator, version one** - `data/silo/cases.py`:
      a death this year, the circle from the views, a motive a relation, a
      duty list with one lie and the gate log that breaks it, documents
      placed down the stair, and a proof - the clues leave one suspect
      standing, and the planner reaches every clue and the accusation. Two
      hundred seeds, none refused, the spouse guilty 5% of the time; two
      suspects sharing a flat are never the killer, which is a tell.
      [#112](../../issues/112)
- [x] **The case on the card** - `buildcard.py --case 7` builds `CASE7.bin`
      over the shipped card and plays its own walkthrough; `tests/transcripts/
      case7.txt` pins every word of the first generated mystery. Case Zero,
      closed - short of a boot on hardware.
- [x] **A two-byte clock** - `C_TURN` to 65,535, a condition's argument two
      bytes in the rule table, and every generated case has a deadline
      again: seed 7's is turn 396. Open as
      [#121](../../pull/121) at the time of writing.
- [~] **A wider generator** - a second lie shape, on presence: the killer
      says they were home, and their shift's rota or the gate log says
      otherwise; even seeds take it, half of them, every alibi checked
      against the corpus's shifts. On version 3, motives that discriminate:
      traits, things, grudges and debts lived a year at a time, and a case
      whose file names two or more motive-holders in the same words, so the
      motive narrows and the alibi decides. [#127](../../issues/127)
- [ ] **The silo's economy** - SimSilo's jobs, plant, parts, farms and
      stores under `--demography 3`, as causes for incidents and ledgers
      for documents. Phase 2, jobs and home levels, is in. Phase 3, the
      plant - 86 named units, their parts and shops, and failures with a
      cause and a requisition - is in review. [#138](../../issues/138)

## How it stays honest

The habits already in the repository, kept:

- Every number beside a trivial baseline (`data/baseline.py`, the guess
  column in `data/silo/questions.py`).
- Every world checked before it is emitted, and every mystery solved by the
  state search before anybody plays it (`libworld.World.check`, `explore`).
- Every prose change seen, not asserted (`tools/transcript.py`).
- Every measurement paired over seeds when it is about the classifier
  (`tools/class_cost.py`), because three seeds could not find an 18-point
  effect.
- Hardware before a release, because CI cannot see MOS (`tools/mostest.py`).

And one to add: **the players are the dataset.** Unmatched input from a
playtest is the next dozen wordings, and it comes from strangers.
