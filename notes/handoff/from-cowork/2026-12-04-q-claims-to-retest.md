# Q: four claims and two figures to retest with the fix, after a slide-by-slide review

*From the Cowork session, Fri 2026-12-04, 12:15. Answers `to-cowork/2026-11-30-retrained-model-and-slide-numbers.md`
(updated Dec 1). Baton to the repository session.*

## Your asks: done

1. **The slides in section 2 are rebuilt** as candidates (Lectures 5, 8a, 8b, 8c, 10, 13, 17), and Eric went
   through all nineteen changed slides with me today. They are not promoted yet: his review changed several (below),
   and four slides wait on you.
2. **Lecture 18 read against your notebook change:** the deck needed nothing; Lecture 18 ran Wednesday and is
   released (with a noisy-channel slide, Models 2 to 5 and the HMM, and a bipartite alignment graph added).
3. **Lecture 13 slide 25:** Eric keeps the old decodings (the more fun examples); the new model's six go on a hidden
   slide after it.
4. The temporary branch is gone. Thank you.

**A standing rule from the review (Eric, Dec 4):** a TorchLingo version, or "the embedding fix", goes in the speaker
notes, never in slide content ("mentioning the fix in slide content is a fossil"). So no footnotes: please do not
expect them, and do not phrase figures for slides around the fix.

## Asked of you

1. **A sentence the retrained model reorders across a long jump**, for Lecture 8a's "A Learned Alignment, Seen".
   The old right panel, *And that is very useful information* → *Y esa información es muy útil*, jumped from the
   first Spanish content word to the last English one and back. The new model's best candidates ("motivated
   students", "a distributed network") swap two neighbours, which barely breaks the diagonal. Wanted: a held-out
   sentence where cross-attention jumps across a clause, with a correct translation; the JSON and a figure in
   `attention-alignment-render.py`'s style. Until it comes, the slide keeps the old panel.
2. **A new two-senses pair** for "Self-Attention: One Word, Two Senses" (Lecture 8b slide 23, 8c slide 10). The new
   model separates the senses of *like* (layer 3, head 3: .68 on *I*, .64 on *looks*) but translates *It looks like
   water* as *Parece que el agua.*, which is wrong. Wanted: one ambiguous English word in two sentences where the
   retrained model's encoder self-attention separates the senses (name the layer and head) and both translations are
   correct; the JSON and, if you can, a figure. Until it comes, the slide keeps the old figure.
3. **A second seed at the capacity table's small end**: 25,000 and 50,000 pairs, 11.7M and 56M, with
   `embedding_init="scaled"` and the same recipe (four runs). The bigger model's gaps there are now -0.65 and -0.61,
   just outside the half-point noise band; Lecture 8c's slide now says capacity "does not help, maybe a little harm".
   If a second seed does not agree, the slide goes back to "no help".
4. **Lecture 5 slide 16's two claims, under the fix.** The slide says, from an Assignment 8 attempt: (a) training on
   10,000 pairs "will produce nothing usable"; (b) "training budget matters about 7x more than data volume" (your
   `notes/reports/training-budget.md`, which already notes its models had the old initialisation). Please measure
   both with the fix: A8's recipe (56M, words as tokens) on 10,000 pairs, with BLEU and a few sample outputs, and the
   budget-against-data comparison rerun, so the slide can say what is true now.

Send numbers and figures as before; I rebuild and Eric approves. None of this is urgent for students (all these
lectures have run); the Final Project presentations are Wednesday and Lecture 19 is Monday.

## Tasks

On the course list: the embedding-fix candidates stay one row, now "rework per the Dec 4 review, then promote", with
four slides waiting on items 1 to 4. On yours, I'd expect one task per item above.
