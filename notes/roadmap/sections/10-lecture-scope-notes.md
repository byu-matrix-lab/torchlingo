## Lecture scope notes

What each session covers, the notebooks that serve it and what it sets. The decks hold the
slides; this holds the scope. A notebook's *role* is how it is used: an **activity** is run in
the session, **reading** is assigned alongside it, **homework** is the assignment's own
notebook, **reference** is offered rather than urged.

### 1. Course Overview and History of MT (F2026, 46 slides)
Weaver's 1947 letter, IBM-Georgetown, ALPAC, the evolution to NMT, hype versus reality, MT at
BYU back to Eldon Lytle in 1976. The course's rules: quizzes, assignments, AI use, grades, the
late policy and the Early Policy.
**Sets:** A1, read the syllabus and the MT history.

### 2. Translation Challenges for MT (F2026, 46 slides)
Why FAHQT is the wrong question. Ambiguity, false friends, long-distance dependencies, reference,
word order, world knowledge, morphology. Students pick their language here.
**Sets:** A2, rank the translation challenges for your language.

### 3. Introduction to Word Embeddings (F2026, 51 slides)
The distributional principle, word2vec, LSA, PMI, GloVe, contextual and multilingual embeddings.
**Notebooks:** `lecture-03-word-embeddings` (activity): does the shared multilingual space line
up across the student's languages; it produces the heat map A3 asks for.
**Sets:** A3, the multilingual embedding space.

### 4. Data Preparation for MT Training (F2026, 41 slides)
Translation memories, TMX, language codes, the 16 cleaning steps, TMX tools.
**Notebooks:** `lecture-04-tmx-cleaning` (activity): planted TMX problems, two parsers, and a
checker that names the cleaning step behind each finding; starts A4. `lecture-04-regex-refresher`
(reference): the regular expressions the cleaning steps are written in. `01-data-and-vocab`
(reference): the library's view of loading a parallel corpus.
**Sets:** A4, extract segment pairs, fix what breaks alignment, write at least three cleaning
steps, prepare 200K pairs.

### 5. Data Preparation, Part 2 (F2026, 31 slides)
The full pipeline, and Gale-Church sentence alignment: length correlation, link types, the cost
model, and where length-based alignment fails.
**Notebooks:** `lecture-05-sentence-alignment` (activity): estimates Gale and Church's parameters
on the student's language; starts A5.
**Sets:** A5, the complete pipeline over the student's Church data: two sentence-aligned files,
the corpus every later assignment consumes.

### 6. Automatic and Human MT Evaluation (F2026, 34 slides)
Human evaluation (ranking, adequacy and fluency, MQM), MTEval, BLEU from the inside, SacreBLEU,
chrF. The heaviest deck of the first half.
**Notebooks:** `lecture-06-mt-evaluation` (activity): BLEU and chrF, and BLEU's zero on short
sentences. `lecture-06-mt-evaluation-homework` (homework): the metrics on the student's own A5
data. `02-evaluating-translations` (reading): which metric to believe when they disagree.
**Sets:** A6: 500+ sentences through two MT systems, a human ranking of 50 in MTEval before any
score, SacreBLEU and chrF, and an analysis of where metrics and ranking diverge.

### 7. Research Paper Reviews; Introduction to Neural Networks (F2026, 43 slides)
An A6 debrief; data splitting, taught here because A8 is where it costs; the paper-review
assignment; neural-network foundations (the AMTA tic-tac-toe sequence with six transfer slides
to translation); TorchLingo; ln(V) as the reference point for a first training loss.
**Notebooks:** `lecture-07-toy-model` (activity): train a toy model and read its loss curve in
class; outside class, hold out a phrase of the student's choice, predict, and run a contrast;
watch a run resume from its checkpoint. `03-train-tiny-model` (reading): what a checkpoint holds.
**Sets:** A7, the notebook's report plus two sentences on what the seen/unseen gap says.

### 8a. Encoder-Decoder, and Why Attention Was Invented (F2026, 30 slides)
*8a is what you need in order to do the assignment; 8b is what the model actually is.* The
encoder-decoder and its bottleneck; attention as learned alignment, with real heatmaps; then why
a trained model comes out bad: splitting, sentence length as a memory budget, reading a loss
curve; A8 started in class.
**Notebooks:** `lecture-08a-a8-kickoff` (activity): from the student's A5 corpus to a
checkpointed training run going when class ends. `04-attention-and-alignment` (reading, Parts 1
to 7; Part 7 is where 8b starts).
**Sets:** A8: an English-to-X model on the student's data, at least 100K training pairs (all of
it if fewer), 2K validation, 2K test; the course model and settings are in "The TorchLingo
pivot" below; SacreBLEU over the whole test set; the decoding strategy stated.

### 8b. Neural MT: The Transformer (F2026 `_v4`, 24 slides shown)
Tensor shapes; the three attentions and what each is for; softmax; query, key and value, with
one attention step by hand; self-attention on a real model's maps; replacing recurrence. The
multi-head and block slides were not reached, and are taught in 8c and 9.
**Notebooks:** `lecture-08b-cross-attention` (activity): the student writes the attention step,
shown to be the trained model's in every head, then predicts and reads cross-attention against a
wrong translation. `04-attention-and-alignment` Part 7 (reading); `05-transformer-attention`
(reference): this notebook and 8c's in one worked example, without the exercises.
**Sets:** nothing; A8 is due two days later.

### 8c. Finishing the Transformer, the A8 Debrief, and the Subword Activity (F2026 `_v13`, 38 slides shown)
The by-hand solution; multi-head attention, the whole Transformer, the encoder block, the
residual stream and the decoder block; how order gets into a model with no recurrence (the
position is added to the embedding, once); deployment challenges, then pros and cons of NMT; the
A8 debrief around the capacity table; Part A of the Lecture 9 notebook, in class.
**Notebooks:** `lecture-08c-attention-heads` (activity): the student splits the projections into
heads, shown to be the model's in every encoder layer, and measures how averaging and depth blur
attention. `lecture-09-subword-tokenization` Part A (activity); `06-diagnosing-failures`
(reading): five questions to ask of a model that is not working.
**Sets:** A9.

### 9. Handling Morphology and Terminology in NMT (F2026 `_v16`, 38 slides shown)
The fixed vocabulary; morphology, one figure each for inflection, derivation, compounding and
agglutination; BPE and SentencePiece on real sentences, with the two pipelines as pseudocode;
characters; what changes in the model's shapes; terminology and getting terms into a neural
system. A pencil-and-paper "Subwords by Hand" exercise on a real 3,000-piece English and Spanish
BPE model, with its handout, is in the deck for next year or a Lecture 10 opener.
**Notebooks:** `lecture-09-subword-tokenization` (activity, and A9 itself). Part A, on a CPU:
the student writes the `<unk>` counter, trains SentencePiece on the training split, chooses the
vocabulary size with a reason, and predicts A9's BLEU; the settings go to Drive. Part B, on a GPU:
retrains with the pieces under A9's own run names and scores A8 and A9 with the same code.
`01-data-and-vocab` (reference): its vocabulary half stops at `<unk>`, where this lecture starts.
**Sets:** A9 (set at 8c): the same split as A8, the tokenizer the only change, both decoded and
scored the same way; the write-up reconciles the prediction with the result.

### 10. Overview of MT Quality Estimation (F2026 `_v2`, 37 slides shown; a redo is planned)
Evaluation against estimation, QE features and shared tasks, COMET and COMET-QE and how to read a
score; and the decoding block: greedy, beam search with a worked example, and why a comparison
must pin decoding. Taught Oct 14 from the `_v2` rebuild; Eric judged it text-heavy, out of order
and repetitive, and a redo for next year is planned around seven themes (decisions log, Oct 14;
the plan is `notes/course/lectures/Lecture 10 Redo Plan.md` in torchlingo-private).
**Notebooks:** `lecture-10-comet-install` (homework, A10): the student writes `comet_inputs`,
predicts, and scores two systems with and without a reference. `08-inference-and-beamsearch`
(reading): greedy and beam search written out, and why a comparison holds decoding fixed.
`07-real-translations` (reading): a trained model on unseen text, greedy against beam.
`lecture-10-edit-rates` (activity, from the next offering), moved here from Lecture 19 beside the
edit-rate slides (Eric, Dec 15): post-edit five outputs, count edit distance and TER, compare
with a professional, and ask what a QE model trained on HTER learns along with the number.
**Sets:** A10 (6 points): the Hugging Face setup, including the COMETKiwi license; run the
notebook end to end; three write-up questions; two papers, one read carefully and one skimmed,
which prepare Lecture 11.

### 11. LLM Judges, Sentences and Spans (F2026, taught live Wed Oct 21; planned as a recording)
Renamed from last year's "Neural Quality Estimation and Evaluation Toolkits" (Eric, Oct 20): the
COMET material it shared with Lecture 10 stays in Lecture 10. The one sentence: every judge of
translation quality, an LLM included, is a metric, and it has to be tested against people. A
review of three Lecture 10 slides; an LLM judge as a metric (GEMBA-DA); the viewer as judge on
eight Spanish-to-English TED sentences against COMET, COMET-QE and an LLM, with and without the
reference (a fluent hallucination, a wrong source); people still deciding what ships (Kocmi et al.
2021); systems against sentences (GEMBA; Sun, Guzmán and Specia 2020); xCOMET's error spans and
its sentence-level evidence; AutoMQM. Closes by introducing the final project. Quiz 11 reads GEMBA
and xCOMET, one carefully and one skimmed.
**Notebooks:** `lecture-11-comet-on-a6` (homework, A11): COMET and COMETKiwi on the student's
A6 sentences beside BLEU and chrF; the student writes `pairwise_agreement`, which counts how
often two metrics prefer the same system, sentence by sentence. Step 6 turns the same metrics on
the student's own A8 and A9 test output.
**Sets:** A11 (30 points): the default COMET model and COMETKiwi on the A6 outputs, compared
with the BLEU, chrF and human-ranking numbers already collected, and on the student's own A8 and
A9 systems, compared with A9's BLEU; one page answering the notebook's five summary questions.
Extra credit for xCOMET.

### 12. Using LLMs for MT and Expanding Context Awareness (F2025, 32 slides)
Encoder-only, decoder-only and large language models; MT with decoder-only models;
document-level and context-aware MT; dropped and ambiguous pronouns; contrastive test sets.
**Notebooks:** `lecture-12-llm-context` (homework, A12): the student writes the context/test
split and the prompt; an open chat model translates at 0, 5, 10 and 20 examples.
**Sets:** A12: a non-MT model from the Hugging Face Hub, one of Efik, Kosraean, Palauan,
Pohnpeian, Telugu or Yapese (the data folder's list, which Learning Suite now matches), BLEU
against context size, and an analysis. The deck's own slide still lists last year's languages;
fix it at the rebuild.

### 13. Introduction to Low-Resource NMT Strategies (F2025, 30 slides)
What counts as low-resource, mitigation with and without LLMs, evaluation for low-resource
languages, data sources, data augmentation. The deck's back-translation workflow is written for
OpenNMT; the notebook replaces it. Candidate home for the NLLB spotlight (Open questions).
**Notebooks:** `lecture-13-back-translation` (homework, A13): from the A9 files, the student
writes the reversal and the combination; the reverse model's training (none with NLLB), the
sampled back-translation and one retraining run for them.
**Sets:** A13: back-translation from A9, compared with A9 on BLEU, chrF and COMET, decoded
greedily and with beam, with the paired bootstrap.

### 14. Multilingual NMT and Zero-shot NMT (F2025, 23 slides)
Bilingual against multilingual, how zero-shot works, tagging, NLLB, complete MNMT, why the
Church data suits it. The notebook replaces its handout, "MNMT Guide Using OpenNMT.docx".
**Notebooks:** `lecture-14-multilingual` (homework, A14), rebuilt on fine-tuning NLLB-200 (Eric,
Oct 25: go): from the A9 split, the student chooses their language's code (borrowing one if NLLB
does not cover it) and writes the tagging and the intermingling; the library fine-tunes NLLB
both ways at once, and the scoring runs for them. `09-fine-tuning-nllb` (reading, after A14):
how much fine-tuning is enough, and what it costs, a purpose of its own (Eric, Oct 25).
**Sets:** A14: NLLB fine-tuned in both directions on A9's split, directions intermingled,
separate test sets per direction, each direction compared with NLLB off the shelf and with its
one-way model (A9; the A13 reverse model) on BLEU, chrF and COMET, decoded greedily and with
beam, with the paired bootstrap; the wrong code, and a third language (zero-shot). The Final
Project page's Path A
example grows it (Eric, Oct 24): one multilingual model over English, the student's language
and two or three others from the Church data, against the one-way A9 model, with a zero-shot
comparison between two of the others.

Lectures from 15 on were renumbered Oct 26 (Eric), one number per session; last year's numbers
are given for finding the F2025 decks.

### 15. Speech Translation (F2025 Lecture 15, rebuilt Nov 3; Wed Nov 4)
Speech is not text: what makes speech hard, how people really speak, cleaning a recognizer's
transcript; cascade against end-to-end, where a cascade's errors go, tokens for speech (VQ-VAE,
HuBERT units, codec tokens), why paired data is scarce, Whisper and SeamlessM4T, the MATRIX
Lab's low-resource speech demo and data; students write their Final Project research question.
**Sets:** nothing this term. A15, an ASR, MT and TTS pipeline on a free Azure account, is
dropped and folded into the Final Project, whose Path B names a speech-to-speech pipeline as an
example (Eric, Oct 22); its page is kept for the next offering.

### 16. Automatic Dubbing and Live Interpretation (F2025 Lecture 16, with Lecture 15's Part 3 of Nov 3; Wed Nov 18)
Speech keeps time (Eric, Nov 3: split from Lecture 15). Dubbing adds timing, length and voice
(fit the clip; Amazon 2020, Huawei 2024; ToAll and why it matters); live interpretation trades
quality for latency; simultaneous MT, when to start translating, moved here from the multimodal
lecture; following a known script (ToAll's fuzzy matcher). Lip sync is left out (Eric, Nov 3).

### 17. Multimodal NMT; then Writing the Final Project Report (F2025 Lecture 17, 42 slides, trimmed; plus last year's Lecture 21 writing slides; Mon Nov 30)
Whether visual context helps: the incongruent-image test and the MATRIX Lab's video-guided MT
paper (Sorenson and Shurtz, LREC-COLING 2024) and its ablation. The two multimodal reading
reports belong here, if their presenters move from Nov 18. Last year's logistics slides come
out. Then 15 minutes on writing, while students start their reports: Overleaf, the ACL template,
and what each section must show for the rubric, with the lab paper as the worked example.

### 18. Open Problems, and What Earlier MT Methods Teach (F2025 Lectures 19 and 20, condensed; Wed Dec 2)
No lab research segment: Eric, Nov 25, leave out the lab's current topics, so last year's Lecture 21
talks and the lab outcome go. Before neural MT (the five methods, the Vauquois triangle, transfer
rules, statistical MT, a phrase table); word alignment learned by counting, with the in-class
notebook running IBM Model 1 and setting its alignment beside attention (Eric, Nov 5); then what NMT
replaced and kept, and three open problems from the WMT25 preliminary ranking (little data, measures
we can trust, beyond the paragraph). The Och and Ney and the phrase-based reading reports belong
here. Last year's Lecture 23 closing material moves to Lecture 19 (Eric, Nov 25).

### 19. MT in Use: Applications, Jobs and Post-Editing (F2025 Lecture 22, with Lecture 18's post-editing; Mon Dec 7)
Where MT is used, the industry and jobs; about 10 minutes from last year's Lecture 18 on
post-editing as how translators now work, and how that work is measured: edits, time, and errors.
The edit-rate examples (edit distance against TER, an output that needed no edit, two one-word
edits) moved to Lecture 10, where HTER is first taught as a QE label, and the post-editing
notebook with them (Eric, Dec 15). The
post-editing reading report belongs here. Last year's Lecture 18 (HAMT vs. MAHT,
interactive and adaptive MT, the in-class activity) is not taught this term (Eric, Oct 26).
It closes with last year's Lecture 23: graduate school, careers, the prophetic statements on
translation, and student ratings (Eric, Nov 25). Final project presentations close the semester, Dec 9 and the exam slot.

**The final project** is one Learning Suite page, "Final Project", in four sections (Proposal,
Presentation, Write-up, Submission), each linked from its gradebook entry. A student takes one of
two paths: **investigate a question** (a hypothesis, and one change against a named baseline) or
**build a component** (a user, a job, and what that user does today as the baseline). Both need:
- **people and a measure:** for text output, at least three people each judge the same 100 test
  sentences against the baseline in MTEval, as in A6, beside BLEU or chrF and COMET, and the
  write-up says whether the people and the metric pick the same winner;
- **a fair test:** held out, checked for overlap the way A8 checks, and the same for every
  system;
- **where it helped and where it hurt;**
- **reproducibility:** versions, seeds and decoding settings named.

The written report and the submission are due on the last day of class, Thu Dec 10, at 11:59 pm (Eric,
Dec 4, given the uncertainty around Colab's GPUs; from Nov 25 to Dec 4, Wed Dec 9 at 10:00 am, before anyone
presented). The presentations take the last class meeting, Wed Dec 9, and the final
exam slot, Wed Dec 16, 11:00 to 14:00; attendance is required on both days, with peer feedback on every talk.
