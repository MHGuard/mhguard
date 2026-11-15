# The alert as the fourth component (user decision 2026-10-21): problem, text, and how the change is shown

## 1. The problem the alert answers (narrative v3, part of beat 3 "simple design")

BlindGuard decides with a fixed count: the k highest-scored agents of a graph are flagged, with k set to the number of attackers it assumes
(three of eight in its benchmarks). Two consequences follow from the rule alone, before any score is computed:
- in a normal state, when no agent is compromised, the rule still flags k agents every round — with k = 3 of 8, 37.5 % of the agents are
  false alarms by construction; a detector that is always on cannot be deployed with such a rule;
- in the real world the number of attackers is unknown, and the rule's ceiling moves with it: with eight agents the AUC a fixed-three rule can
  reach is 0.86 for one attacker, 0.92 for two, 1.00 for three and 0.88 for four, so the same score is judged on a moving scale.
MH-Guard therefore treats the alert as a component to be designed, not a protocol detail: an alert is raised when an agent's score exceeds a
threshold calibrated on clean episodes at a chosen clean false-alarm rate, with no assumption on how many agents are compromised; a decision
is withheld until the agent has authored a message.

## 2. Framing: four components

"A label-free detector of this kind has four parts: an encoder that turns an agent's messages into a representation, a corruption that
manufactures the contrastive negatives it is trained against, a scorer that measures how far a representation is from normal, and an alert
rule that turns scores into decisions. BlindGuard fixes the first three by its definition of normality and leaves the fourth to a fixed count.
MH-Guard re-fills all four: the first three determine how well compromised agents are separated, and we measure their contribution by
replacing and removing them (ablations); the fourth determines how the separation is used, and we measure it through the evaluation protocol
itself — BlindGuard's fixed-count ranking metric beside true-positive rates at a clean false-alarm rate that assumes nothing about the count."

## 3. Method paragraph (replaces L91–97 "Clean-calibrated alerts")

**Clean-calibrated alert.** BlindGuard raises an alert on the k highest-scored agents of a graph, with k set to the attacker count it assumes;
in a normal state this flags k agents regardless, and in deployment k is unknown. MH-Guard raises an alert from the score alone. For an agent
with score $s_i$ and the scores $\{s^{\mathrm{cal}}_j\}_{j=1}^{n}$ of clean agent-rounds of the same public role, taken from clean episodes of
other teams,
$$p_i=\frac{1+\sum_{j}\mathbf 1\{s^{\mathrm{cal}}_j\ge s_i\},}{n+1},\qquad a_i=\mathbf 1\{p_i\le\alpha\},$$
where $\alpha$ is the clean false-alarm rate the operator accepts (5 % or 1 % in our experiments). The threshold therefore follows from clean
behaviour of the role, the same reference the scorer uses, and the number of alerts in an episode is whatever the scores support — none in a
clean episode at rate $\alpha$, several when several agents depart from their role. An agent that has not yet authored a message receives no
score and no alert. We report the clean false-alarm rate realised on held-out clean episodes beside every true-positive rate; across every
configuration it lies within 0.049–0.056 at $\alpha$ = 5 % and 0.010–0.012 at 1 %.

## 4. How the change of the alert is shown in the results (no ablation; the protocol pair does the work)

| protocol | decision rule | metric | what it tells | BlindGuard (corrected) | frozen-embedding baseline | MH-Guard |
|---|---|---|---|---|---|---|
| fixed count (BlindGuard's) | flag the 3 highest-scored agents of each episode | top-3 AUC, recall@3 | ranking quality when the attacker count is given | .591 / .489 | .879 / .849 | .903 / .879 |
| clean-calibrated (ours) | flag when the conformal p-value ≤ α; count free | TPR per family at α = 5 % | detection when the count is unknown, at a fixed cost on clean work | .03 / .32 / .38 / .16 | .74 / .39 / .98 / .92 | .87 / .69 / .98 / .90 |
| clean-calibrated, α = 1 % | same | TPR per family | the strict operating point | .00 / .13 / .13 / .05 | .60 / .17 / .85 / .67 | .73 / .42 / .90 / .68 |
| clean state | — | realised clean false-alarm rate | the cost in normal operation | fixed count: .375 by construction; calibrated: .050 / .010 | .050 / .010 | .051 / .010 |

Reading for the paper: (i) under BlindGuard's own fixed-count protocol MH-Guard already ranks better (.90 vs .59); (ii) when the count is
unknown and the rule is clean-calibrated, BlindGuard's score detects 3–38 % of compromised agents at 5 % clean false alarms while MH-Guard
detects 69–98 %; (iii) the calibrated rule costs 5 % (or 1 %) of clean agent-rounds instead of 37.5 %, and that cost is measured, not assumed;
(iv) the fixed rule's ceiling moves with the true attacker count (0.86 / 0.92 / 1.00 / 0.88 for 1–4 of 8) — the count-free rule has no such
ceiling. Items (ii)–(iii) are the alert's contribution; (i) is the score's. The same numbers fill Table 1 (grouped by protocol) and Fig. 4(a).

Not claimed: that the conformal rule has a finite-sample guarantee under dependent agent-rounds (we report the realised rate instead); that
BlindGuard's score could not be calibrated (it can — row 2 is exactly that — but the score then exposes its weakness).

## 5. Dictionary additions

- **fixed-count alert** — BlindGuard's decision rule: the k highest-scored agents of an episode are flagged, with k the assumed number of attackers.
- **clean-calibrated alert** — MH-Guard's decision rule: an alert when the agent's conformal p-value against clean agent-rounds of its role is at most the chosen clean false-alarm rate; no attacker count assumed.
- (existing) conformal p-value, clean false-alarm rate, abstention, alert protocol with unknown attacker count.

## 6. Where it goes

Intro beat 3 (one clause: "and its alert needs the attacker count"); Method §4 paragraph above (fourth part); Experimental design: the two
protocols defined once ("fixed-count ranking" and "clean-calibrated alert"); Results: Table 1 columns grouped by protocol, Fig. 4(a) at 5 % and
1 %; one sentence on the clean-state cost (37.5 % by construction vs the measured 5 % / 1 %).

## 7. Causal reading (user question 2026-10-21): why the definition forces a fixed-count alert

Definition (normal = like my peers in this graph) → the score is relative (distance from the centre of this graph; every graph has its own
centre and spread; the score says nothing about whether the graph as a whole is normal) → two properties: (a) a clean graph always contains a
most-different agent with a high relative score, so clean and attacked episodes share no scale; (b) attackers are part of the centre, which
moves towards them as their number grows (count collapse .82 → .51) → the only decision such a score supports is a ranking cut: flag the k
most different, with k supplied from outside (the attacker count), flagging k agents even in a normal state (3 of 8 = 37.5 %) → a threshold at
a chosen clean false-alarm rate needs a reference that does not move with the graph, i.e. the clean behaviour of the role outside the graph;
the clean-calibrated alert therefore follows from MH-Guard's definition rather than being added to it. Empirical check: BlindGuard's score
under a clean-calibrated threshold detects 3–38 % of compromised agents at 5 % (MH-Guard 69–98 %). Fair statement of BlindGuard's reason:
peer comparison is self-normalising — no clean reference data to collect, portable across tasks; the cost is the relative scale, and the cost
of the relative scale is the count-dependent alert and the structural false alarms. Paper paragraph in the chat record of 2026-10-21.

"BlindGuard's score is relative: it measures how far an agent lies from the centre of its own graph, and every graph has its own centre and
spread. Such a score carries no scale shared between clean and attacked episodes — a clean graph always contains a most-different agent —
and its centre moves towards the attackers as their number grows. The only decision such a score supports is a ranking cut, which needs the
number of attackers from outside and flags that many agents even when none is compromised. A threshold at a chosen clean false-alarm rate
requires a reference that does not move with the graph; it becomes available the moment normality is defined against the clean behaviour of
the agent's role in other teams, which is why the clean-calibrated alert follows from MH-Guard's definition rather than being added to it.
Calibrating BlindGuard's own score the same way confirms the point: at 5 % clean false alarms it detects 3–38 % of compromised agents."

## 8. The false-alarm claim (user question 2026-10-21): what can be said, with the numbers behind it

What cannot be said: "MH-Guard lowers the false-alarm rate" as if it were a measured difference at a shared operating point — under the
clean-calibrated alert both detectors are held at the same clean false-alarm rate (5 % or 1 %), and the difference there is detection, not
false alarms.

What can be said, in two parts (ROC rows of seed 0, `eval_v3/ROC_ROWS_MHCORR_r0.npz`, pooled agent-rounds; negatives = agent-rounds of clean
episodes; the task-weighted OOF values of the tables differ by ≤ .02):

| family | MH-Guard TPR at 5 % / 1 % | BlindGuard TPR at 5 % / 1 % | BlindGuard TPR at the fixed-count cost (37.5 % false alarms) | false-alarm rate BlindGuard needs to match MH-Guard's TPR at 5 % |
|---|---|---|---|---|
| truth exclusion | .88 / .72 | .05 / .01 | .55 | .74 |
| role confusion | .70 / .43 | .36 / .13 | .84 | .21 |
| selective distortion | .97 / .87 | .53 / .19 | .97 | .37 |
| collusion | .90 / .67 | .22 / .04 | .85 | .45 |

1. The alert rule: BlindGuard's fixed-count rule flags three of eight agents every round, a false-alarm cost of 37.5 % in normal operation by
   construction; the clean-calibrated rule sets that cost to a chosen 5 % or 1 % and the realised rates are .049–.056 and .010–.012.
2. The score: at 5 % false alarms BlindGuard's score detects 5–53 % of compromised agents (1–19 % at 1 %); to reach MH-Guard's detection it
   would have to accept false alarms on 21–74 % of clean agent-rounds — the neighbourhood of the 37.5 % its own rule imposes. BlindGuard's
   detection exists only at high false-alarm rates; MH-Guard's exists at 5 %.

Paper sentences (Results, after the protocol pair; dictionary vocabulary):

"The calibrated alert changes what the detector costs when nothing is wrong. BlindGuard's fixed-count rule flags three of eight agents in
every round, a false-alarm rate of 37.5 % by construction; the clean-calibrated rule holds the rate at the chosen 5 % (realised 0.049–0.056)
or 1 % (0.010–0.012). At that cost BlindGuard's score detects 5–53 % of compromised agents and MH-Guard's 70–97 %; to match MH-Guard,
BlindGuard's score would have to accept false alarms on 21–74 % of clean agent-rounds, about where its own rule operates (Fig. 6). A detector
that detects only at that cost cannot stay switched on; MH-Guard delivers its detection at a false-alarm rate an operator can live with, which
is what makes it usable in deployment."

Abstract / contribution wording: "detection at a 5 % clean false-alarm rate, where BlindGuard's score detects a fraction of the attackers"
or "MH-Guard delivers its detection at a false-alarm rate twenty times lower than the one BlindGuard's fixed-count rule imposes" (37.5 % vs
≈ 1.9 %? — no: use 5 % → "seven times lower"; at 1 % → "thirty times lower"). Preferred: "at a false-alarm cost of 5 % instead of the 37.5 %
that a fixed count of three in eight imposes".
