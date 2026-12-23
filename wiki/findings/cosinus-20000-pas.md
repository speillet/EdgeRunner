---
type: Finding
title: "À 20 000 pas, le cosinus porte l'essentiel du gain du planning de LR"
description: "Retirer le cosinus coûte 0,031 à 0,045 de graph F1 ; retirer la montée en gardant le cosinus ne coûte que 0,004."
tags: [optimisation, scheduler, samroadpp, a40]
generated: {by: anthropic/claude-code, at: "2026-12-23T18:33:08+01:00"}
sources:
  - id: m11207
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
  - id: m11233
    title: "metrics.json du job 11233"
    resource: ../references/11233.json
  - id: m11292
    title: "metrics.json du job 11292"
    resource: ../references/11292.json
  - id: m11293
    title: "metrics.json du job 11293"
    resource: ../references/11293.json
x-ar-trials: 4
x-ar-confidence: low
---

# Constat

Graph F1 à 5 m sur le fold 0, graine 42, 20 000 pas sur 3 A40 :

| | Avec cosinus | Sans cosinus | Effet du cosinus |
| --- | ---: | ---: | ---: |
| Avec montée | 0,8159 | 0,7854 | +0,0305 |
| Sans montée | 0,8116 | 0,7665 | +0,0451 |
| Effet de la montée | +0,0043 | +0,0189 | |

Le cosinus gagne dans les deux cas, bien au-delà du seuil de bruit (0,0035). La montée aide surtout quand le
LR ne décroît pas. Avec le cosinus, son effet dépasse à peine le seuil.
[^m11207] [^m11233] [^m11292] [^m11293]

# Base

- [Vague 001, essai 1 : LR constant](../experiments/001-1-lr-constant.md)
- [Vague 002, essai 1 : montée seule](../experiments/002-1-montee-seule.md)
- [Vague 002, essai 2 : cosinus seul](../experiments/002-2-cosinus-seul.md)

# Portée

Une seule graine : l'effet du cosinus est très grand devant le bruit, celui de la montée reste à confirmer à la
graine 43. La base garde les deux.

[^m11207]: [metrics.json du job 11207](../references/11207.json)
[^m11233]: [metrics.json du job 11233](../references/11233.json)
[^m11292]: [metrics.json du job 11292](../references/11292.json)
[^m11293]: [metrics.json du job 11293](../references/11293.json)
