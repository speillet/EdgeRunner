---
type: Technique
title: "Optimiseur avec montée et cosinus"
description: "AdamW avec weight decay, montée linéaire du LR puis cosinus, à la place de l'Adam à LR constant de l'article."
tags: [optimisation, samroadpp]
generated: {by: anthropic/claude-code, at: "2026-12-23T18:33:08+01:00"}
sources:
  - id: m11207
    title: "metrics.json du job 11207"
    resource: ../references/11207.json
  - id: m11233
    title: "metrics.json du job 11233"
    resource: ../references/11233.json
  - id: m11234
    title: "metrics.json du job 11234"
    resource: ../references/11234.json
  - id: m11292
    title: "metrics.json du job 11292"
    resource: ../references/11292.json
  - id: m11293
    title: "metrics.json du job 11293"
    resource: ../references/11293.json
  - id: measurements
    title: "metrics.json des seize essais du pilote SAM-Road++"
    resource: ../references/pilote-samroadpp.json
x-ar-trials: 14
x-ar-confidence: medium
---

# Principe

`optim.weight_decay=0.05`, `optim.warmup_frac=0.03` et `optim.min_lr_factor=0.01` : AdamW
sans decay sur les biais, les normes et les embeddings de position, avec une montée linéaire sur
3 % des pas, puis un cosinus jusqu'à 1 % du LR de chaque groupe. C'était la recette du pilote
SAM-Road, et celle de `configs/train.yaml` depuis le 2026-12-21. L'article utilise Adam à LR
constant, sans montée ni decay.

# Essais

- [Pilote SAM-Road++ sur Carhaix](../experiments/pilote-samroadpp.md) : avec SAM-Road++, 0,403
  de graph F1 moyen contre 0,072 avec l'optimiseur de l'article, sur cinq graines ; deux
  graphes vides contre quatre.
- [Vague 001, essai 1](../experiments/001-1-lr-constant.md) : LR constant sur les A40, à 20 000 pas : −0,0494 sans la montée
  ni le cosinus.
- [Vague 001, essai 2](../experiments/001-2-adam-sans-decay.md) : planning conservé, sans weight decay :
  +0,0011, sous le bruit.
- [Vague 002, essai 1](../experiments/002-1-montee-seule.md) : montée sans cosinus, −0,0305.
- [Vague 002, essai 2](../experiments/002-2-cosinus-seul.md) : cosinus sans montée, −0,0043.

# Effet mesuré

À 1 024 pas en batch 1, la montée et le cosinus font produire un graphe à trois graines sur cinq,
contre une sur cinq sans eux. Sans les apports de SAM-Road++, les cinq graines produisent un
graphe (0,458 en moyenne). [Optimiseur et budget court](../findings/optimiseur-budget-court.md)
[^measurements]

À 20 000 pas en batch de 12 sur les A40, le planning vaut 0,049 de graph F1 à la graine 42 : 0,8159 avec,
0,7665 à LR constant, pour un écart-type entre graines de 0,0012. [^m11207] [^m11233] Retirer le weight decay
en gardant le planning ne change rien de mesurable. [^m11234]

Le cosinus porte l'essentiel du gain : le retirer coûte 0,0305, retirer la montée 0,0043, juste au-delà du seuil
de 0,0035. [^m11292] [^m11293] [Constat](../findings/cosinus-20000-pas.md)

# À tester ensuite

- Un autre plancher du cosinus (`min_lr_factor` à 0 ou 0,05) : la décroissance est le levier principal.
- Le cosinus seul à la graine 43, contre 11230, pour confirmer que la montée sert.
- Une montée plus longue (5 à 10 % des pas), en second.

[^m11207]: [metrics.json du job 11207](../references/11207.json)
[^m11233]: [metrics.json du job 11233](../references/11233.json)
[^m11292]: [metrics.json du job 11292](../references/11292.json)
[^m11293]: [metrics.json du job 11293](../references/11293.json)
[^m11234]: [metrics.json du job 11234](../references/11234.json)
[^measurements]: [Mesures et réglages des seize essais](../references/pilote-samroadpp.json)
