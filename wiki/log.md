# Journal

## 2026-12-23

- Vague 001 relevée, contre le témoin 11207 (0,8159). [LR constant](experiments/001-1-lr-constant.md) :
  0,7665, soit −0,0494. [Adam sans weight decay](experiments/001-2-adam-sans-decay.md) : 0,8170, soit +0,0011,
  sous le bruit. Décision : garder la montée et le cosinus, ne rien fusionner.
- [Référence sur les A40](experiments/000-1-reference-a40.md) complétée par la graine 43 (job 11230) : moyenne
  de 0,8148, écart-type de 0,0012 sur cinq graines.

## 2026-12-22

- Vague 001 lancée, deux essais de 20 000 pas à la graine 42, un changement chacun :
  [LR constant](experiments/001-1-lr-constant.md) (scheduler, job 11233) et
  [Adam sans weight decay](experiments/001-2-adam-sans-decay.md) (optimiseur, job 11234). Témoin : job 11207,
  même commit et même graine. Scores à relever.
- [Référence sur les A40](experiments/000-1-reference-a40.md) à 20 000 pas : graph F1 moyen de 0,8147,
  écart-type de 0,0013 sur quatre graines. La graine 43 a échoué sur une panne de GPU et est relancée.

## 2026-12-21

- `configs/train.yaml` passe à la montée et au cosinus (AdamW, weight decay 0,05), à la place de l'Adam
  à LR constant de l'article ; la phase 1 vérifiera ce choix sur les A40.
- Pilote SAM-Road++ sur Carhaix, seize essais de 1 024 pas sur RTX A2000 : l'optimiseur de l'article laisse quatre
  graphes vides sur cinq, la montée et le cosinus deux. Les apports de SAM-Road++ ne gagnent rien à ce budget
  (0,403 contre 0,458). Décision : comparer les deux optimiseurs en phase 1 avant de fixer la config de référence.

## 2026-12-16

- Ajout de six fiches de lecture sur la segmentation et la reconstruction des réseaux routiers.
- Conservation des mesures du pilote de Carhaix et des réglages de l'ablation couleur et miroir.
