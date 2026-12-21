# Journal

## 2026-12-21

- `configs/train.yaml` passe à la montée et au cosinus (AdamW, weight decay 0,05), à la place de l'Adam
  à LR constant de l'article ; la phase 1 vérifiera ce choix sur les A40.
- Pilote SAM-Road++ sur Carhaix, seize essais de 1 024 pas sur RTX A2000 : l'optimiseur de l'article laisse quatre
  graphes vides sur cinq, la montée et le cosinus deux. Les apports de SAM-Road++ ne gagnent rien à ce budget
  (0,403 contre 0,458). Décision : comparer les deux optimiseurs en phase 1 avant de fixer la config de référence.

## 2026-12-16

- Ajout de six fiches de lecture sur la segmentation et la reconstruction des réseaux routiers.
- Conservation des mesures du pilote de Carhaix et des réglages de l'ablation couleur et miroir.
