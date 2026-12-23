# Programme de recherche

Lu par la skill autoresearch au début de chaque vague. Le mainteneur l'ajuste chaque matin, après
la lecture de `wiki/log.md` (feuille de route, phase 4). Objectif : le graph F1 à 5 m sur le
fold 0, mesuré par `edgerunner.evaluate` et relevé dans `results.tsv`.

**État au 2026-12-23 : la boucle ne démarre pas encore.** La phase 1 a tourné à 20 000 pas sur cinq
graines : elle donne le budget, le graph F1 de référence et le seuil de bruit ci-dessous
([référence](wiki/experiments/000-1-reference-a40.md)). Il reste à fixer le plafond d'heures GPU par
nuit : d'ici là, s'arrêter et le dire, sans lancer de job.

## Direction

Un seul changement par essai, pour savoir ce qui produit l'effet. Commencer par les changements
peu coûteux et les plus probables, puis seulement les changements d'architecture. Avant de
proposer une hypothèse, lire le wiki : ne pas reprendre une technique en `status: deprecated`
sans raison nouvelle, et préférer retester une piste en confiance `low` plutôt que d'en ouvrir
une voisine.

### Axes, par ordre de priorité

1. **Recette d'optimisation** (`configs/train.yaml`, `optim` et `model`). Depuis le 2026-12-21,
   la base utilise AdamW avec une montée linéaire sur 3 % des pas, puis un cosinus jusqu'à 1 % du
   LR, un weight decay de 0,05 et l'encodeur à un dixième du LR. Au budget court du pilote
   local, l'Adam à LR constant du papier laissait quatre graphes vides sur cinq
   ([constat](wiki/findings/optimiseur-budget-court.md)). Pistes :
   - longueur de la montée (`warmup_frac`, par exemple 0,05 à 0,10) et plancher du cosinus
     (`min_lr_factor`) ;
   - weight decay (`weight_decay`) ;
   - moyenne exponentielle des poids (`ema_decay`, par exemple 0,999) ;
   - `BASE_LR` et `ENCODER_LR_FACTOR`.

   Au budget court, un planning se termine plus tôt qu'en entraînement complet : un gain de
   planning est à confirmer en entraînement complet avant d'être tenu pour acquis.
2. **Augmentations** (`data/augment.py`, sections `augment` et `data.flip`). L'effet de la
   couleur et du miroir reste à mesurer : au pilote, les graphes étaient encore vides
   ([technique couleur-miroir](wiki/techniques/couleur-miroir.md)). Autres pistes : force des
   jitters, flou, et augmentations radiométriques propres aux orthophotos (ombres, saisons).
3. **Pertes** (`models/losses.py`, `models/samroadpp.py`). Les pixels de route et surtout de
   carrefour sont minoritaires dans un patch : Dice ou Focal pour les masques, poids relatifs des
   pertes masque, carrefours et topologie, perte de squelette de type clDice.
4. **Composants de SAM-Road++** (`models/topology.py`, clés `model`). Les réglages du papier sont
   donnés à 1 m/px et convertis en mètres. Mesurer l'apport de chaque composant sur les données
   IGN : `NODE_RESAMPLING` et `RESAMPLE_RADIUS`, `EXTENDED_LINE`, `EXTEND_LENGTH`, `LINE_WIDTH`,
   `EXTEND_SAMPLES`, `LINE_SAMPLES`. Sur le pilote local, ils n'apportent rien à 1 024 pas
   (confiance `low`, [technique](wiki/techniques/apports-samroadpp.md)).
5. **Encodeur** : `FREEZE_ENCODER`, dégel progressif, puis adaptateurs (LoRA), seulement après
   les axes 1 à 4.

### Pistes exclues

- **Les chemins de `frozen.txt`.** `check_frozen.sh` refuse tout essai qui les modifie.
- **Les clés de protocole dans la config d'un essai.** `configs/train.yaml` peut écraser des clés
  de `configs/data.yaml`, et aucun contrôle ne l'empêche : `check_frozen.sh` ne voit que les
  fichiers. Un essai ne change jamais :
  - `gsd` et `patch_size` : le score porterait sur d'autres patches ;
  - `data.train_folds` : entraîner sur le fold 0, c'est apprendre la validation ;
  - `data.labels`, `upstream` et `neighbor_radius_m` : les cibles et le voisinage des paires
    font partie du protocole ;
  - la section `infer` (seuils, NMS) : la régler, c'est l'ajuster sur le fold qui donne le score.
- **Les réglages qui changent le calcul par pas** : `data.batch_size`,
  `trainer.accumulate_grad_batches`, `trainer.precision`. Les essais se comparent au même nombre
  de pas et au même coût.
- **`steps` et `seed`** : ceux de la vague, identiques pour tous les essais.
- **Le code du dépôt des auteurs de SAM-Road++**, qui n'a pas de licence : seul le papier sert de
  source.
- **Toute nouvelle dépendance ou nouveau poids pré-entraînés** : `uv.lock` est figé, et les
  jobs n'ont que l'env conda et le store. Autres backbones (SAM2, DINOv3) : plus tard, après accord
  du mainteneur et vérification de leur licence.
- **Les folds `test` et `ext_test`**, réservés au bilan final.

### À retester

Les pistes du [pilote SAM-Road++](wiki/experiments/pilote-samroadpp.md), mesurées sur RTX A2000
en batch de 1 et en patches de 256 px, sont à confirmer au budget court du cluster :

- les deux ajouts de SAM-Road++, activés ou non ensemble : aucun gain sur le pilote ;
- le déplacement des nœuds activé seulement après la montée du LR. Au début de l'entraînement,
  le masque prédit est du bruit : y déplacer les nœuds cibles pourrait expliquer les échecs
  d'apprentissage du pilote.

Les scores des pilotes ne se comparent pas à ceux du cluster (autres patches, autre matériel).

### Échecs d'apprentissage

Un essai dont l'AP route reste sous 0,15 n'a pas appris son masque de route. Lire cette
valeur, `road_ap`, dans le `metrics.json` que `collect` a vérifié
(`$DS/runs/<job_id>/metrics.json`) ; le graph F1 se lit toujours dans `results.tsv`. Un tel essai
mesure un échec d'apprentissage, pas l'effet de sa variante :

- ne pas le fusionner ;
- le noter dans le wiki comme échec d'apprentissage, sans conclure contre la variante ;
- un témoin dans ce cas invalide la vague.

Le seuil de 0,15 vient du pilote local : la phase 1 le revoit.

## Vague

| Clé | Valeur |
| --- | --- |
| Branche de recherche | `research` |
| Essais par vague (K, témoin compris) | 3 : deux hypothèses et le témoin, en une seule passe |
| Budget : `steps` de chaque config | 20 000 |
| Graine commune : `seed` de chaque config | 42 |
| Graph F1 de référence du témoin | 0,8148 (moyenne de cinq graines, 42 à 46) |
| Seuil de bruit (graph F1) | 0,0012 (écart-type entre ces cinq graines) |
| Matériel | 1 nœud × 3 A40 par essai |

## Plafonds

| Clé | Valeur |
| --- | --- |
| Jobs simultanés | 3 |
| Heures GPU par nuit | `<à fixer avec les administrateurs>` |
| Vagues par session | 1, relue par le mainteneur avant la suivante (phase 4, étape 1) |
