# Programme de recherche

Lu par la skill autoresearch au début de chaque vague. Le mainteneur l'ajuste chaque matin, après
la lecture de `wiki/log.md` (feuille de route, phase 4). Objectif : le graph F1 à 5 m sur le
fold 0, mesuré par `edgerunner.evaluate` et relevé dans `results.tsv`.

**État au 2026-12-24 : une vague par session, relue par le mainteneur avant la suivante** (phase 4,
étape 1). La phase 1 a tourné à 20 000 pas sur cinq graines : elle donne le budget, le graph F1 de
référence et le seuil de bruit ci-dessous (jobs 11207, 11230, 11209, 11210 et 11211 de
`results.tsv`). Les vagues 001 et 002 ont mesuré le planning du LR ([journal](wiki/log.md)). Les
nuits en autonome attendent que `sbatch/trial.slurm` et `sbatch/check_protocol.py` soient figés.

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

   Les vagues 001 et 002 ont mesuré le planning à 20 000 pas : le cosinus porte l'essentiel du
   gain, et la montée n'ajoute que 0,004, à retester à la graine 43
   ([constat](wiki/findings/cosinus-20000-pas.md)).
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
  de `configs/data.yaml`, ce que `check_frozen.sh` ne voit pas : `sbatch/check_protocol.py` les
  compare à celles de la base, et le job d'essai échoue avant l'entraînement si l'une d'elles
  change. Un essai ne change jamais :
  - `gsd` et `patch_size` : le score porterait sur d'autres patches ;
  - `data.train_folds` : entraîner sur le fold 0, c'est apprendre la validation ;
  - `data.val_folds` : la validation de l'entraînement ne lit jamais `test` ni `ext_test` ;
  - `data.labels`, `upstream` et `neighbor_radius_m` : les cibles et le voisinage des paires
    font partie du protocole ;
  - la section `infer` (seuils, NMS) : la régler, c'est l'ajuster sur le fold qui donne le score.
- **Les réglages qui changent le calcul par pas** : `data.batch_size`,
  `trainer.accumulate_grad_batches`, `trainer.precision`. Les essais se comparent au même nombre
  de pas et au même coût. Le même contrôle les refuse.
- **Les patches du score.** `validate.py` n'est pas figé, mais le job refuse un `metrics.json`
  dont le GSD, la taille ou le nombre de patches diffère de `configs/data.yaml`.
- **`steps` et `seed`** : ceux de la vague, identiques pour tous les essais.
- **Le code du dépôt des auteurs de SAM-Road++**, qui n'a pas de licence : seul le papier sert de
  source.
- **Toute nouvelle dépendance ou nouveau poids pré-entraînés** : `uv.lock` est figé, et les
  jobs n'ont que l'env conda et le store. Autres backbones (SAM2, DINOv3) : plus tard, après accord
  du mainteneur et vérification de leur licence.
- **Les folds `test` et `ext_test`**, réservés au bilan final.

### À retester

Les pistes du [pilote SAM-Road++](wiki/experiments/pilote-samroadpp.md), mesurées sur RTX A2000
en batch de 1 et en patches de 256 px, sont à confirmer sur le cluster, à 20 000 pas :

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
| Graine commune : `seed` de chaque config | 42 (43 pour confirmer un gain) |
| Graph F1 de référence du témoin | 0,8148 (moyenne de cinq graines, 42 à 46) |
| Seuil de bruit (graph F1) | 0,0035 (calcul et usage ci-dessous) |
| Matériel | 1 nœud × 3 A40 par essai |

### Seuil de bruit : d'où il vient, à quoi il sert

**À quoi il sert.** Deux entraînements identiques, à la graine près, ne donnent pas le même graph F1.
Le seuil sépare un effet probable de ce hasard. La boucle l'utilise à deux endroits :

- **juger un essai** : son écart au témoin de la vague doit dépasser le seuil pour compter ;
- **contrôler le témoin** : s'il s'écarte du graph F1 de référence de plus que le seuil, la vague est
  invalide.

**Comment il a été obtenu** (2026-12-23), à partir des cinq graines de la config de référence, à
20 000 pas, au commit `0bc9936` :

| Graine | 42 | 43 | 44 | 45 | 46 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Job | 11207 | 11230 | 11209 | 11210 | 11211 |
| Graph F1 | 0,8159 | 0,8151 | 0,8137 | 0,8158 | 0,8134 |

1. Écart-type d'un seul run : σ = 0,0012 (0,00116).
2. Un essai et son témoin sont chacun un seul run. Le bruit de leur écart est donc σ × √2 = 0,0016.
3. Seuil : deux fois ce bruit, soit 0,0033, arrondi au-dessus à **0,0035**.

Avec σ seul comme seuil, un essai sans effet passerait environ une fois sur quatre (23 %). Avec 0,0035,
c'est environ 2 %, si le bruit est gaussien. L'ordre de grandeur seul est fiable : σ ne vient que de
cinq graines.

**Confirmer un gain.** Un essai au-dessus du seuil à la graine 42 est relancé à la graine 43, avec un
témoin à la même graine. Il n'est fusionné que si l'écart est de même signe et dépasse aussi le seuil.
La skill autoresearch en fait une vague de confirmation, la suivante, qui ne compte que les
candidats et leur témoin.

**Quand le recalculer.** Le seuil vaut pour ce budget et cette config. Le mesurer à nouveau si `steps`,
le protocole ou le matériel change.

## Plafonds

| Clé | Valeur |
| --- | --- |
| Jobs simultanés | 3 |
| Heures GPU par nuit | 10h |
| Vagues par session | 1, relue par le mainteneur avant la suivante (phase 4, étape 1) |
