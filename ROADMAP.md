# ROADMAP — EdgeRunner (SAM-Road sur BD ORTHO IGN)

> **Pour l'agent qui reprend (Codex, Claude, …)** : lire ce fichier en entier avant de coder.
> À la fin de chaque checkpoint : cocher les cases, remplir le **Journal** (§7), mettre à jour
> « Reprendre ici » (§0) et le `README.md` si l'usage change.

## 0. Reprendre ici

- **Dernière mise à jour** : 2026-12-07.
- **Fait** : CP0 → CP6, CP6b (simplification : 1 YAML, Justfile, plus de wandb) et CP6c
  (bonnes pratiques : CI, pre-commit, pyright, provenance, torch cu126, licence). Validé
  **uniquement sur données synthétiques**, en local. Depuis : env conda des jobs SLURM
  (2026-12-05) et rapport d'évaluation `edgerunner.evaluate` (2026-12-06), voir §7.
- **Revue du 2026-10-29** : corrections nodata, cache raster et copies NVMe ; 36 tests CPU
  réussis, Ruff/formatage/Pyright et syntaxe Bash validés. Exécution SLURM à vérifier.
- **Modularisation du 2026-10-29** : calcul des losses, lecture raster, choix des fenêtres,
  visibilité et collate isolés ; contrats typés ; script NVMe autonome ; RNG NumPy restauré.
- **Cluster interne du 2026-10-29** (CP6d) : un `.slurm` par job, 1 nœud × 3 A40, index
  reconstruit avec les folds de road_graph_extractor (train 1–4, val 0, `test` exclu).
  Validation croisée 5 folds (CP6e) : `just cluster cv`, synthèse `cv_summary.csv`.
  Validation : 52 tests dont 12 via `just unit` ; qualité du code et syntaxe Bash validées.
- **Planifié le 2026-12-07** (revue de la recette d'entraînement, jugée trop courte) : CP8
  réécrit (planning du LR, AdamW, bf16, sélection du checkpoint sans seuil, run long), CP8b
  (augmentations couleur + miroir), CP8c (zones hors Bretagne et anciens millésimes), CP14
  (labels du masque route, second temps), remarque ajoutée en CP11.
- **CP8 et CP8b (2026-12-07)**, branche `feat/training-recipe` fusionnée dans `main` : premier
  jet écrit sans exécution, puis **validé le soir même sur le toy, sans correction** (tests,
  `just dev`, entraînement avec les poids SAM, jobs SLURM simulés en DDP à 3 rangs : voir §7).
  **Jamais lancé sur le cluster.** Jobs des premiers runs : `sbatch/train.slurm` (recette
  complète), `train_noaug.slurm` (sans augmentations), `train_ref.slurm` (référence courte).
- **EMA et comparaison des runs (2026-12-07)** : `optim.ema_decay` (EMA des poids, désactivée
  par défaut), `just compare` (runs côte à côte) et protocole d'amélioration au README
  (§ « Améliorer un entraînement »). Vérifié sur le toy, pas sur le cluster.
- **Prochain** :
  1. **Sur le cluster** (étapes de CP7, puis runs de CP8) : `setup_env.sh`, `smoke`, `dev`,
     puis `train`, `train_noaug` et `train_ref`. Reporter au §7 : it/s et mémoire des A40,
     part de pixels route / carrefours (stats smoke), scores des trois runs. Choisir ensuite
     `trainer.max_epochs` du run long (~40 h) d'après le it/s mesuré. Comparer les runs par
     `just compare` et les règles du README (§ « Améliorer un entraînement »).
  2. **CP8c** commence par l'inventaire du store interne IGN, à faire avec l'utilisateur.
  Sans accès au cluster ni au store : **CP9** (inférence sur dalle entière) sur le jeu toy.
- **Git** : branche `main` sur github.com/speillet/EdgeRunner, un commit par élément du dépôt
  (`git log --reverse --oneline` se lit comme une visite guidée). Nouveaux commits : seulement
  avec l'autorisation explicite de l'utilisateur.

Vérifier l'état en 2 minutes :

```bash
uv tool install rust-just    # ou préfixer chaque commande par : uvx --from rust-just
git submodule status         # sam_road 04b67c5 ; sam 6fdee8f
just setup                   # idempotent
just test                    # tests CPU, ruff, formatage et pyright
just toy && just dev         # exit 0
```

## 1. Règles du projet (non négociables)

1. `road_graph_extractor-main/` (gitignoré) sert **d'inspiration uniquement** : ni import, ni
   dépendance, ni copier-coller. On consomme seulement les **fichiers de données** qu'il a produits
   sur le cluster (index parquet, COG, GeoParquet BD TOPO).
2. Le code amont `third_party/sam_road` n'est **jamais modifié** : sous-classes ou réécriture
   ciblée dans `src/edgerunner/`, accès par le shim `edgerunner/_sam_road.py`.
3. Aucun commit ni push sans autorisation explicite de l'utilisateur.
4. Fichiers < 700 lignes (sinon découper). Ruff (ligne 100) + `ruff format` + pyright standard.
   Tests CPU dans `tests/`. `just test` doit passer avant tout commit : c'est ce que rejoue la CI,
   et les hooks pre-commit formatent / vérifient chaque commit.
5. Docs en français, concises. Réponses courtes à l'utilisateur ; débattre les choix structurants
   avec lui **avant** d'implémenter.
6. Cluster : aucun calcul sur le nœud de login, tout passe par `sbatch`.
7. Décisions déjà tranchées avec l'utilisateur, à ne pas rouvrir sans lui :

| Sujet | Décision |
| --- | --- |
| Résolution | GSD 0.40 m, patch 1024 px (= une fenêtre d'éval de 2048 px natifs) |
| Distances | En mètres dans Hydra, converties par `${px:m,${gsd}}` |
| Usage | Un seul `configs/train.yaml` (pas de groupes Hydra), un `data_root` à arborescence fixe, recettes `just` |
| « Emprise de la dalle » | Lire seulement la fenêtre COG + les routes de l'emprise de la dalle (+ marge) |
| Intégration sam_road | Submodule + sous-classe |
| Loggers | TensorBoard (défaut) + ClearML (`clearml=true`, rang 0, capture TB). Pas wandb (module factice) |
| Masque route | Étroit, 3 m fixe (largeur BD TOPO en option) ; keypoints = degré ≠ 2 |
| Crops sans route | Gardés ; dénominateur de la loss topo clampé à 1 |
| Planning du LR (2026-12-07) | Montée linéaire puis cosinus, en pas, calés sur `trainer.max_epochs` (remplace `lr_milestones`) ; AdamW ; `bf16-mixed` |
| Augmentations (2026-12-07) | Entraînement seulement : rot90 + miroir (8 orientations), couleur sur GPU ; échelle plus tard |
| Données hors Bretagne (2026-12-07) | Store interne IGN ; départements d'`ext_test` hors entraînement ; anciens millésimes BD ORTHO des dalles bretonnes (même fold que la dalle) ; folds existants inchangés |
| Labels du masque route (2026-12-07) | Comparaison largeur / cibles douces / recalage reportée (CP14) |

## 2. Carte du code

| Fichier | Rôle |
| --- | --- |
| `src/edgerunner/__init__.py` | `px` (m → px) et resolver OmegaConf `${px:…}`, enregistré à l'import |
| `src/edgerunner/_sam_road.py` | Met `third_party/sam_road` (+ `/sam`) sur le `sys.path`, charge `dataset.py` / `model.py` sous des noms uniques, module `wandb` factice |
| `src/edgerunner/data/roads.py` | BD TOPO par bbox via `pyarrow.dataset` (filtres : en service, non fictif, ni sentier / escalier / bac, ni tunnel) |
| `src/edgerunner/data/labels.py` | `render_window` (masques + graphe sat2graph sur patch + marge), `WindowGraphLabeler` (`__init__` amont paramétré), `topo_labels` |
| `src/edgerunner/data/dataset.py` | Orchestration `IGNSamRoadDataset` et `make_loaders` ; réexport de `collate` |
| `src/edgerunner/data/raster.py` | Lecture de fenêtres et cache LRU des handles par processus |
| `src/edgerunner/data/sampling.py` | Grille d’éval, tirage des fenêtres et contexte RNG NumPy amont |
| `src/edgerunner/data/types.py`, `batch.py`, `transforms.py` | Contrats typés, collate, visibilité des paires et miroir des points (`mirror_points`) |
| `src/edgerunner/models/losses.py` | Losses sur tenseurs, sans SAM ni Lightning |
| `src/edgerunner/models/schedule.py` | LR par pas (`lr_factor` : montée linéaire puis cosinus), `decay_groups` (AdamW sans decay sur biais, normes, embeddings de position) ; sans SAM ni Lightning |
| `src/edgerunner/data/augment.py` | `color_jitter` : couleur d'un batch d'entraînement sur GPU (`ColorJitter` = section `augment`), pixels sans image remis à 0 ; sans SAM ni Lightning |
| `src/edgerunner/data/toy.py` | Jeu synthétique au même format que les vraies données |
| `src/edgerunner/data/index.py` | `tiles.parquet` / `windows.parquet` des COG, folds identiques à ceux de road_graph_extractor (zones, graine 0) |
| `src/edgerunner/models/sam_road.py` | `SAMRoadModule(SAMRoad)` |
| `src/edgerunner/train.py` | `@hydra.main` : construction explicite (pas de `_target_`), `build_loaders(cfg)`, `provenance(data_root)`, EMA optionnelle (`ema_callback`), score du meilleur checkpoint (`score_best`), ClearML optionnel |
| `src/edgerunner/smoke.py` | Overlays PNG, stats des labels, débit du DataLoader |
| `src/edgerunner/cv.py` | Synthèse de la validation croisée : `fold*/metrics.json` → `cv_summary.csv` (moyenne, écart-type) |
| `src/edgerunner/compare.py` | `just compare` : runs côte à côte, un par colonne (`metrics.json`, moyenne des folds d'une validation croisée, rapports `eval_*/metrics.json`) |
| `configs/train.yaml` | **La** config : `data_root`, `gsd`, `patch_size`, sections `data`, `model` (clés amont), `trainer` |
| `Justfile` | `setup`, `submodules`, `toy`, `test`, `fmt`, `dev`, `train`, `smoke`, `index`, `cv-report`, `cluster [smoke\|dev\|train\|train_noaug\|train_ref\|cv\|eval]` |
| `.github/workflows/ci.yml` | CI : `just submodules`, `uv sync --locked --extra clearml`, `just test`, hooks pre-commit |
| `.pre-commit-config.yaml` | hooks : YAML/TOML, fin de fichier, espaces, gros fichiers, ruff check + format (version de uv.lock) |
| `LICENSE`, `CITATION.cff` | MIT ; citation du dépôt + SAM-Road + Segment Anything |
| `sbatch/{smoke,dev,train,train_noaug,train_ref,cv,eval}.slurm`, `common.sh`, `stage_data.sh` | Un job SLURM par fichier (`train_noaug`, `train_ref` : le job de `train` avec d'autres réglages) ; partie commune (env, index, copie) ; copie NVMe testable séparément |

## 3. Contrats à ne pas casser

- **Batch** (`collate`) : `rgb` uint8 [B,P,P,3] · `keypoint_mask`, `road_mask` uint8 {0,1} [B,P,P]
  (le module les convertit en float dans `on_after_batch_transfer`) · `graph_points` float32
  [B,N,2] en (x, y) dans le repère du patch, complété par des zéros · `pairs` int32 [B,S,Q,2] ·
  `connected`, `valid` bool [B,S,Q] · `pixel_valid` bool [B,P,P] (image disponible) · `tile_id`, `row_off`, `col_off`, `rot`, `flip` en listes.
- **`data_root`** : `index/{tiles,windows}.parquet`, `cog/<uri>`, `bdtopo/troncon/dept=XX/`.
- **Index** : `tiles.parquet` (`tile_id`, `uri` relatif à `data_root/cog`, `fold`, `width`, `height`,
  `valid_frac`, `geometry` L93) ; `windows.parquet` (`tile_id`, `fold`, `row_off`, `col_off`,
  `size`). Les folds sont des chaînes (`"0"`…`"4"`, `test`, `ext_test`).
- **BD TOPO** : un dossier hive `dept=XX`, `geometry` en WKB, colonne struct `bbox`
  {xmin, ymin, xmax, ymax}, attributs `nature`, `largeur_de_chaussee`, `etat_de_l_objet`,
  `fictif`, `position_par_rapport_au_sol`.
- **Rotation** : image et masques avec `np.rot90(a, rot, (0, 1))` ; les points sont tournés par
  `sample_patch(…, rot_index=rot)` en amont (testé dans `test_points_follow_rotation`).
- **Miroir** (après la rotation) : image, masques et `pixel_valid` avec `a[:, ::-1]`, points
  `x → P − 1 − x` (`mirror_points`) ; paires inchangées (testé dans
  `test_points_follow_rotation_and_mirror`).

## 4. Checkpoints faits

- [x] **CP0 — Socle** : `pyproject.toml` (uv, hatchling), `.gitignore`, submodule sam_road
  (URL https forcée pour le sous-module `sam`). *Preuve* : `git submodule status`.
- [x] **CP1 — Shim sam_road + resolver** (`_sam_road.py`, resolver aujourd'hui dans `__init__.py`).
- [x] **CP2 — Labels** (`roads.py`, `labels.py`). *Preuve* : `uv run pytest tests/test_labels.py`.
- [x] **CP3 — Dataset + loaders + jeu toy**. *Preuve* : `uv run pytest tests/test_dataset.py`
  (format du batch, filtres BD TOPO, grille d'éval, GSD 0.4 vs 0.8, pickle, workers fork /
  forkserver).
- [x] **CP4 — LightningModule**. *Preuve* : `uv run pytest tests/test_model.py` (checkpoint SAM
  factice, loss topo = 0 sur un batch sans route).
- [x] **CP5 — Hydra + entraînement local**. *Preuve* : `fast_dev_run` passe ; mini-run à 1024 px,
  batch 1, loss 1.47 → 0.35 en 30 pas ; `outputs/<run>/ckpt/*.ckpt` et TensorBoard écrits
  (scalaires + image `val/masks`).
- [x] **CP6 — Outils cluster + docs** : `sbatch/train_samroad.sh` (syntaxe vérifiée par
  `bash -n`, **jamais lancé**), smoke, `README.md`.
- [x] **CP6b — Simplification** (demande de l'utilisateur : code minimaliste, facile à utiliser) :
  11 YAML → 1, DataModule → `make_loaders`, `instantiate` → construction explicite, `data_root`
  unique, Justfile, smoke dans le package, mode `smoke` du sbatch, wandb retiré.
  *Preuve* : `just test` (25 passed), `just toy && just dev`, `just smoke data_root=data/toy`.
- [x] **CP6c — Bonnes pratiques** : `.env` / `clearml.conf` ignorés ; `.python-version` 3.12 et
  `uv sync --locked` ; torch cu126 (driver des A40 non vérifié pour CUDA 13) ; pre-commit +
  `ruff format` ; pyright 0 erreur ; provenance des runs dans les hparams ; licence MIT +
  CITATION.cff ; CI GitHub Actions. *Preuve* : `just test` (26 passed), badge CI vert, checkpoint
  rechargé avec `load_from_checkpoint` et sa provenance.
- [x] **CP6d — Jobs du cluster interne** : `sbatch/{smoke,dev,train}.slurm` (1 nœud × 3 A40,
  `DS=/mnt/stores/store-DAI/…`), `sbatch/common.sh`, `edgerunner.data.index` (folds de
  road_graph_extractor reconstruits), défauts `train_folds` 1–4 / `val_folds` 0.
  *Preuve* : `just test` (54 passed) ; index = 259 dalles, 54 zones, 37 296 fenêtres comme sa
  doc, les 36 dalles de `$DS/runs/1357/eval_fold0` en fold 0 ; `train.slurm` et `smoke.slurm`
  simulés hors SLURM (faux `srun`). **Jamais soumis au vrai SLURM.**
- [x] **CP6e — Validation croisée** : `sbatch/cv.slurm` (array 0-4%2, tâche k = val sur le fold k,
  train sur les 4 autres), `metrics.json` en fin d'entraînement (meilleur checkpoint réévalué),
  `edgerunner.cv` → `cv_summary.csv`. *Preuve* : `just test` (56 passed) ; 2 tâches de
  `cv.slurm` simulées sur le toy avec un vrai entraînement court (faux `srun`, copie NVMe
  sautée) : dossiers `fold0/`, `fold1/`, `metrics.json` et synthèse corrects.

## 5. Checkpoints à venir

### CP7 — Validation sur vraies données (cluster) ⟵ PROCHAIN
- **Prérequis** : accès SLURM. Store partagé
  `$DS=/mnt/stores/store_dai/pocs/datasets/road_graph_extractor` (chemin sur le serveur de
  l'utilisateur, défaut du sbatch) : `cog/` (259 COG), `bdtopo/bretagne/troncon/`,
  `bdtopo/annot_depts/troncon/`, `annotations/`, `runs/` (DeH4R), `checkpoints/` (SAM ViT-B déposé
  le 2026-10-28). Sur les nœuds du cluster : `DS=/mnt/stores/store-DAI/pocs/datasets/road_graph_extractor`.
  **Index officiel absent** de `$DS/index/` : les jobs le reconstruisent alors dans
  `$OUT/index` (`edgerunner.data.index`, mêmes folds), et prendront l'officiel dès sa copie.
- **Déjà validé en local (2026-10-28)** sur 6 vraies dalles copiées dans `data/ign/` (5 autour de
  Rennes en train, 1 à Saint-Brieuc en val) avec un **index de test provisoire** : lecture BD TOPO
  réelle OK, overlays alignés, 109 exemples/s avec 8 workers, entraînement de 3 époques × 600
  patches (0.4 m, 1024 px, batch 1 sur A2000) sans erreur, val_loss 0.092 → 0.071. Ces 6 dalles
  sont toutes dans le fold `test` de road_graph_extractor : chiffres de mise au point seulement.
- **Étapes** :
  1. Garder le clone dans `/home` (git ne peut pas écrire sur le store), `bash sbatch/setup_env.sh`
     (env conda sur le store, sous-modules), puis soumettre par `bash sbatch/submit.sh <mode>`
     (= `just cluster <mode>`, voir README).
  2. `just cluster smoke` (1 nœud : copie NVMe puis `edgerunner.smoke`,
     overlays dans `$OUT/smoke`).
  3. Vérifier que `read_roads` lit le GeoParquet réel (écrit par DuckDB 1.5) : type de la colonne
     `geometry` (binaire ou extension Parquet GEOMETRY, gérée par `_wkb`) et présence de `bbox`.
  4. Faire relire les overlays par l'utilisateur : masques sur les routes (décalage BD TOPO d'environ
     2.5 m attendu), keypoints aux carrefours, rien sur les ponts.
  5. `just cluster dev` (1 nœud × 3 A40), puis les premiers runs de CP8 : `just cluster train`,
     `just cluster train_noaug`, `just cluster train_ref`.
- **Fini quand** : overlays validés ; débit en échantillons/s mesuré depuis le NVMe et ≥ besoin
  des GPU (3 × batch × it/s par nœud) ; taux de patchs sans route et part de pixels route /
  carrefours notés (stats smoke) ; run DEV terminé avec le code 0 ; tâche ClearML visible.
  Chiffres reportés au §7.

### CP8 — Recette d'entraînement et entraînement long
- **Constat (revue du 2026-12-07)** : avec les défauts, 10 époques × 20 000 patches font
  ~10 passages sur ~3 400 km² (folds 1–4, ~135 dalles de 25 km²) et ~17 k pas en batch 12
  (3 GPU × 4). sam_road CityScale : ~170 passages sur ~640 km², 25 k pas en batch 16. Durée
  **estimée** à 3–5 h sur 3 A40 (extrapolée des 1.65 it/s de l'A2000, **à mesurer**) pour 48 h
  de budget : on peut allonger ×5–10. Mais `lr_milestones: [9]` est en époques absolues :
  `trainer.max_epochs=50` seul garderait la chute du LR à l'époque 9 (41 époques à LR/10).
- **Planning du LR** : fonction pure dans `models/` (testée par `just unit`) qui donne un
  facteur par pas : montée linéaire sur `optim.warmup_frac` du total, puis cosinus jusqu'à
  `optim.min_lr_factor`. Total = `trainer.estimated_stepping_batches`. Branchée par `LambdaLR`
  (intervalle `step`) dans `SAMRoadModule.configure_optimizers`. Les rapports de LR des groupes
  amont (encodeur × `ENCODER_LR_FACTOR`) sont conservés. La montée compte ici : décodeur et
  TopoNet partent de zéro à `BASE_LR` 1e-3.
- **Optimiseur** : AdamW sur les groupes de `super().configure_optimizers()` (l'amont l'a en
  commentaire), `optim.weight_decay` (0.05 ; 0 = l'Adam amont), sans weight decay sur les
  paramètres `ndim ≤ 1` (biais, normes).
- **Config** : section `optim:` (`weight_decay`, `warmup_frac`, `min_lr_factor`) à la racine
  de `configs/train.yaml`, à la place de `lr_milestones` ; `trainer.precision: bf16-mixed`
  (A40 et A2000 sont des Ampere).
- **Compatibilité** : `load_checkpoint` (`models/inference.py`) repasse tous les hparams au
  constructeur : `SAMRoadModule` doit encore accepter `lr_milestones` / `lr_gamma` des anciens
  checkpoints (ignorés).
- **Sélection du checkpoint** : `val_loss` est dominée par les pixels de fond, et IoU / F1 à 0.5
  trompent tant que le modèle est peu confiant. En validation, AP sans seuil des masques route
  et carrefours (`road_ap`, `keypoint_ap` : `BinaryAveragePrecision` à seuils fixes, pixels
  valides seulement ; sous-échantillonner les pixels si c'est lent). `ModelCheckpoint` suit
  `val_select = (road_ap + keypoint_ap + topo_f1) / 3` (mode max) au lieu de `val_loss`, nom de
  fichier en conséquence. **À confirmer** : même classement que le `graph_f1` de
  `just evaluate` sur 2–3 checkpoints d'un run.
- **Évaluer aussi sur `ext_test`** (mesure de généralisation de CP8b et CP8c) : la copie NVMe
  ne prend que `bdtopo/bretagne` et `FOLDS` vaut 0–4 par défaut. Copier aussi
  `bdtopo/annot_depts/troncon` et permettre `FOLDS=ext_test` au job d'évaluation.
- **Premiers runs** (jobs du 2026-12-07, 1 nœud × 3 A40 chacun, comparés par `metrics.json`
  puis par `eval`) : `train.slurm` (recette complète, 24 époques), `train_noaug.slurm` (la même
  sans couleur ni miroir : ablation de CP8b), `train_ref.slurm` (10 époques, Adam sans weight
  decay ni montée, sans augmentation : proche de l'ancienne recette, mais en cosinus). 24
  époques ≈ une nuit selon une **estimation** (A2000 : 1.65 it/s en batch 1 ; A40 supposée
  ~3 fois plus rapide, soit 18–27 min par époque de 1 666 pas) : à remplacer par la mesure.
- **Run long** : mesurer it/s et occupation GPU sur les premières époques (CP7), puis choisir
  `trainer.max_epochs` pour ~40 h ; batch par GPU 4, puis 8 si la mémoire le permet. Une
  reprise avec la même config retrouve la même courbe de LR.
- Suivre `val_loss`, `road_ap`, `keypoint_ap`, `topo_f1`, `road_iou`, `lr-*`.
- **EMA** (`optim.ema_decay`, null par défaut ; 0.999 à essayer après le run long) :
  `EMAWeightAveraging` de Lightning, gardé sur le GPU ; validation, `val_select`, checkpoints
  (`state_dict`) et `metrics.json` sur la moyenne, poids courants gardés pour la reprise.
  *Vérifié sur le toy le 2026-12-07* (voir §7).
- **Comparer les runs** : `just compare <run…>`, règles de décision et tableau symptôme → levier
  au README (§ « Améliorer un entraînement »).
- **Fini quand** : tests du planning (montée, fin du cosinus, reprise) ; `just test` et
  `just dev` passent ; run long sans NaN, courbe de LR conforme dans TensorBoard, meilleur
  checkpoint choisi sur `val_select` ; job id, durée, it/s, scores fold 0 et `ext_test` au §7.
  *Vérifié sur le toy le 2026-12-07* : tests du planning, `just test`, `just dev`, courbe de
  LR conforme dans TensorBoard, checkpoint choisi sur `val_select`, reprise (même LR aux
  mêmes pas). Reste le cluster.
- **Piège** : si DDP signale des paramètres inutilisés (variantes `FREEZE_ENCODER`, LoRA,
  `TOPONET_VERSION`), passer `trainer.strategy=ddp_find_unused_parameters_true`.

### CP8b — Augmentations couleur et miroir
- **But** : robustesse aux autres campagnes, saisons et départements (`ext_test`).
  Aujourd'hui, seule augmentation : rot90.
- **Miroir** (dataset, CPU, entraînement seulement, juste après la rotation dans
  `IGNSamRoadDataset.__getitem__`) : à pile ou face, `np.flip(a, 1)` sur l'image, les masques
  et `pixel_valid` ; points `x → P − 1 − x`. Paires, `connected` et `valid` inchangés (ce sont
  des indices). Champ `flip` à côté de `rot` dans `Sample`, `Batch` et `collate` (contrat §3).
  Paramètre `data.flip: true`.
- **Couleur** (GPU, `on_after_batch_transfer`, seulement si `trainer.training`) : luminosité,
  contraste, saturation, teinte, gamma, flou léger, tirés par image avec
  `torchvision.transforms.v2.functional` (pas de nouvelle dépendance). Pixels sans image
  (`pixel_valid` faux) remis à 0 après coup, comme à l'inférence. Fonction pure dans
  `data/augment.py` (tenseurs, testable sans SAM ni Lightning) ; amplitudes dans une section
  `augment:` passée à `SAMRoadModule` (donc dans les hparams) ; `augment.color: false` désactive.
- **Contrôle visuel** : image TensorBoard `train/augmented` une fois par époque.
- **Échelle** (GSD aléatoire autour de 0.4 m) : plus tard, si l'ablation montre un gain.
- **Fini quand** : test des 8 orientations sur le modèle de `test_points_follow_rotation` ;
  tests de la couleur (forme, plage 0–255, nodata à 0, rien en validation) ; ablation avec /
  sans augmentations à recette CP8 égale, scores fold 0 et `ext_test` au §7.
  *Vérifié sur le toy le 2026-12-07* : tests des orientations et de la couleur, image
  `train/augmented`. Reste l'ablation : `train.slurm` contre `train_noaug.slurm`.

### CP8c — Zones hors Bretagne et anciens millésimes
- **Constat** : l'entraînement ne voit que 4 départements bretons ; `ext_test` couvre 14 autres
  départements. Les labels étant faits à la volée, ajouter des zones ne demande que des COG et
  la BD TOPO.
- **Décisions (2026-12-07)** : sources sur le store interne IGN ; départements d'`ext_test`
  exclus de l'entraînement (pour rester une vraie mesure de généralisation) ; anciens
  millésimes BD ORTHO des dalles bretonnes inclus ; folds existants strictement inchangés.
- **Étapes** :
  1. **Inventaire avec l'utilisateur** : chemins BD ORTHO du store interne (format, millésimes
     par département), BD TOPO (format, édition) ; place libre sur `/var/nvme` des nœuds et
     taille d'une dalle COG actuelle. Noter le résultat au §6.
  2. **Choix des zones avec l'utilisateur** : départements hors Bretagne et hors `ext_test`,
     choisis pour la diversité des paysages (montagne, méditerranéen, grandes cultures, forêt,
     urbain dense, littoral) ; zones en croix de 5 dalles comme road_graph_extractor. Ordre de
     grandeur : doubler la surface d'entraînement.
  3. **Fichiers** (script EdgeRunner, écrits dans un dossier à part sur le store, jamais dans
     ceux de road_graph_extractor) : COG au même profil que les existants (compression, tuiles,
     overviews, masque : relevés par `rio info` sur une dalle actuelle), nommés
     `<dept>-<année>-<x>-<y>-LA93-0M20-E080` (lu par `tile_xy` et `build_index`) ; BD TOPO
     `troncon_de_route` en GeoParquet hive `dept=XX`, colonne `bbox`
     (`to_parquet(write_covering_bbox=True)`, geopandas 1.x) et attributs lus par `roads.py`.
  4. **Index** (`edgerunner.data.index`) : premier passage identique à aujourd'hui, pour que
     les 259 dalles gardent zone et fold (test de non-régression) ; nouveaux départements dans
     un second passage, avec son propre RNG : 1 zone `test` par département, les autres en
     folds 0–4. Départements d'`ext_test` en liste explicite (aujourd'hui : tout ce qui n'est
     pas dans `BRETAGNE`). Millésimes : zones calculées sur les positions (x, y) uniques
     (aujourd'hui `by_xy` n'en garde qu'un), chaque millésime hérite du fold de sa position ;
     fenêtres d'éval seulement sur le millésime le plus récent.
  5. **Tirage** : poids `valid_frac / nombre de millésimes de la position` (les millésimes
     ajoutent des images, pas du poids géographique) ; filtre `data.depts` (null = tous) pour
     les ablations.
  6. **Copie NVMe** (`stage_data.sh`) : toutes les sources BD TOPO dans `bdtopo/troncon/`
     (partitions `dept=XX` distinctes), COG des deux racines.
- **Fini quand** : folds des 259 dalles identiques (dont les 36 de `eval_fold0`) ; overlays
  smoke validés sur 2–3 nouvelles dalles et un ancien millésime ; ablation « Bretagne seule »
  contre « Bretagne + zones + millésimes » à recette CP8 / CP8b égale, évaluée sur le fold 0
  breton (`data.depts`) et sur `ext_test`, avec scores par département dans le rapport ;
  chiffres au §7.

### CP9 — Inférence sur dalle entière (faisable en local sur le toy)
- **But** : `src/edgerunner/infer.py` (+ recette `just infer`, et une section `infer:` dans
  `configs/train.yaml` plutôt qu'un 2e YAML) : checkpoint + dalle COG → graphe
  géoréférencé L93 (GeoParquet de LineStrings) et masques en option.
- **Ne pas importer** `third_party/sam_road/inferencer.py` : il appelle `parse_args()` à l'import
  et importe des modules aux noms génériques (`model`, `dataset`, `utils`). Réécrire la boucle de
  `infer_one_img` (lignes 61–235) dans `edgerunner`, en réutilisant `graph_utils` et
  `graph_extraction.extract_graph_points`. `graph_extraction.py` importe `tcod` et
  `scikit-image` : soit les ajouter aux dépendances, soit réécrire `extract_graph_points`
  (petit : seuil + `nms_points`).
- Découpage : blocs (ex. 4096 px à 0.4 m) avec recouvrement ≥ `NEIGHBOR_RADIUS` +
  `SAMPLE_MARGIN` ; dans chaque bloc, patches de 1024 se chevauchant (le pas
  `INFER_PATCHES_PER_EDGE` amont suppose une image de 2048 : le recalculer) ; fusion des masques
  par moyenne ; points, puis topologie ; couture des blocs (dédoublonner les nœuds dans les
  recouvrements).
- Chargement : `SAMRoadModule.load_from_checkpoint(ckpt, cfg={**hparams_cfg, "SAM_CKPT_PATH": …})`,
  car le `__init__` amont recharge les poids SAM.
- **Fini quand** : sur le toy, le graphe superposé à la dalle suit la grille peinte ; test unitaire
  de la couture ; temps par dalle mesuré.

### CP10 — Métriques APLS / TOPO
- Deux échelles (décision du projet d'origine) : fenêtres de 2048 px du fold `test` pour les
  ablations ; dalle entière recousue pour les jalons.
- GT : graphe BD TOPO (mêmes filtres que `read_roads`) ; test externe = annotations
  `$DS/annotations` (polygones + `route_graph_skel` / `route_graph_snap`), fichiers seulement.
- Outils : `third_party/sam_road/*_metrics` (APLS en Go, TOPO en Python) ou APLS en Python pur.
  **Choix à débattre avec l'utilisateur.** Déjà là (2026-12-06, `edgerunner.evaluate`) : précision /
  rappel du graphe à 5 m de la BD TOPO par patch, rapport HTML et GeoPackage ; APLS / TOPO restent à faire.

### CP11 — Tirage pondéré par densité de routes (ablation)
- Poids = `valid_frac × (ε + densité)`, densité en km de route par km² et par dalle, précalculée par
  un script EdgeRunner dans un parquet à part (ne pas modifier les fichiers de road_graph_extractor).
- Option `data.density_eps: null` (paramètre de `IGNSamRoadDataset`) pour désactiver. **Fini quand** : les stats smoke montrent moins
  de patchs vides ; run d'ablation comparé à CP8.
- **Remarque (2026-12-07)** : `valid_frac` compte la mer comme image valide, donc les dalles
  côtières donnent beaucoup de patches sans route. Envisager une densité de **carrefours**
  plutôt que de km de route : la tête keypoints est la plus faible (F1 0.43 pour sam_road sur
  CityScale).

### CP12 — Pont passant exactement sur un nœud
- Limite amont : `find_crossover_points` ignore les croisements en bout de segment. Avec
  `position_par_rapport_au_sol > 0`, ajouter explicitement les intersections pont × route comme
  croisements (paramètre supplémentaire de `WindowGraphLabeler`) et ne jamais fusionner les
  nœuds pont / route arrondis au même pixel.
- **Fini quand** : un test où le pont du toy passe par un carrefour n'a ni keypoint ni paire
  connectée à travers le croisement.

### CP13 — (Optionnel) Partir des checkpoints sam_road cityscale
- HF `congrui/sam_road`, entraînés à 1 m/px avec des patches de 512. Les offsets de TopoNet sont en
  pixels bruts : à 0.4 m ils sont 2.5 fois plus grands. Mettre les offsets à l'échelle ou
  ré-entraîner TopoNet. Priorité basse.

### CP14 — Labels du masque route (second temps, après CP8 → CP8c)
- **Constat** : le décalage BD TOPO d'environ 2.5 m fait ~6 px à 0.4 m, pour un masque de 3 m
  (~7 px) : la cible ne recouvre souvent qu'à moitié la route visible, et le modèle apprend une
  carte floue et peu confiante (cohérent avec `road_iou@0.5 ≈ 0` au journal du 2026-10-28).
- **Ablations**, à recette CP8 égale : (a) `data.labels.road_width_m=null` (largeur BD TOPO,
  aucun code) ; (b) cibles douces : gaussienne de la distance à l'axe (σ ≈ 2.5 m) au lieu d'un
  trait binaire, dans `render_window` ; (c) recalage des labels par patch sur le masque prédit
  par un premier modèle (corrélation), puis réentraînement.
- Rouvre la décision « Masque route étroit 3 m » (§1) : à trancher avec l'utilisateur au vu des
  résultats.
- **Fini quand** : AP et graphe F1 des variantes comparés sur le fold 0 et `ext_test` au §7.

## 6. Pièges connus

- Le sous-module `sam` de sam_road est déclaré en SSH : forcer l'URL https après **chaque** clone
  (config git locale, non versionnée).
- Clone sans sous-modules (`git clone` sans `just submodules`) : `rsync --delete` de `submit.sh`
  vidait le sam_road de la copie, sauf les `__pycache__/` exclus, et les jobs du 2026-12-09
  (7098–7100) sont morts sur `No module named 'graph_utils'`. `submit.sh` refuse désormais de
  soumettre, et `_sam_road.py` vérifie des fichiers, plus des dossiers.
- `sam/segment_anything/predictor.py` importe `segment_anything` en absolu, donc les deux
  dossiers doivent être sur le `sys.path` (déjà fait dans `_sam_road.py`).
- `model.py` amont importe `wandb` au chargement : `sam_model()` injecte un module vide si wandb
  est absent (seule la viz amont, surchargée, l'utilise). Ne pas appeler le `validation_step` amont.
- affine ≥ 3 : utiliser `@` pour composer les transformations **et** pour les appliquer à des points.
- Workers en `forkserver` par défaut (`fork` est risqué une fois des threads pyarrow / GDAL
  lancés). Conséquences : `collate` au niveau du module, et le dataset se picke sans handles
  ouverts (`__getstate__`).
- RNG : `_check_process` réinitialise par processus (`torch.initial_seed()` + `RANK`) ;
  `sample_patch` amont est isolé par un contexte qui restaure le RNG global ; graine par index
  en éval, graines tirées du RNG du worker en train (séquence modifiée par la modularisation).
- Mémoire : sur l'A2000 locale (12 Go), seul 1024 px en batch 1 passe (avec
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). Pour le dev, utiliser 0.8 m / 512.
- Toy : le pont ne doit pas passer par les nœuds de la grille (cf. CP12).
- Avertissement Lightning « on_after_batch_transfer … LightningDataModule » : sans conséquence.
- DDP sous srun : chaque rang lance Hydra, donc fixer `hydra.run.dir=$OUT` (déjà fait dans le
  sbatch). Les clés absentes du YAML se surchargent avec `+clé=…` ; les autres avec `clé=…`.
- Paramètres de `IGNSamRoadDataset` absents du YAML (`min_valid`, `roads_cache_size`,
  `native_gsd`) : passer `+data.min_valid=0.3`, `make_loaders` les transmet au dataset.
- Ruff et pre-commit respectent le `.gitignore` : une règle non ancrée (`data/` au lieu de
  `/data/`) masquait tout `src/edgerunner/data/` au lint. Toujours ancrer les règles à la racine.
- torch est épinglé sur l'index PyTorch cu126 (`[tool.uv.sources]`). Si le driver des A40 est
  ≥ 580 (`nvidia-smi` sur un nœud), on peut passer en cu130 ; sinon ne pas retirer cet index.
- pyright ne comprend pas `rasterio.windows.Window(...)` (attrs ancienne syntaxe) : utiliser
  `Window.from_slices(rows, cols)` (voir `IGNSamRoadDataset._window`).
- `SAMRoadModule(..., provenance=...)` : la provenance est un hparam ; ne pas l'ajouter à
  `self.hparams` après coup, sinon `load_from_checkpoint` reçoit un argument inconnu.
- Recette CP8 (AdamW + LR par pas) : les checkpoints de l'ancienne recette (Adam + MultiStepLR)
  s'évaluent toujours (`lr_milestones` / `lr_gamma` acceptés et ignorés) mais ne se
  **reprennent** pas (`ckpt_path`) : groupes d'optimiseur et scheduler différents. Le planning
  se calcule sur `trainer.max_epochs` : le changer à la reprise change la courbe.
- Callback EMA (`WeightAveraging`) : après `fit`, il garde la moyenne de fin de run et
  l'échange avec les poids du modèle à chaque validation. Toute `trainer.validate(ckpt_path=…)`
  après `fit` doit d'abord le retirer de `trainer.callbacks` (`train.score_best`), sinon elle
  note la moyenne finale au lieu du checkpoint chargé. Il se crée aussi là où est le modèle à
  son `setup`, encore le CPU : `ema_callback` passe `device="cuda"` (le GPU du rang).
- GPU local de 4 Go (T600) : `just dev` (512 px) n'y passe qu'avec `data.batch_size=1`.
- Hydra refuse un `=` dans une valeur non citée : `ckpt_path=…/epoch=05-val_select=0.8234.ckpt`
  échoue (`mismatched input '='`). Reprendre depuis `last.ckpt`, ou citer la valeur :
  `'ckpt_path="…/epoch=05-val_select=0.8234.ckpt"'`.
- Toy : `topo_f1` plafonne vers 0.87 sur le fold 0 (4 patches) alors qu'il vaut 1.00 sur les
  dalles d'entraînement, apprises par cœur. Il ne dit rien d'une recette, et `val_select` y
  suit surtout son bruit : juger le toy sur `road_ap` et `keypoint_ap`.
- Proxy du cluster : ClearML a besoin de ses hôtes dans `no_proxy` ; NCCL a besoin de
  `NCCL_IB_DISABLE=1` et `NCCL_SOCKET_IFNAME=bond0` (déjà dans le sbatch).
- Cluster (2026-12-05) : un job soumis depuis `/home/SPeillet/EdgeRunner` échoue avant toute sortie
  (`common.sh: No such file or directory`, code 127) : les jobs ne lisent pas `/home`. Le store
  (CIFS, fichiers attribués à `svc_slurm`) refuse `chmod` et `utime` (EPERM) : `git clone` y échoue
  (`config.lock`), pip aussi (`setup_env.sh` ignore ces EPERM), `rsync` sans `-p`/`-t` y fonctionne,
  mais pose quand même les droits des fichiers et dossiers qu'il crée (nouveau commit, nouvelle
  branche) : contenu copié, code 23. `submit.sh` ne tolère le code 23 que si toutes ses erreurs
  sont des droits ou dates refusés.
  D'où : clone dans `/home`, env conda et copie du code (`submit.sh`) sur le store. Le cache uv
  imposé (`/envs/uv/cache`) n'est pas inscriptible : les jobs n'utilisent pas `uv sync`.

## 7. Journal (ajouter en bas, ne pas réécrire)

| Date | CP | Qui | Résumé / mesures |
| --- | --- | --- | --- |
| 2026-10-28 | CP0–CP6 | Claude (Opus) | Pipeline écrit et testé sur le toy. Dataset : 49 ms/échantillon à 1024 px (1 processus), 110 échantillons/s avec 4 workers. A2000 : 1.65 it/s en batch 1 à 1024 (16-mixed), OOM en batch 2. Repère (autres labels, DeH4R) : 67 échantillons/s depuis le NVMe contre 4 depuis CIFS avec 8 workers. |
| 2026-10-28 | CP6b | Claude (Opus) | Simplification validée : 25 tests, `just dev`, mini-run (ckpt + TB), smoke toy 148 échantillons/s avec 4 workers. |
| 2026-10-28 | CP6c | Claude (Opus) | Bonnes pratiques : CI, pre-commit, pyright, provenance, cu126, licence MIT. 6 erreurs ruff masquées par l'ancien `.gitignore` corrigées. |
| 2026-10-28 | CP7 (local) | Claude (Opus) | Vraies dalles (index de test provisoire, 6 dalles) : smoke 109 ex/s, 3 époques en 15 min à 2 it/s, val_loss 0.092 → 0.071, road_iou@0.5 encore ≈ 0 (carte de route déjà visible sous 0.5) : entraînement trop court, à prolonger sur le cluster. |
| 2026-10-29 | Revue | Codex | Exclusion des pixels sans image des losses/IoU et des extrémités topo invalides ; cache raster LRU avec fermeture ; propagation des échecs rsync parallèles. 36 tests réussis, Ruff/formatage/Pyright OK, syntaxe Bash valide ; copie simulée hors SLURM. |
| 2026-10-29 | Modularisation | Codex | Losses indépendantes de SAM/Lightning, lecture/cache raster et sampling séparés, visibilité/collate typés, RNG amont isolé et script NVMe extrait. 52 tests CPU dont 12 unitaires sans dataset/checkpoint ; Ruff, formatage, Pyright et syntaxe Bash validés. SLURM non exécuté. |
| 2026-10-29 | CP6d | Claude (Opus) | Folds de road_graph_extractor reconstruits (259 dalles, 54 zones, 37 296 fenêtres, `eval_fold0` vérifié) dans `edgerunner.data.index` ; un `.slurm` par job sur 1 nœud × 3 A40 ; jobs simulés hors SLURM. Run local de nuit sur 190 dalles arrêté (il utilisait des folds provisoires incluant le fold `test`). |
| 2026-10-29 | CP6e | Claude (Opus) | Validation croisée 5 folds en job array (2 à la fois, 1 nœud × 3 A40 par fold), score par fold (`metrics.json`) et synthèse `cv_summary.csv` ; simulée sur le toy, jamais soumise au vrai SLURM. |
| 2026-12-05 | Cluster | Copilot (Claude Opus) | Jobs soumis depuis `/home` en échec (code 127, home invisible des jobs). Env conda des jobs : `sbatch/setup_env.sh` (Python 3.12 conda-forge + versions et hashes de uv.lock via `sbatch/requirements.txt`, tenu à jour par un hook pre-commit) ; `common.sh` sans `uv sync`, refuse un env périmé, neutralise PROJ/GDAL hérités (CRS des COG dégradé sinon). Env créé en local (18 min) ; `dev.slurm` simulé hors SLURM sur GPU 4 Go : code 0 ; 58 tests. Pas encore soumis au vrai SLURM. |
| 2026-12-05 | Cluster | Copilot (Claude Opus) | `setup_env.sh` sur le vrai cluster : env conda créé sur le store, pip en échec (`chmod` EPERM sur CIFS) ; `git clone` sur le store échouerait de même. Reproduit en local (chmod/utime refusés par `LD_PRELOAD`) : pip corrigé (EPERM ignoré, métadonnées complètes), `sbatch/submit.sh` (rsync du clone `/home` vers le store, `.git` gardé pour la provenance, `.env` non copié mais exporté, garde contre `--delete` hors copie) testé de bout en bout avec un faux `sbatch` ; 59 tests. |
| 2026-12-06 | Évaluation | Copilot (Claude Opus) | `edgerunner.evaluate` (`just evaluate`, `sbatch/eval.slurm`) : checkpoint chargé sans les poids SAM du nœud d'entraînement, graphe par patch (`models/inference.py`, réécriture de `infer_one_img`), scores du graphe à tolérance, des masques et de TopoNet (`metrics.py`), report.html + figures + GeoPackage L93 (`report.py`). Revalidation finale du meilleur checkpoint retirée de TensorBoard (fausse chute des courbes). Toy (256 px, 0.8 m, 4 époques en local) : IoU route 0.678 et topo F1 0.872 identiques à la validation Lightning, graphe F1 0.933 ; sommets géoréférencés à ±1 px des routes peintes ; 72 tests, pyright 0 erreur ; `eval.slurm` simulé hors SLURM. |
| 2026-12-07 | Planification | Claude (Opus) | Revue de la recette : ~10 passages et ~17 k pas sur ~3 400 km² (sam_road CityScale : ~170 passages, 25 k pas), durée estimée 3–5 h pour 48 h de budget, `lr_milestones` en époques absolues. Décidé avec l'utilisateur : CP8 réécrit (warmup + cosinus, AdamW, bf16, sélection sur AP / topo F1, run long), CP8b (couleur + miroir), CP8c (store interne IGN, `ext_test` exclu, anciens millésimes), CP14 (labels du masque, second temps), remarque en CP11. Aucun code. |
| 2026-12-07 | CP8, CP8b (premier jet) | Claude (Opus) | Branche `feat/training-recipe`, **rien d'exécuté** (pas d'environnement) : `optim` (AdamW, montée + cosinus par pas, `models/schedule.py`), `bf16-mixed`, `road_ap` / `keypoint_ap` et `val_select` pour `ModelCheckpoint`, BD TOPO de toutes les régions copiée sur le NVMe (éval `ext_test`), `data.flip` (miroir) et `augment` (couleur sur GPU, `data/augment.py`), image `train/augmented` ; tests ajoutés (`test_schedule.py`, `test_augment.py`, miroir) jamais lancés. |
| 2026-12-07 | CP8, CP8b (toy), jobs des runs | Claude (Fable) | Premier jet validé **sans correction** : 91 tests, ruff, formatage, pyright ; `just dev` (512 px, poids SAM réels, GPU 4 Go, bf16). Toy 256 px / 0.8 m, 6 époques × 400 patches : AP route 0.57 → 0.88, AP carrefours 0.37 → 0.72, IoU route 0.76 et graphe F1 0.94 sur le fold 0 ; courbe de LR conforme, 6 groupes d'optimiseur. Jobs simulés de bout en bout hors SLURM (faux `sbatch` et `srun`, store factice, CPU) : `submit.sh`, copie NVMe, DDP à 3 rangs pour `dev`, `train`, `train_noaug`, `train_ref`, puis `eval` et une reprise (même LR aux mêmes pas). Ajouts : `sbatch/train_noaug.slurm` et `train_ref.slurm`, 24 époques dans `train.slurm`, dossier `$DS/runs/<RUN_NAME>_<job>`, `SRUN_CPUS_PER_TASK` (Slurm ≥ 22.05 : `srun` n'hérite plus de `--cpus-per-task`), part de pixels route / carrefours dans smoke (toy : 7.9 % / 0.33 %). **Non vérifié** : vrai SLURM, NCCL, mémoire et it/s des A40, lecture de la BD TOPO réelle. |
| 2026-12-07 | CP8 (EMA, comparaison) | Claude (Opus) | `optim.ema_decay` (`EMAWeightAveraging` sur le GPU, retiré avant la revalidation du meilleur checkpoint) et `just compare` (`compare.py`, filtre `numbers` sorti de `cv.py`) ; section « Améliorer un entraînement » du README (runs à comparer, règles de décision, symptôme → levier). 99 tests, ruff, formatage, pyright 0 erreur ; `just dev` avec et sans EMA en batch 1 (T600 4 Go : OOM en batch 4, même sans EMA). Toy 256 px / 0.8 m, 5 époques × 200 patches, `ema_decay=0.95` : meilleur checkpoint à l'époque 4 (`val_select` 0.755 = `metrics.json`) ; le checkpoint de l'époque 2, rechargé sans callback, redonne exactement 0.7176 (EMA dans `state_dict`, poids courants à 0.019 près) ; `just evaluate` (graphe F1 0.946) ; reprise depuis `last.ckpt` (« Found current_model_state ») ; `just compare` des deux runs. **Non vérifié** : cluster, coût en it/s de l'EMA sur A40. |
| 2026-12-15 | CP8 (runs, run long) | Claude (Opus) | Journaux du 2026-12-09 : 7095–7097 morts sur `CLEARML_API_HOST` absent, 7098–7100 sur `graph_utils` ; `train` jamais relancé. `train_ref` 7110 (10 époques, 6 h 06) : `val_select` 0.623, AP route 0.667, AP carrefours 0.210, IoU route 0.453, topo F1 0.991 (= anciens runs 5906 / 6040). `train_noaug` 7109 (24 époques, 12 h 47) : 0.639, 0.683, 0.242, 0.469, 0.992, meilleur checkpoint à la dernière époque ; 0.95 it/s sur 3 A40, ~31 min par époque, 17–24 min de démarrage ; pas de sur-apprentissage (`train_loss` ≈ `val_loss` ≈ 0.028). Décidé avec l'utilisateur : arrêt anticipé `early_stop.*` (`EarlyStopping` sur `val_loss`, patience 10, `train.py`) et 80 époques (~42 h) dans `train.slurm` et `train_noaug.slurm`. 104 tests, ruff, pyright ; toy 256 px avec `early_stop.min_delta=1` : arrêt à l'époque 1 sur 5, `metrics.json` du meilleur checkpoint. **Non vérifié** : arrêt en DDP sur le cluster. |
| 2026-12-15 | Cluster | Claude (Opus) | `train` soumis (job 9227, `CLEARML=0` : pas de `.env` sur le cluster) après un premier `submit.sh` arrêté par `rsync` en code 23 (droits des nouveaux objets git refusés par le store, contenu copié). `submit.sh` tolère désormais ce code quand toutes ses erreurs sont des droits ou dates refusés, et le signale ; toute autre erreur arrête la soumission. Test `test_submit_tolerates_only_refused_attributes` (faux `rsync` et `sbatch`, sur une copie du script) ; vraie copie du clone vers un dossier vide du store : code 23, 509 droits refusés et la ligne de résumé, rien d'autre. |
