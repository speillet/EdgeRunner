# EdgeRunner

[![CI](https://github.com/speillet/EdgeRunner/actions/workflows/ci.yml/badge.svg)](https://github.com/speillet/EdgeRunner/actions/workflows/ci.yml)

Entraînement de [SAM-Road](https://github.com/htcr/sam_road) (CVPRW 2024) sur les orthophotos IGN
BD ORTHO (COG 0.20 m), avec des labels tirés de la BD TOPO **à la volée**. Le modèle prédit des
masques (routes, carrefours) et la topologie locale (quels points du réseau sont reliés), d'où
l'on reconstruit un graphe routier. PyTorch Lightning + Hydra.

État d'avancement et prochaines étapes : [ROADMAP.md](ROADMAP.md).

## Démarrage en 4 commandes

```bash
uv tool install rust-just   # une fois (ou : uvx --from rust-just just <recette>)
just setup                  # submodule sam_road, env Python, hooks git, checkpoint SAM ViT-B
just toy                    # jeu synthétique dans data/toy
just dev                    # 2 batchs train + val sur le toy : vérifie que tout tourne
```

## L'idée en une phrase

sam_road fournit **le modèle** ; EdgeRunner fournit **tout ce qu'il faut pour le nourrir avec des
données IGN** sans rien pré-calculer, ainsi que l'outillage (config, entraînement, cluster).

Le dépôt amont travaille sur de petites images PNG chargées en mémoire, avec un graphe
pré-calculé par image. Nos dalles font 25 000 px de côté : EdgeRunner lit seulement la fenêtre
utile du COG et les routes de la dalle, et fabrique les labels de chaque patch au moment du tirage.

## Arborescence

```text
EdgeRunner/
├── Justfile                     [ER] une recette par action : setup, toy, test, fmt, dev, train, smoke, index, cv-report, compare, cluster
├── pyproject.toml / uv.lock     [ER] paquet `edgerunner`, dépendances figées (uv), config ruff et pyright
├── .python-version              [ER] Python 3.12, le même partout (local, cluster, CI)
├── .pre-commit-config.yaml      [ER] hooks avant chaque commit (ruff, format, YAML, gros fichiers, export de uv.lock)
├── .github/workflows/ci.yml     [ER] CI : `just test` + hooks à chaque push et PR
├── configs/
│   └── train.yaml               [ER] LA config (data_root, gsd, patch, data, model, trainer)
├── src/edgerunner/              [ER] tout le code propre au projet
│   ├── __init__.py                   px(m, gsd) et resolver ${px:…} : distances en mètres → pixels
│   ├── _sam_road.py                  pont vers third_party/sam_road (imports, noms uniques, wandb vide)
│   ├── data/
│   │   ├── roads.py                  lecture BD TOPO par emprise de dalle (GeoParquet, filtres)
│   │   ├── labels.py                 masques + graphe d'un patch, cibles topo via sam_road
│   │   ├── dataset.py                orchestration du dataset et make_loaders
│   │   ├── raster.py                 lecture COG, transformations et cache LRU par processus
│   │   ├── sampling.py               fenêtres aléatoires, grille d’éval et isolation du RNG amont
│   │   ├── transforms.py             visibilité des paires topologiques, miroir des points
│   │   ├── augment.py                augmentation de couleur d'un batch (GPU, entraînement)
│   │   ├── types.py                  contrats TypedDict : Targets, Sample, Batch
│   │   ├── batch.py                  collate typé, padding des points
│   │   ├── index.py                  tiles.parquet + windows.parquet, folds de road_graph_extractor
│   │   └── toy.py                    générateur de données synthétiques au format réel
│   ├── models/
│   │   ├── losses.py                 losses sur tenseurs, sans SAM ni Lightning
│   │   ├── schedule.py               LR par pas (montée + cosinus), groupes de weight decay
│   │   ├── sam_road.py               SAMRoadModule : LightningModule hérité de SAMRoad
│   │   └── inference.py              checkpoint → masques puis graphe (nœuds + arêtes TopoNet) d'un patch
│   ├── train.py                      point d'entrée Hydra (loaders, modèle, Trainer, EMA, provenance, ClearML)
│   ├── evaluate.py                   rapport d'évaluation d'un run (just evaluate)
│   ├── metrics.py                    scores du graphe (tolérance), des masques et de la topologie
│   ├── report.py                     figures des patches, courbes et report.html
│   ├── smoke.py                      overlays PNG, stats des labels, débit du DataLoader
│   ├── cv.py                         synthèse de la validation croisée (moyenne, écart-type)
│   └── compare.py                    runs côte à côte : metrics.json et rapports d'évaluation
├── tests/                       [ER] tests CPU sur le jeu synthétique (pytest)
├── sbatch/                      [ER] jobs SLURM du cluster interne (1 nœud × 3 A40)
│   ├── smoke.slurm / dev.slurm / train.slurm   un fichier par job, lisible seul
│   ├── train_noaug.slurm / train_ref.slurm   le job de train.slurm, autres réglages (ablation, référence)
│   ├── cv.slurm                      validation croisée 5 folds (job array, 2 folds à la fois)
│   ├── eval.slurm                    rapport d'évaluation d'un run (1 GPU)
│   ├── common.sh                     commun : env conda, index, copie sur le NVMe
│   ├── stage_data.sh                 copie NVMe sur un nœud, testable sans SLURM
│   ├── setup_env.sh                  env conda des jobs (une fois, puis après chaque changement de uv.lock)
│   ├── submit.sh                     copie du code sur le store puis sbatch (les jobs ne lisent pas /home)
│   └── requirements.txt              versions et hashes de uv.lock pour l'env conda (généré par pre-commit)
├── third_party/sam_road/        [SR] submodule htcr/sam_road, figé, jamais modifié
│   ├── model.py                      réseau SAMRoad, losses, métriques, optimiseur      → utilisé
│   ├── dataset.py                    GraphLabelGenerator (cibles topo) ; SatMapDataset  → en partie
│   ├── graph_utils.py                outils de graphe (igraph, croisements, NMS, BFS)   → utilisé
│   ├── sam/segment_anything/         encodeur ViT de SAM (fork des auteurs)             → utilisé
│   ├── inferencer.py, graph_extraction.py   inférence sur grande image             → plus tard (CP9)
│   ├── cityscale_metrics/, spacenet_metrics/  APLS / TOPO                          → plus tard (CP10)
│   └── train.py, config/, utils.py, cityscale/, spacenet/   pipeline amont         → non utilisé
├── README.md, ROADMAP.md        [ER] usage ; feuille de route pour reprendre le travail
├── LICENSE, CITATION.cff        [ER] licence MIT ; comment citer (et papiers SAM-Road, SAM)
│
│   non versionnés (.gitignore) :
├── checkpoints/                 poids SAM ViT-B de Meta (téléchargés par just setup)
├── data/                        données locales (data/toy)
├── outputs/                     runs et smoke tests
└── road_graph_extractor-main/   copie de référence de l'ancien projet : inspiration seulement
```

`[ER]` = écrit pour EdgeRunner ; `[SR]` = code amont de sam_road.

## Qui fait quoi : EdgeRunner ou sam_road

| Brique | Fournie par | Détail |
| --- | --- | --- |
| Réseau (encodeur SAM ViT-B, décodeur de masques, TopoNet) | sam_road `model.py` | utilisé tel quel |
| Poids pré-entraînés de l'encodeur | Meta (SAM ViT-B) | `checkpoints/sam_vit_b_01ec64.pth` |
| Losses, métriques (IoU, F1 topo), groupes de LR | sam_road `model.py` | utilisés tels quels |
| Boucle d'entraînement Lightning | **EdgeRunner** `models/sam_road.py` | sous-classe : batch uint8 → float et couleur augmentée, loss topo sûre sans route, images TensorBoard au lieu de wandb, AP des masques pour choisir le checkpoint, AdamW avec LR par pas (montée puis cosinus) |
| Cibles topologiques (points, paires voisines, connectées ou non) | sam_road `GraphLabelGenerator.sample_patch` | **EdgeRunner** réécrit seulement son `__init__` (`WindowGraphLabeler`) : graphe local au patch, rayons en mètres |
| Outils de graphe (igraph, croisements, subdivision, NMS, BFS) | sam_road `graph_utils.py` | utilisés tels quels |
| Lecture des images (fenêtre COG à la GSD voulue) | **EdgeRunner** `data/raster.py` | sam_road charge des PNG entiers en RAM |
| Lecture des routes (BD TOPO, filtres) | **EdgeRunner** `data/roads.py` | sam_road lit un graphe pickle pré-calculé |
| Masques route / keypoints et graphe du patch | **EdgeRunner** `data/labels.py` | sam_road lit des PNG pré-calculés |
| Tirage des patches, folds, fenêtres d'éval | **EdgeRunner** `data/sampling.py` + `dataset.py` | index `tiles.parquet` / `windows.parquet` |
| Config, entrée, logs, cluster | **EdgeRunner** | Hydra + Justfile + TensorBoard/ClearML + SLURM (sam_road : argparse + YAML + wandb) |
| Index, COG, GeoParquet BD TOPO | road_graph_extractor | fichiers seulement, pas de code |

Comment le code amont est branché : [_sam_road.py](src/edgerunner/_sam_road.py) ajoute
`third_party/sam_road` (et `sam/`) au `sys.path` et charge `model.py` / `dataset.py` sous les
noms `sam_road_model` / `sam_road_dataset`. Toute adaptation se fait par **sous-classe** dans
`src/edgerunner/` : le submodule reste identique à l'amont, ce qui permet de le mettre à jour en
changeant simplement de commit.

## Parcours d'un exemple d'entraînement

```text
index/tiles.parquet ──► tirage d'une dalle (au prorata de valid_frac) et d'une fenêtre
                         │  (refusée si < 50 % de pixels valides, lu sur overview)
                         ▼
cog/<dalle>.tif ───────► lecture de la seule fenêtre, rééchantillonnée à gsd   [raster.py]
bdtopo/troncon/ ───────► routes de l'emprise de la dalle, en cache par worker  [roads.py]
                         ▼
                         render_window : patch agrandi de 64 m → masque route 3 m,
                         keypoints (degré ≠ 2), graphe {(row, col): voisins}    [labels.py]
                         ▼
                         WindowGraphLabeler.sample_patch : points + paires     [labels.py → sam_road]
                         ▼
                         rot90 et miroir aléatoires, collate → batch            [dataset.py, batch.py]
                         ▼
                         couleur aléatoire sur GPU (entraînement seulement)     [augment.py]
                         ▼
                         SAMRoadModule : SAMRoad.forward, loss masques + topo  [models → sam_road]
```

Pourquoi la marge de 64 m : une route qui sort du patch garde ses vrais voisins, donc pas de
fausse extrémité au bord, et le BFS de sam_road peut sortir du patch puis y revenir.

Les zones sans image (masque GDAL ou RVB entièrement nul) sont exclues des losses et des
IoU ; les paires topologiques dont un point tombe dans ces zones sont ignorées. Les COG
ouverts sont conservés dans un cache LRU de 32 fichiers par dataset et worker
(surcharge : `+data.raster_cache_size=16`).

En validation : fenêtres fixes de `windows.parquet`, découpées en patches, sans rotation, avec des
labels identiques d'une époque à l'autre.

## Configuration

Un seul fichier, [configs/train.yaml](configs/train.yaml). Toute clé se surcharge après la recette :
`just train data.batch_size=8 trainer.max_epochs=20`.

| Clé | Défaut | Rôle |
| --- | --- | --- |
| `data_root` | `data` | dossier des données (arborescence ci-dessous) |
| `gsd` / `patch_size` | 0.4 / 1024 | résolution vue par le modèle et taille du patch (410 m de côté) |
| `neighbor_radius_m` | 64 | rayon du voisinage topologique, et marge de dessin des labels |
| `data.train_folds` / `data.val_folds` | 1–4 / 0 | folds de `tiles.parquet` utilisés (comme les runs DeH4R) |
| `data.labels.road_width_m` | 3.0 | largeur du masque route ; `null` = largeur BD TOPO |
| `data.flip` | true | miroir aléatoire après la rotation, en entraînement (8 orientations) |
| `optim.*` | AdamW 0.05, montée 3 %, fin à 1 % | weight decay (jamais sur biais, normes, embeddings de position), part du total en montée linéaire, LR final après le cosinus ; le planning suit `trainer.max_epochs` ; `optim.ema_decay` (null) : EMA des poids (§ Améliorer un entraînement) |
| `augment.*` | 80 % des images | couleur des batchs d'entraînement : luminosité, contraste, saturation, teinte, gamma, flou ; `augment.color=false` pour couper |
| `model.*` | clés amont | config SAM-Road (LR, nombre d'échantillons topo…) ; rayons en `${px:…}` |
| `trainer.*` | 1 GPU, bf16-mixed | arguments de `lightning.Trainer` (`fast_dev_run`, `strategy`…) |
| `early_stop.*` | `val_loss`, patience 10 | arrêt du run après `patience` époques sans `val_loss` plus bas (`min_delta` : gain minimal) ; `early_stop.monitor=null` pour le couper, `val_select` avec `mode=max`. Le planning du LR reste calé sur `trainer.max_epochs` : un arrêt anticipé laisse le LR encore haut |
| `clearml` | false | `true` : tâche ClearML qui reprend les logs TensorBoard |
| `eval.*` | seuils 0.5, tolérance 5 m | évaluation (`just evaluate`) : seuils, tolérance du graphe, nombre de figures |

Les distances sont écrites en mètres et converties par `${px:m,${gsd}}`. Passer de
`gsd=0.4 patch_size=1024` à `gsd=0.8 patch_size=512` garde la même géométrie au sol.

## Recettes

| Recette | Effet |
| --- | --- |
| `just setup` | submodule (https), `uv sync --locked`, hooks pre-commit, checkpoint SAM ViT-B |
| `just toy` | jeu synthétique dans `data/toy` |
| `just test` | tous les tests CPU, ruff, formatage, pyright : exactement ce que lance la CI |
| `just unit` | calculs en mémoire, sans checkpoint SAM ni jeu de données sur disque |
| `just fmt` | formate et corrige automatiquement le code |
| `just dev [clé=valeur…]` | 2 batchs sur le toy à 0.8 m / 512 px (tient sur 12 Go) |
| `just train data_root=/data [clé=valeur…]` | entraînement |
| `just smoke data_root=/data` | overlays PNG, stats des labels, débit (`outputs/smoke`) |
| `just index <cog_dir> <out>` | index des COG avec les folds de road_graph_extractor |
| `just cv-report <dossier>` | tableau de la validation croisée : une ligne par fold, moyenne, écart-type |
| `just compare <run…> [--out f.csv]` | runs côte à côte, un par colonne : `metrics.json` puis rapports `eval_*` (§ Améliorer un entraînement) |
| `just evaluate <run ou .ckpt> [clé=valeur…]` | rapport d'évaluation : métriques, figures, graphe prédit (voir § Évaluer un modèle) |
| `just cluster [smoke\|dev\|train\|train_noaug\|train_ref\|cv\|eval] [clé=valeur…]` | `sbatch/submit.sh` : copie du code sur le store, puis job SLURM `sbatch/<mode>.slurm` ; données lues dans `$DS` (voir § Cluster) |

Sur une carte de 12 Go, 1024 px ne passe qu'en batch 1 (sinon `gsd=0.8 patch_size=512`).

## Données attendues (`data_root`)

```text
data_root/
  index/tiles.parquet     tile_id, uri, fold, width, height, valid_frac, geometry (emprise L93)
  index/windows.parquet   fenêtres d'éval : tile_id, fold, row_off, col_off, size
  cog/<uri>               COG RVB uint8 0.20 m avec overviews
  bdtopo/troncon/         GeoParquet hive dept=XX : geometry WKB, struct bbox, attributs BD TOPO
```

Les vraies données sont produites par road_graph_extractor (seuls les fichiers sont utilisés).
Tant que son index n'est pas copié sur le store, `just index` le reconstruit à l'identique :
40 zones bretonnes de 5 dalles, folds `0`…`4` (29 à 39 dalles chacun), `test` (20 dalles, une
zone par département, jamais utilisé pendant la mise au point) et `ext_test` (69 dalles
annotées de 14 autres départements). Vérifié sur `$DS/runs/1357/eval_fold0` et sur les
effectifs de sa documentation (259 dalles, 54 zones, 37 296 fenêtres).

## Cluster

Les jobs SLURM ne lisent pas `/home`, et git ne peut pas écrire sur le store (CIFS : `chmod`
refusé). Le clone reste donc dans `/home` ; l'env conda et une copie du code vont sur le store.
Une fois, puis après chaque changement de `uv.lock` :

```bash
cd ~/EdgeRunner && git pull
bash sbatch/setup_env.sh   # env conda sur le store, sous-modules sam_road
```

`setup_env.sh` crée l'env conda `/mnt/stores/store-DAI/tmp/speillet/envs/edgerunner` (autre
chemin : `CONDA_ENV=…`, à exporter aussi avant la soumission) : Python 3.12 de conda-forge, puis
exactement les versions et hashes de `uv.lock` (`sbatch/requirements.txt`, régénéré par le hook
pre-commit) et `edgerunner` en mode éditable. Les jobs utilisent son Python et le code de la copie
soumise ; ils refusent un env construit depuis un autre `requirements.txt`. Entraînement interactif
sur un nœud GPU, avec la copie NVMe laissée par un job sur ce nœud (ou tout `data_root` au format
ci-dessus) :

```bash
conda activate /mnt/stores/store-DAI/tmp/speillet/envs/edgerunner
python -m edgerunner.train data_root=/var/nvme/$USER/edgerunner \
  sam_ckpt=/var/nvme/$USER/edgerunner/sam_vit_b_01ec64.pth
```

Jobs : `bash sbatch/submit.sh <mode> [clé=valeur…]` (ou `just cluster <mode>`) copie le clone,
`.git` compris mais sans les fichiers ignorés, dans `/mnt/stores/store-DAI/tmp/speillet/EdgeRunner`
(autre chemin : `CODE=…`), puis lance `sbatch sbatch/<mode>.slurm` depuis cette copie. Les
variables de `.env` passent au job par son environnement ; le fichier n'est pas copié. Un job lit
la copie à son démarrage : soumettre un autre code modifie aussi les jobs encore en attente.

```bash
bash sbatch/submit.sh smoke     # CPU : overlays, stats des labels, débit depuis le NVMe ($OUT/smoke)
bash sbatch/submit.sh dev       # 2 batchs par GPU en DDP 3 × A40 : valide l'enchaînement
bash sbatch/submit.sh train     # recette complète, 80 époques (~42 h, 48 h max), arrêt anticipé
bash sbatch/submit.sh train_noaug   # la même sans couleur ni miroir : apport des augmentations
bash sbatch/submit.sh train_ref     # référence courte : 10 époques, Adam, sans augmentation
bash sbatch/submit.sh train ckpt_path=$DS/runs/samroad_<job>/ckpt/last.ckpt   # reprise
bash sbatch/submit.sh cv        # validation croisée : 5 entraînements, 2 à la fois
bash sbatch/submit.sh eval $DS/runs/samroad_<job>   # rapport d'évaluation (§ Évaluer un modèle)
```

Chaque job lit `DS=/mnt/stores/store-DAI/pocs/datasets/road_graph_extractor` (modifiable par
variable d'environnement), prend l'index officiel s'il existe dans `$DS/index`, sinon le
reconstruit dans le dossier du run, copie les COG des folds 0–4 (`FOLDS=…` pour d'autres) et la
BD TOPO de toutes les régions de `$DS/bdtopo/*/troncon` sur le NVMe du nœud (copie
incrémentale, longue la première fois) et écrit tout dans `$DS/runs/samroad_<job>`. Journal SLURM :
`logs/<job>_<id>.out` du clone. Les jobs ne pouvant pas écrire dans /home, il est écrit dans le
`logs/` de la copie, et `submit.sh` fait du `logs/` du clone un lien vers ce dossier (s'il est
vide ; sinon il le laisse et le signale).
ClearML est activé par défaut (`CLEARML=0` pour le couper).

**Runs de la recette** : `train`, `train_noaug` et `train_ref` sont le même job (1 nœud × 3 A40)
avec d'autres réglages, écrits à la dernière ligne de chaque fichier. Chacun a son dossier
`$DS/runs/<nom>_<job>` et sa tâche ClearML : `samroad`, `samroad_noaug`, `samroad_ref` (autre nom :
`RUN_NAME=…` avant la commande). Ils se comparent par leur `metrics.json`, puis par le rapport de
`eval`. Une époque fait 1 666 pas (20 000 patches, 3 GPU × 4 par batch), soit ~31 min sur 3 A40
(0.95 it/s, job 7109) : les 80 époques de `train` et `train_noaug` durent ~42 h, moins si
`val_loss` ne baisse plus pendant 10 époques (`early_stop.*`). Autre durée :
`trainer.max_epochs=N` après le mode, le planning du LR suit. Reprendre depuis un autre
checkpoint que `last.ckpt` : son nom contient des `=`, à mettre entre guillemets pour Hydra
(`'ckpt_path="…/epoch=05-val_select=0.8234.ckpt"'`).

**Validation croisée** (`cv.slurm`) : la tâche k s'entraîne sur les 4 autres folds de 0–4 et se
valide sur le fold k ; le fold `test` n'est jamais utilisé. Chaque fold écrit
`$DS/runs/samroad_<id>/fold<k>/` avec son `metrics.json` (meilleur checkpoint évalué sur le fold
k), et `cv_summary.csv` (une ligne par fold, moyenne, écart-type) est mis à jour à chaque fold
terminé. Reprendre un fold coupé à 48 h dans son dossier (`SBATCH_ARRAY_INX` = `--array`) :
`OUT=…/samroad_<id> SBATCH_ARRAY_INX=<k> bash sbatch/submit.sh cv ckpt_path=…/samroad_<id>/fold<k>/ckpt/last.ckpt`.
`just toy` génère la même arborescence avec des dalles factices.

## Sorties d'un run

```text
outputs/<run_name>/<date>/
  .hydra/config.yaml      config complète du run, overrides inclus (interpolations ${…} non résolues)
  train.log               log texte
  tb/                     TensorBoard : losses, IoU, AP, F1 topo, LR, images val/masks et
                          train/augmented ;
                          hparams.yaml = config SAM-Road résolue (rayons en pixels) + provenance
  ckpt/                   3 meilleurs checkpoints (val_select = moyenne de road_ap,
                          keypoint_ap et topo_f1) + last.ckpt
  metrics.json            meilleur checkpoint réévalué sur les folds de validation (score du run,
                          hors TensorBoard : les courbes restent celles des époques)
  eval_<folds>/           rapport de `just evaluate` (§ Évaluer un modèle)
```

`uv run tensorboard --logdir outputs` pour suivre les courbes.

**Provenance** : chaque checkpoint (et `hparams.yaml`, et ClearML) garde le commit du dépôt, un
drapeau `dirty` (modifications non commitées), le commit de sam_road et une empreinte SHA-256 de
`tiles.parquet` / `windows.parquet` : on sait toujours sur quel code et quel index un modèle a
été entraîné.

## Évaluer un modèle

```bash
just evaluate outputs/samroad/<date> data_root=data/toy        # dossier du run, ou un .ckpt
bash sbatch/submit.sh eval $DS/runs/samroad_<job>              # cluster : 1 A40, données sur NVMe
FOLDS=ext_test bash sbatch/submit.sh eval $DS/runs/samroad_<job> 'data.val_folds=[ext_test]'
                                                   # généralisation : 14 départements hors Bretagne
just evaluate <run> data.val_max_patches=null eval.tolerance_m=3   # tous les patches, 3 m
```

Le modèle (meilleur checkpoint du run, sinon `last.ckpt`) prédit les patches de validation
(`data.val_folds`, au plus `data.val_max_patches`), puis le **graphe routier** comme à
l'inférence de sam_road : nœuds = maxima des masques carrefours puis routes, arêtes = paires
voisines retenues par TopoNet. La config est celle du run (`.hydra/config.yaml` : GSD, patch,
folds), surchargée en `clé=valeur`. Résultats dans `<run>/eval_<folds>/` :

```text
report.html        à ouvrir dans un navigateur : résumé, courbes, galerie, tableau des patches
metrics.json       scores globaux, meilleurs seuils, réglages, provenance du checkpoint
patches.csv        une ligne par patch : comptes et scores
predictions.gpkg   EPSG:2154, pour QGIS sur l'orthophoto : `edges` = graphe prédit (score
                   TopoNet par arête), `patches` = emprises colorables par F1 / IoU
figures/           patches les pires, typiques et meilleurs (`eval.figures`)
curves.png         courbes d'entraînement (TensorBoard du run), pr.png, f1_hist.png
```

Figure d'un patch : image | graphe prédit en **vert** s'il est à moins de `eval.tolerance_m` d'une
route BD TOPO, en **rouge** sinon (fausse détection), routes BD TOPO **manquées en bleu**, BD TOPO
retrouvée en blanc fin, nœuds en jaune | probabilité de route (carrefours détectés en cyan).

| Métrique | Définition |
| --- | --- |
| `graph_precision` / `graph_recall` / `graph_f1` | part du graphe prédit à moins de `eval.tolerance_m` (5 m) de la BD TOPO / part de la BD TOPO à moins de 5 m du graphe prédit ; mesure principale, tolérante au décalage BD TOPO |
| `road_iou`, `road_precision`, `road_recall` | masque route au pixel (seuil `eval.road_threshold`) |
| `keypoint_iou` | masque carrefours et extrémités |
| `topo_precision` / `topo_recall` / `topo_f1` | TopoNet sur les paires tirées de la BD TOPO, comme `topo_f1` en validation |

Les scores globaux somment les comptes de tous les patches (un patch compte selon sa quantité de
routes) ; `graph_f1_mean_per_patch` donne la moyenne simple. Seuls les pixels avec image comptent.
`pr.png` et `best_thresholds` indiquent les seuils qui maximisent le F1 de chaque sortie, à
reporter dans `eval.*` (ou à l'inférence) plutôt que de garder 0.5. Pas encore d'APLS (CP10).

## Améliorer un entraînement

Un levier à la fois, comparé sur le même code à un run de même longueur. Les premiers runs :
`train` contre `train_noaug` mesure l'apport des augmentations ; `train_ref` situe l'ancienne
recette.

```bash
just cluster train_ref ; just cluster train ; just cluster train_noaug
just cluster eval $DS/runs/<run>                                             # fold 0, pour chaque run
FOLDS=ext_test just cluster eval $DS/runs/<run> 'data.val_folds=[ext_test]'  # hors Bretagne
just compare $DS/runs/samroad_ref_<job> $DS/runs/samroad_<job> $DS/runs/samroad_noaug_<job>
```

`just compare` donne un run par colonne : les scores de `metrics.json` (meilleur checkpoint), puis
ceux de chaque rapport `eval_<folds>/` (`eval_0.graph_f1`, `eval_ext_test.graph_f1`, F1 au
meilleur seuil `*_best_f1`…) ; `--out f.csv` l'enregistre. Un dossier de validation croisée y
compte pour la moyenne de ses folds. Les courbes se comparent dans ClearML ou TensorBoard.

Règles de décision :

- choisir sur le fold 0 (`val_select`, puis `graph_f1` du rapport) ; `ext_test` contrôle la
  généralisation ; le fold `test` ne sert qu'une fois, à la fin ;
- bruit : relancer le meilleur run avec `seed=43`. Un écart plus petit que celui entre ces deux
  runs n'est pas un gain. Chiffre final : `just cluster cv` (moyenne ± écart-type) ;
- vérifier une fois que `val_select` classe 2 ou 3 checkpoints d'un run long comme le
  `graph_f1` de `just evaluate <ckpt>` ;
- noter job id, durée, it/s et scores au §7 du ROADMAP.

| Symptôme | Levier |
| --- | --- |
| `val_select` monte encore à la dernière époque | allonger : `trainer.max_epochs` (~40 h d'après l'it/s mesuré), `data.samples_per_epoch` |
| `train_loss` baisse, `val_select` stagne ou baisse | régulariser : `augment.*` plus fort, `optim.weight_decay`, `optim.ema_decay=0.999` |
| pics de loss ou NaN | `optim.warmup_frac` plus long, `+trainer.gradient_clip_val=1.0` |
| `road_iou` ≈ 0 à 0.5 mais `road_ap` correct | seuils seulement (`best_thresholds` du rapport) ; si cela persiste, labels (ROADMAP CP14) |
| `topo_f1` haut, `graph_f1` bas | masques et carrefours (seuils, NMS), pas TopoNet |
| GPU sous-utilisés | `data.num_workers`, `data.batch_size=8` |

Ordre des leviers suivants : batch 8, longueur, EMA, weight decay et montée, puis données et
labels (ROADMAP CP8c, CP14, CP11).

**EMA** (`optim.ema_decay=0.999`, désactivée par défaut) : moyenne exponentielle des poids
(callback Lightning), gardée sur le GPU (~0.4 Go de plus pour ViT-B). La validation, le choix des
checkpoints et `metrics.json` utilisent la moyenne ; le checkpoint la contient dans `state_dict`
(lue telle quelle par `just evaluate`) et garde les poids courants pour la reprise.

## Tests

`just unit` lance les tests de calculs sur de petits tenseurs/tableaux, sans construire SAM et
sans générer de dataset : losses et gradients, grille et tirage des fenêtres, restauration du
RNG NumPy, visibilité des paires, miroir des points, collate, planning du LR et augmentation
de couleur. Un test d’import vérifie que ces modules, ainsi que
`raster.py`, fonctionnent même si le sous-module SAM-Road est absent et sans charger Lightning.

`just test` couvre aussi les intégrations : labels via l’adaptateur amont, petits rasters
(en mémoire et fichiers temporaires), GeoParquet synthétique, DataLoader multi-workers,
modèle ViT-B avec checkpoint factice et script de copie NVMe avec `rsync` simulé.
Les marqueurs `integration` et `slow` permettent une sélection supplémentaire avec pytest.

Les tests raster vérifient le géoréférencement, les masques GDAL et le cycle de vie du cache
(éviction, pickle et changement de processus). Les tests du modèle conservent la vérification
du branchement des losses, des métriques et du scheduler ; les cas numériques des losses sont
testés séparément dans `tests/test_losses.py`.

Les graines topologiques sont explicites : une graine par exemple de validation, et des graines
tirées du RNG local du worker en entraînement. L’adaptateur restaure l’état NumPy global même
si SAM-Road lève une exception. Cette isolation s’utilise par processus, pas depuis plusieurs
threads. La séquence de tirage en entraînement change par rapport aux versions précédentes ;
une reprise de checkpoint conserve les poids, mais ne reproduit pas leur ancienne séquence.

## Qualité du code

- **Avant chaque commit** : hooks pre-commit (installés par `just setup`) qui formatent et
  vérifient le code. Pour tout repasser : `uv run pre-commit run --all-files`.
- **À chaque push / PR** : la CI GitHub rejoue `just test` et les hooks (badge en haut).
- **Typage** : pyright en mode standard sur `src/`.
- **Environnement reproductible** : Python 3.12 (`.python-version`), `uv sync --locked` en local
  et en CI, env conda aux mêmes versions et hashes sur le cluster (`sbatch/requirements.txt`),
  torch en build CUDA 12.6 (compatible avec le driver des A40 ; CUDA 13 exigerait un driver ≥ 580).
- **Secrets** : `.env` et `clearml.conf` sont ignorés par git (le dépôt est public).

## Limites connues

- sam_road ne détecte pas un pont qui passe exactement sur un nœud.
- Offsets TopoNet en pixels bruts : les checkpoints cityscale (1 m/px) ne se transfèrent pas tels quels.
- Pas encore d'inférence sur dalle entière ni d'APLS/TOPO (ROADMAP, CP9 et CP10).

## Licences et citation

| Élément | Licence |
| --- | --- |
| EdgeRunner (ce dépôt hors `third_party/`) | MIT ([LICENSE](LICENSE)) |
| `third_party/sam_road` (htcr) | MIT |
| `third_party/sam_road/sam` (fork de Segment Anything) | Apache-2.0 |
| Poids SAM ViT-B (`sam_vit_b_01ec64.pth`, Meta) | Apache-2.0 |

Pour citer : [CITATION.cff](CITATION.cff) (bouton « Cite this repository » sur GitHub), qui
référence aussi les deux papiers sur lesquels EdgeRunner repose :

```bibtex
@article{hetang2024segment,
  title={Segment Anything Model for Road Network Graph Extraction},
  author={Hetang, Congrui and Xue, Haoru and Le, Cindy and Yue, Tianwei and Wang, Wenping and He, Yihui},
  journal={arXiv preprint arXiv:2403.16051},
  year={2024}
}
@article{kirillov2023segany,
  title={Segment Anything},
  author={Kirillov, Alexander and Mintun, Eric and Ravi, Nikhila and Mao, Hanzi and Rolland, Chloe and Gustafson, Laura and Xiao, Tete and Whitehead, Spencer and Berg, Alexander C. and Lo, Wan-Yen and Doll{\'a}r, Piotr and Girshick, Ross},
  journal={arXiv:2304.02643},
  year={2023}
}
```
