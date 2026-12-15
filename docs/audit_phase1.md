# Audit de la phase 1 — SAM-Road++ (2026-12-15)

Audit demandé par la feuille de route SAM-Road++
([archivée](archive/ROADMAP_SAM-Road++.md)), phase 1 et « First action ».
Ses conclusions restent les prérequis de la [ROADMAP](../ROADMAP.md) actuelle (phase 0).
Aucun job GPU n'a été lancé. Le code amont a été cloné et lu hors du dépôt, sans rien exécuter.

## Verdict

La porte de la phase 1 n'est pas franchie : on ne peut pas encore reproduire de baseline
SAM-Road++. Quatre points bloquants, dont deux à trancher par un humain :

1. **Licence** : le dépôt `earth-insights/samroadplus` ne déclare aucune licence (ni fichier
   `LICENSE`, ni licence détectée par GitHub, ni mention dans le README ou le papier). Par défaut,
   tous droits réservés : on ne peut ni copier, ni modifier, ni redistribuer son code. *Décision
   humaine* : demander une licence aux auteurs, ou faire valider un usage interne par le service
   juridique.
2. **Données Global-Scale** : distribuées sur Baidu Pan (mot de passe dans le README) et par un
   miroir Hugging Face **non officiel**. Aucune licence ni condition d'utilisation n'est
   indiquée. Les images viennent de l'API Google Static Maps. *Décision humaine* : usage autorisé
   ou non, et transfert vers le store.
3. **Poids pré-entraînés** : non publiés (case « Add trained checkpoints » non cochée dans le
   README amont, rien sur Hugging Face). L'évaluation zero-shot de la phase 4 est impossible sans
   réentraîner sur Global-Scale.
4. **Configuration d'entraînement** : le dossier `config/` cité par le README n'existe pas
   (case « Organize configs » non cochée). Les clés sont celles de SAM-Road, donc ses configs
   servent de base, mais les réglages exacts du papier doivent être reconstruits.

Les autres écarts (dépendances, constantes en pixels, écarts code / papier) se corrigent en
ingénierie une fois les points 1 et 4 levés.

## 1. Dépôt amont

| Élément | Constat |
| --- | --- |
| Dépôt | https://github.com/earth-insights/samroadplus, branche `main` |
| Commit audité | `44c6e7bcdabf1abb0bcf84c75194dc9a48731bf2` (2025-03-01, dernier push) |
| Licence | **aucune** |
| Papier | arXiv 2411.16733 v1 (23 nov. 2024), CVPR 2025 d'après le miroir Hugging Face |
| Sous-modules | `.gitmodules` déclare `sam` et `segment-anything-road` (SSH, htcr/segment-anything-road), mais le commit ne contient aucun lien de sous-module : `sam/` ne contient qu'un `readme.txt`. Il faut fournir soi-même le code SAM (le fork htcr, Apache-2.0, déjà présent dans notre `third_party/sam_road/sam`). |
| Fichiers | `model.py` (entraînement), `modelinfer.py` (inférence), `dataset.py`, `train.py`, `inferencer.py`, `test.py`, `graph.py`, `graph_extraction.py`, `graph_utils.py`, `triage.py`, `utils.py`, `vitdet.py`, `cityscale/`, `spacenet/` (scripts de labels et `可视化.py`, visualisation) |

Pas de commit à figer dans notre dépôt tant que la licence n'est pas réglée : le commit audité
est noté ici et dans la ROADMAP.

## 2. SAM-Road → SAM-Road++

SAM-Road++ est une copie modifiée de SAM-Road (htcr/sam_road, MIT, notre sous-module). Fichiers
comparés avec `third_party/sam_road` (commit `04b67c5`) :

| Fichier | Changement |
| --- | --- |
| `graph_utils.py`, `triage.py`, `utils.py`, `graph_extraction.py` | identiques |
| `model.py` | rééchantillonnage guidé par les nœuds, stratégie « extended-line », encodeur ViTDet activé, AdamW, gestion des NaN (détail ci-dessous) |
| `dataset.py` | partition Global-Scale, chemins anonymisés, **bruit des points tirés retiré** du générateur de labels |
| `modelinfer.py` (nouveau) | copie du modèle pour l'inférence : pas de rééchantillonnage, extended-line gardé |
| `inferencer.py`, `train.py`, `test.py`, `vitdet.py` | adaptés au nouveau modèle |
| `graph.py` (nouveau) | 780 lignes d'outils de graphe, non importé par l'entraînement |
| `cityscale_metrics/`, `spacenet_metrics/`, `config/` | **supprimés** (présents dans SAM-Road) |

Les deux apports du papier, tels que codés dans `model.py` :

- **Rééchantillonnage guidé par les nœuds** (`BilinearSampler.forward`, l. 141-148) : à
  l'entraînement seulement, chaque point cible est déplacé vers le maximum du masque prédit
  (route + carrefours) dans un rayon `radius`. Les features cibles sont lues aux points déplacés,
  les features sources aux points d'origine.
- **Extended-line** (`extendline`, l. 83-112) : le segment source → cible est prolongé de
  `extend_length` px de chaque côté. Le masque route est échantillonné 15 fois sur chaque
  prolongement et 20 fois entre les deux points (3 pixels par échantillon), puis ces 150 valeurs
  entrent dans TopoNet. D'où `pair_proj = Linear(2 × hidden + 152, hidden)` (l. 172).

## 3. Écarts entre le code et le papier

| Sujet | Papier (§5.3) | Code |
| --- | --- | --- |
| Rayon du rééchantillonnage | r = 8 px | `radius = torch.tensor(2)` en dur (`model.py` l. 29) |
| Optimiseur | Adam, LR 0.001 | `AdamW(weight_decay=0.1)` (`model.py` l. 671) |
| Durée Global-Scale | 150 époques | non fixée (`TRAIN_EPOCHS` de la config absente) |
| Matériel | 1 × RTX 4090 | `Trainer` Lightning par défaut (tous les GPU visibles), `precision=16` par défaut |
| Extended-line | 8 px, n = 15, m = 20 | conforme, en dur |

Autres points relevés :

- **Coût du rééchantillonnage** : double boucle Python sur le batch et les points, avec
  `.item()` à chaque point (synchronisation GPU). Au réglage du papier (batch 16 × 512 points),
  cela fait 8 192 itérations par pas. C'est probablement le goulot d'étranglement : à mesurer
  avant tout run long.
- **NaN** : la loss topo passe par `nansum`, et une loss totale NaN est remplacée par 0
  (l. 538-543). Une divergence passerait inaperçue : à surveiller dans les journaux.
- `.cuda()` en dur (l. 140, l. 23) : pas d'entraînement sur CPU, donc pas de test en CI.
- Décodeur SAM : 3 sorties à l'entraînement (`model.py` l. 351), 2 à l'inférence
  (`modelinfer.py` l. 315). Sans effet avec `USE_SAM_DECODER: False` (défaut des configs
  SAM-Road), mais un checkpoint entraîné avec ce décodeur ne se rechargerait pas.
- `train.py` : `--resume` est accepté mais ignoré (l. 91-92) ; `wandb.init` et `WandbLogger`
  sont obligatoires (l. 44, 78).

## 4. Points d'entrée

| Usage | Commande amont | État |
| --- | --- | --- |
| Labels | `python generate_labels.py` dans `cityscale/`, `spacenet/` | pas de script Global-Scale (« refer to cityscale ») |
| Entraînement | `python train.py --config=config/toponet_vitb_512_globalscale.yaml` | config absente |
| Inférence | `python inferencer.py --config=… --checkpoint=…` | écrit dans `./save/infer_<date>` |
| Métriques | APLS et TOPO via [Sat2Graph](https://github.com/songtaohe/Sat2Graph) | hors du dépôt ; APLS demande Go |

Chemins anonymisés en dur (`'../region_{}_sat.png'`, `'../data_split.json'`,
`dataset.py` l. 63, 254-272 ; `inferencer.py` l. 228-236) et partition Global-Scale par plages
d'indices (`dataset.py` l. 48-57) : à remplacer pour toute exécution.

## 5. Dépendances et environnement

| Dépendance | Amont | Notre env (uv.lock, conda du cluster) |
| --- | --- | --- |
| Python | non précisé | 3.12 |
| torch | « latest » | ≥ 2.4, build CUDA 12.6 (A40) |
| lightning, torchmetrics | oui (`lightning.pytorch`, plus `pytorch_lightning` pour `WandbLogger`) | présents (lightning 2.6, `pytorch_lightning` inclus) |
| wandb | importé au chargement de `model.py` et `train.py` | absent : module factice ou `WANDB_MODE=disabled` |
| **detectron2** | importé au chargement de `model.py` (`import vitdet`, l. 20) même si `NO_SAM: False` | absent ; pas de wheel officielle pour les torch récents : compilation, ou import à neutraliser |
| imageio, addict, pyyaml, rtree, igraph, networkx, scikit-learn, scipy, opencv | oui | présents, sauf imageio |
| Go | pour l'APLS de Sat2Graph | absent |
| Poids SAM ViT-B `sam_vit_b_01ec64.pth` | oui | déjà sur le store (`$DS/checkpoints`) et copié sur le NVMe par les jobs |

Les dépendances de l'entraînement SAM-Road restent figées dans `uv.lock` : SAM-Road++ utilise aussi Lightning et
torchmetrics, et changer le lock oblige à reconstruire l'env conda du cluster.

## 6. Données et résultats publiés

**Global-Scale** (papier, §3) : 3 468 images de 2 048 × 2 048 px à 1 m/px, environ 13 800 km² sur
tous les continents sauf l'Antarctique. Images Google Static Maps, labels OpenStreetMap revus à la
main. Découpage : 2 375 en entraînement, 339 en validation, 624 en test dans le domaine et 130 en
test hors domaine (Hong Kong, Shenzhen, Lucerne). Le miroir Hugging Face
`gaetanbahl/Global-Scale-Road-Dataset` reprend ces chiffres, mais son visualiseur affiche un
autre découpage (1 400 / 678 / 1 250), non élucidé.

Résultats publiés (F1 / précision / rappel / APLS ; métrique TOPO d'après le texte) :

| Jeu | SAM-Road | SAM-Road++ |
| --- | --- | --- |
| City-Scale | 77.23 / 90.47 / 67.69 / 68.37 | 80.01 / 88.39 / 73.39 / 68.34 |
| SpaceNet | 80.52 / 93.03 / 70.97 / 71.64 | 81.57 / 93.68 / 72.23 / 73.44 |
| Global-Scale, dans le domaine | 59.80 / 91.93 / 45.64 / 59.08 | 62.33 / 88.95 / 49.27 / 62.19 |
| Global-Scale, hors domaine | 46.64 / 84.54 / 33.81 / 40.51 | 48.34 / 82.21 / 36.04 / 43.17 |

Une baseline reproduite sera comparée à ces chiffres. Ils sont calculés à 1 m/px avec les
métriques Sat2Graph, que nous n'avons pas encore.

## 7. Compatibilité avec le pipeline IGN de ce dépôt

- **Batch** : `training_step` lit `rgb`, `keypoint_mask`, `road_mask`, `graph_points`, `pairs`,
  `valid`, `connected`. Ce sont exactement les clés de notre collate (`data/types.py`) : le
  dataset IGN peut alimenter SAM-Road++ sans changement de format.
- **Config** : les clés lues par SAM-Road++ portent les mêmes noms que dans SAM-Road. La section
  `upstream` de `configs/data.yaml` reste valable.
- **Générateur de labels** : SAM-Road++ retire le bruit gaussien (1 px) ajouté aux points tirés
  par `GraphLabelGenerator.sample_patch`. Nos labels héritent de la version SAM-Road, bruit
  compris. Pour reproduire SAM-Road++, il faudra surcharger cette méthode dans
  `WindowGraphLabeler`, ou hériter de la version ++ si la licence le permet.
- **Constantes en pixels** : `radius` (2), `extend_length` (8), le nombre d'échantillons (15/20)
  et donc la taille de `pair_proj` (152) sont en dur et calés pour 1 m/px. À 0.4 m/px, 8 px font
  3.2 m au lieu de 8 m. Il faudra les convertir depuis des mètres, comme le fait déjà
  `${px:…}`, ce qui suppose de modifier ou sous-classer le code amont.
- **Zones sans image** : l'amont ignore `pixel_valid`. Sur la branche `SAM-Road`, `SAMRoadModule` les exclut des
  losses ; la même sous-classe sera nécessaire pour SAM-Road++.
- **Échelle** : SAM-Road++ a été entraîné à 1 m/px, nos patches sont à 0.4 m/px. Un poids
  Global-Scale, s'il était publié, ne se transférerait pas tel quel (même remarque que pour les
  checkpoints City-Scale de SAM-Road).

## 8. SLURM et cluster

Déjà en place et vérifié sur le vrai cluster (jobs 7109, 7110, 9227, branche `SAM-Road`) : env conda sur
le store construit depuis `uv.lock` (`setup_env.sh`), copie du code (`submit.sh`), copie des COG,
de la BD TOPO et du checkpoint SAM sur le NVMe des nœuds (`common.sh`, `stage_data.sh`), DDP
1 nœud × 3 A40 avec NCCL en TCP (`run_ddp`). Débit mesuré pour SAM-Road : 0.95 it/s,
environ 31 min par époque de 20 000 patches de 1 024 px.

Les dossiers proposés par la ROADMAP (`slurm/{train,evaluate}.sbatch`) sont ramenés à
l'existant : `sbatch/<mode>.slurm` et `sbatch/submit.sh`, déjà testés.

Restent à écrire pour SAM-Road++ : un job d'entraînement et un job d'évaluation, un statut
lisible par machine (`squeue` / `sacct`), la collecte et l'annulation (phase 2).

## 9. Prérequis manquants

| # | Prérequis | Qui | Bloque |
| --- | --- | --- | --- |
| 1 | Licence de SAM-Road++ (demande aux auteurs ou avis juridique pour un usage interne) | humain | toute intégration du code |
| 2 | Autorisation d'utiliser Global-Scale (Google Static Maps, OSM, pas de licence), et choix de la source (Baidu Pan ou miroir non officiel) | humain | reproduction de la baseline publiée |
| 3 | Budget GPU, partition, nombre de jobs simultanés pour cette branche (`constraints.yaml`, phase 2) | humain | tout job |
| 4 | Config d'entraînement reconstruite (SAM-Road `toponet_vitb_512_cityscale.yaml` + §5.3 du papier), avec les écarts du §3 tranchés (rayon 2 ou 8 px, Adam ou AdamW) | agent, à valider | reproduction |
| 5 | detectron2 : compiler pour torch 2.x / CUDA 12.6, ou neutraliser `import vitdet` (inutile avec `NO_SAM: False`) | agent | chargement de `model.py` |
| 6 | wandb : `WANDB_MODE=disabled` ou module factice ; `imageio` à ajouter | agent | `train.py`, `inferencer.py` |
| 7 | Métriques TOPO / APLS (Sat2Graph, Go) sur le cluster, ou réimplémentation | agent | comparaison avec le papier |
| 8 | Mesure du coût du rééchantillonnage (boucle Python) sur une A40 | agent, 1 job court | estimation des runs longs |
| 9 | Code `sam/` à fournir (fork htcr, commit `6fdee8f` de notre sous-module) | agent | chargement de `model.py` |

## 10. Non vérifié

- Rien n'a été exécuté : ni import, ni entraînement, ni inférence de SAM-Road++.
- Les chiffres du papier viennent de la version HTML d'arXiv, lue en partie (tables 2 et 3
  lues ; table 4 d'ablation seulement résumée).
- Le contenu réel du dossier Baidu Pan et du miroir Hugging Face (fichiers, intégrité) n'a pas
  été téléchargé.
