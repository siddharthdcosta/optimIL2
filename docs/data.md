# Ionic liquid data

## Active pipeline

The project acquires experimental components and property datasets from NIST ILThermo and the CEMP experimental exports. PubChem supplies a separate pretraining corpus. OPSIN 2.10.0 parses compound names locally. ILGen, Salty, ILThermoPy and online PubChem name searches are outside the production pipeline. The audit sections below retain the findings from comparing those sources. [Run instructions](../README.md#data)

Run `python scripts/run/setup.py` once in the active environment and `python scripts/run/build_data.py` for the full build. The Sherlock jobs call the same stages and apply the final ion filters after the full IL catalogue and PubChem inventory are available.

### Files and join keys

All paths in this table are relative to the data volume selected by `OPTIMIL2_DATA`. The tracked implementation is under `src/optimil2/data/`.

| Path | Contents and use |
|---|---|
| `raw/IL/ilthermo/<release>/ilthermo.sqlite` | Original API response bodies by URL. Includes release statistics, property dictionary, pure/binary/ternary indices and one response per archived dataset. The default archives all pure datasets and one mixture dataset per compound that has no pure dataset, which supplies its name and formula. `get_ils.py --mixtures` archives every mixture dataset. A dataset whose point count repeatedly differs from the index is kept and listed under `index_mismatches` in the archive metadata. The downloader checks index counts, point totals, individual dataset dimensions and release stability. Completed requests survive interruption. |
| `raw/IL/cemp/<snapshot>/` and `raw/IL/cemp_ml/<snapshot>/` | Pinned pure workbook and complete mixture ZIP, plus the separate predicted-property workbook. URL and SHA-256 manifests accompany the downloads. Only the experimental exports enter processing. |
| `raw/pubchem/CID-SMILES.gz` | The full compound ID and SMILES export. The manifest identifies the snapshot. |
| `process/IL/compounds.csv` | One row per source, release and compound ID. Carries name, formula, candidate structures, OPSIN status, resolution decision, accepted ions when available, pure-record flag and distinct measured normal melting temperatures in K. Includes solvents and unresolved components. |
| `process/IL/systems.jsonl.gz` | One row per pure-IL dataset. Source, release and dataset ID identify a system. Its component key links to the catalogue. NIST column headings, units, constraints, sample information, phases, method and citation are stored here. Mixture datasets are not listed: they contribute compounds to the catalogue and nothing else. |
| `process/IL/observations.jsonl.gz` | Pure-IL measurements. Join to systems on source, release and set ID. NIST stores each row's cells in source column order, including uncertainties. CEMP retains the reported observation fields, including conditions, units, uncertainty and reference where supplied. Overlapping exports preserve separate source records. Group repeats before using observations as labels. |
| `process/IL/pairs.csv` | One row per distinct accepted pair of isomeric cation and anion SMILES, with source compound keys and pure normal melting values. Experimentally identified mixture-only salts qualify. Mixture property values are not processed. |
| `process/IL/structure_review.csv` | Generated disagreements by source identity with candidate SMILES and matching NIST drawing links when available. Record adjudications in the tracked decisions CSV with the release, source ID, chosen candidate, evidence and reason. |
| `process/pubchem/inventory/` and `process/pubchem/<level>/` | Cached ion descriptors, provenance and observed pairs. Each level writes one SMILES column per ion sign, an observed permanent-cation salt-pair table and the rules/counts in `summary.json`. |
| `raw/ILGen/`, `process/ILGen/`, `build/ILGen/{graphs,strings}/` | The optional ILGen collection, built only on request (`--with-ilgen` or `--source ilgen`). `process/ILGen/pairs.csv` has the columns of the IL one; its rows are bare source SMILES checked for one organic +1 cation, one −1 anion and no radicals, with no name or formula to confirm the structure. No licence: local only. |
| `build/IL/{graphs,strings}/` and `build/pubchem/<level>/` | Model tensors, vocabulary, split tables, rejected rows and statistics. IL graphs and strings use the same deterministic cation-grouped split. |

Selectivity enters at two stages. Structure processing requires exactly one organic +1 cation and one −1 anion, no radicals and a matching whole-salt formula. CEMP structures and strict whole-name OPSIN results are checked independently. A single passing identity is provisional when supported by one method. The resolver compares the two ions separately using fixed-hydrogen InChIs, retaining stereochemistry, isotopes and alternative proton locations. Conflicts stay in the review queue until a release-scoped decision is supported by a drawing or paper. The chloride example in the decisions file shows how to record the carbon position of a ring methyl group. [Resolver](../src/optimil2/data/process/structures.py) · [Reviewed decisions](../src/optimil2/data/overrides/il_structures.csv)

The build applies model normalization, atom-count, round-trip and rare-class filters. It records dropped structures. PubChem element and size rules use training ILs. The default removes held-out cation skeletons and validation-only anion skeletons, including alternative bond or charge placements within those groups. Set the same IL split options throughout a run. The optional melting cutoff writes a separate view containing salts with at least one qualifying pure measurement. Inspect the retained values for conflicting reports before scoring predictions.

### End-to-end verification on Sherlock

The production entry points ran on the complete pinned CEMP experimental exports, the CEMP ML raw download, and a live NIST preview of two datasets per system size. All three complete NIST indices were checked. They contained 17,954 pure, 26,953 binary and 6,087 ternary datasets and matched the release totals of 163,123, 480,069 and 220,172 points. The six downloaded datasets provided 6,390 observation rows. The NIST production crawl is a separate run. Its default scope is 18,965 of the 50,994 datasets: all 17,954 pure, 751 binary and 260 ternary.

That run predates the pure-only observation tables and also processed mixture measurements. Every processed observation joined to its source system and component records. The test covered all 91,014 CEMP pure observations and 689,795 CEMP mixture observations. The table counts distinct accepted isomeric structures from this run. The protic screen identifies an organic cation containing a positively charged nitrogen bearing hydrogen.

| Population in this run | Pairs | Cations | Anions | Protic candidates | Their cations | Their anions |
|---|---:|---:|---:|---:|---:|---:|
| All accepted experimental pairs | 2,547 | 1,044 | 277 | 312 | 152 | 73 |
| With a pure record | 1,934 | 903 | 242 | 258 | 132 | 66 |
| With measured pure normal melting temperature | 607 | 376 | 81 | 98 | 60 | 35 |

Of 4,851 source identities, 2,801 had two-method agreement, 549 had only a passing CEMP identity, 65 had only a passing OPSIN identity, two had a reviewed decision, 129 were in disagreement and 1,305 had no eligible candidate. The 129 review rows represent 89 distinct names. The earlier trial used standard InChIs and a different name population. Its conflict count is not the size of this release-scoped review queue. No measured assignment accuracy is claimed from agreement alone.

The model filters retained 2,333 IL examples. Every saved graph and string decoded to its expected structure, and both model loaders and model smoke checks ran. The complete PubChem bulk download was 1,491,133,830 bytes (SHA-256 `d3333f383eb5e3dc07936be00b2703cafa1dca4904750fbd45481dc78c4afcee`). The first 150,000 real compound records exercised inventory, filtering and the ion graph builder. At broad strictness, 5,469 cations and 549 anions passed filtering and all 6,015 encoded graphs round-tripped. These are verification-slice counts.

### What to retain

The preview pair catalogue was 415,690 bytes and compressed to 44,909 bytes. Its graph tensors occupied 7,449,548 bytes, and the already-compressed observations occupied 78,767,166 bytes. Build the complete IL set once and keep a release snapshot in durable project storage. Code, source manifests, curation decisions and split definitions are natural Git artifacts. A compact structures-and-splits export would also fit comfortably if redistribution rights for the experimental exports are confirmed. ILThermo displays a copyright notice, and the CEMP database lists publication citations. Keep the raw source archives, observations and derived tensors on the data volume. [ILThermo notice](https://ilthermo.boulder.nist.gov/) · [CEMP source and citations](https://cleanenergymaterials.cn/ionic_liquid/database)

## Historical coverage audits

The following sections describe earlier investigations, including alternative identity annotations. Their graph counts use the respective audit's sources and normalization. The production verification above has its own explicit scope.

The broader historical audit linked 3,464 graphs to pure properties in NIST or CEMP, including 279 protic candidates. Another 478 experimentally identified graphs had mixture-component evidence, including 65 protic candidates. The resulting 3,942 pre-curation graphs included 344 protic candidates and 1,044 graphs with normal melting evidence, including 101 protic candidates. The historical identity mappings and model-normalized graphs give this audit a different denominator from the production preview above.

The isolated method comparison started from 4,899 experimental component names, including solvents. Of those, 3,472 names linked to the earlier 3,942-graph inventory. On those catalogue names CEMP plus strict whole-name OPSIN provided candidates for 3,227, with 58 conflicting names and 3,169 unambiguous under the trial's standard per-ion InChI comparison. Adding PubChem name lookup supplied only two additional catalogue names. This motivated the two-method production resolver. Its fixed-hydrogen comparison is more conservative about proton placement.

**Check on the frozen data.** All 2,142 CEMP pure compound IDs had a matching ID and name in ILThermoPy 1.1.0. Each ID counted once regardless of its number of observations. CEMP alone supplied 1,990 eligible pairs, of which 1,952 matched the reported elemental formula. Allowing the historical structure as a second candidate added 72 formula-matched IDs (35 whose CEMP pair was ineligible and 37 whose CEMP pair failed the formula check). That gives 2,024/2,142 (94.5%) with at least one formula-matched, model-eligible candidate and 118 with none from these two representations. That 94.5% measures candidate coverage on the pure workbook. It is neither a chemical accuracy estimate nor a coverage estimate for the full experimental catalogue. [Reproduce the identity comparison](../investigate/ilthermo_identity.py)

For 1,946 IDs both exports supplied a formula-matched eligible pair. The model graphs agreed exactly for 1,461. Another 461 had matching standard InChIs for both ions after model normalization. For 404 of those 461, both ion graphs also matched under bounded RDKit resonance enumeration (up to 128 forms per ion). The other 57 require closer inspection. The remaining 24 had different graphs without a matching pair of standard InChIs. Treat agreement between derived sources as corroboration. The underlying experimental assignments still require source evidence for an accuracy estimate.

Two spot checks show why both the source record and its charge state matter. For 1-butyl-2,3-dimethylimidazolium chloride (historical ID AAkOQZ), CEMP places a ring methyl at a different position from ILThermoPy. Both pass the formula check. PubChem CID 2734167 puts that methyl between the two ring nitrogens, as specified by the name, and matches the historical cation's standard InChI. We checked the NIST drawing for the exact name in the current index (current ID AAkOrg). It also places the methyl on the carbon between the two nitrogens. Conversely, PubChem CID 193581 represents ethylammonium nitrate as two net-neutral fragments. The experimental paper identifies the protonated salt. Preserve both representations and the evidence supporting the charged pair. [NIST drawing for AAkOrg](https://ilthermo.boulder.nist.gov/ILT2/ilimage?key=AAkOrg) · [PubChem CID 2734167](https://pubchem.ncbi.nlm.nih.gov/compound/2734167) · [PubChem CID 193581](https://pubchem.ncbi.nlm.nih.gov/compound/193581) · [Ethylammonium nitrate experimental record](https://trc.nist.gov/ThermoML/10.1016/j.jct.2019.03.012.html)

### CEMP virtual candidates

The CEMP ML endpoint reports 100,000 candidate records. Its rows supply cation and anion SMILES and model predictions for melting temperature (K), conductivity (mS/cm) and electrochemical window (V). The provider's paper describes BRICS fragment recombination for virtual structure generation and machine learning for screening. The ML table identifies the property values as predictions; its rows do not document how each individual structure was generated. [ML endpoint](https://cleanenergymaterials.cn/ionic_liquid/api/IL_ML_data?page=1&page_size=1) · [Generation and screening paper](https://doi.org/10.1021/acs.jcim.5c01824)

The original workbook and a URL/checksum manifest were saved under `data/raw/IL/cemp_ml/2026-12-07/`. The workbook is 8,085,230 bytes, with one header row and a sheet dimension spanning 100,000 data rows. Its SHA-256 is `cf82dc6b077a116cc723cf8cde951ab5faaba75a34407040ebf05d9947d34409`. Use this collection as an external virtual library to check whether generated pairs already appear in it. Evaluate pair recovery and melting predictions against experimental observations. Including enumerated pairs as observed partners would teach the synthetic pairing procedure, and validating against predicted temperatures would measure agreement with CEMP's model. [Raw workbook](https://cleanenergymaterials.cn/ionic_liquid/IL_ML_data.xlsx)

## What we can recover as of December 7, 2026

Across the audited ILThermo sources, **4,164 distinct ion-pair graphs** pass the project's structure rules. **465** have an organic cation with a positively charged nitrogen bearing hydrogen and are **protic candidates**. A pure experimental property can be linked to **3,560** graphs, including **330** candidates. A normal melting point can be linked to **1,098**, including **132** candidates. For **803** of those 1,098 graphs we already have numeric melting temperatures in the downloaded files, including all **132** candidates. The other **295** have a melting dataset in the current NIST index. These counts use ILThermo sources independently of ILGen.

The graph counts measure what the model can represent. The exact number of chemically distinct liquids and their proton-transfer classifications still require chemical identity review. Across sources, **616 case-folded names have multiple accepted graph representations**. Restricting evidence to names that map to one graph gives **2,932 structures**, **2,507** with properties and **844** with melting records. For protic candidates those figures are **307**, **236** and **90** respectively. Even a single name-to-graph assignment can be wrong. Reconcile conflicting identities before using the pooled data for model splits.

### Structures and their constituent ions

Each column counts distinct entries within that row. The last two columns count ions participating in protic-candidate salts. An anion can also occur in a salt outside that subset. The properties belong to the whole salt. “Numeric” means a finite reported value in the downloaded CEMP or Salty pure data. “Indexed” adds current NIST pure datasets with a positive observation count.

| Coverage | Salt pairs | Cations | Anions | Protic pairs | Their cations | Their anions |
|---|---:|---:|---:|---:|---:|---:|
| All recoverable graph structures | 4,164 | 1,461 | 391 | 465 | 211 | 87 |
| Any pure property, numeric or indexed | 3,560 | 1,295 | 361 | 330 | 165 | 74 |
| Any pure property, numeric in hand | 2,446 | 1,004 | 257 | 328 | 163 | 73 |
| Normal melting point, numeric or indexed | 1,098 | 544 | 119 | 132 | 77 | 42 |
| Normal melting point, numeric in hand | 803 | 439 | 91 | 132 | 77 | 42 |
| At least one numeric normal melting point below 373.15 K | 651 | 369 | 83 | 99 | 60 | 34 |
| No pure property linked in this audit | 604 | 341 | 124 | 135 | 85 | 41 |


No temperature threshold was applied to the structure inventory. An absent melting point is unknown. A reported value below 373.15 K means at least one measurement met the strict cutoff. Other reports for that salt can differ. Glass transitions, equilibrium temperatures, fusion enthalpies and mixture melting data do not supply this label.

### What each source contributes

| Coverage | Salt pairs | Cations | Anions | Protic pairs | Their cations | Their anions |
|---|---:|---:|---:|---:|---:|---:|
| CEMP June 2026, pure or mixture component | 2,783 | 1,080 | 294 | 342 | 163 | 80 |
| CEMP, mixture component catalogue | 1,476 | 570 | 199 | 163 | 84 | 47 |
| CEMP, numeric pure property | 1,984 | 916 | 253 | 277 | 140 | 70 |
| CEMP, numeric normal melting point | 617 | 383 | 85 | 101 | 61 | 38 |
| CEMP, melting point below 373.15 K | 495 | 320 | 79 | 79 | 51 | 31 |
| CEMP, numeric pure property with matching elemental formula | 1,948 | 897 | 244 | 271 | 137 | 66 |
| CEMP, numeric melting point with matching elemental formula | 607 | 376 | 83 | 99 | 61 | 36 |
| ILThermoPy 1.1.0 historical structure list | 2,862 | 1,119 | 292 | 378 | 171 | 78 |
| Salty, numeric pure property matched to 1.1.0 | 1,107 | 457 | 144 | 132 | 75 | 38 |
| Salty, numeric melting point matched to 1.1.0 | 453 | 244 | 61 | 72 | 44 | 28 |
| ILThermoPy 1.1.3 current structure list | 2,605 | 950 | 324 | 13 | 12 | 6 |
| NIST July 2026, resolved pure property in index | 2,556 | 932 | 324 | 2 | 2 | 1 |
| NIST July 2026, resolved normal melting point in index | 742 | 378 | 104 | 0 | 0 | 0 |


The earlier estimate of roughly 70 protic salts came from one historical melting-point join. Its broad screen yielded 74 source IDs. The current graph rules give **72 distinct protic-candidate graphs with Salty melting temperatures**. CEMP adds **60** candidate graphs with a melting value beyond those 72, and **196** with any numeric property beyond Salty's 132. For example, the exported data for ethylammonium nitrate include 14 property types and five normal melting values (282.10, 283.00, 285.10, 285.15 and 287.10 K). Ethylammonium formate has a reported 258.10 K melting point. Multiple sources can carry the same experiment.

**CEMP pure export.** The workbook contains 91,014 unique observation IDs in 10,943 datasets, with 28 property labels and 2,142 source compound IDs. Of these, 1,990 IDs supplied an eligible pair, giving 1,984 graphs and 88,126 numeric observations. There are 278 source IDs for the 277 protic-candidate graphs. For normal melting alone the workbook has 824 observations on 679 compound IDs. Of these, 751 observations map directly to 617 eligible graphs. Restricting those graphs to observations whose full source SMILES reproduces the reported elemental formula gives 607 melting graphs, including 99 protic candidates. For otherwise unparseable or out-of-scope CEMP entries, an exact-name search across the other structure tables yields 34 additional graphs with a single formula-matched alternative, including 10 with melting evidence. One of those 10 is a protic candidate. They are review leads and are excluded from the direct CEMP counts. [Pure workbook](https://cleanenergymaterials.cn/ionic_liquid/ILThermo_Total_accepted_best.xlsx) · [CEMP browser](https://cleanenergymaterials.cn/ionic_liquid/database)

**CEMP mixtures.** The separate June 16 export lists 21,059 mixture systems, 37,009 datasets, 689,795 property observations, 1,094,220 composition rows and 2,698 component records, including solvents. Of the component records, 788 are marked verified, 1,822 accepted best, 37 need review and 51 are missing. The first two statuses supplied the mixture structures in the table. Across both CEMP downloads 2,611 source IDs supplied eligible graphs. For 186 IDs the exports supplied more than one graph. These differences explain how the pooled CEMP graph count can exceed its number of source identities. Only the pure workbook supplies CEMP pure-property labels. [Mixture ZIP](https://cleanenergymaterials.cn/ionic_liquid/ILThermo_Mixtures_full_20260616.zip) · [Documented read-only endpoints](https://cleanenergymaterials.cn/API_introduction/)

**NIST and the historical exports.** The July NIST release lists 2,749 IL compounds database-wide. Its downloaded pure index contains 2,746 compound IDs, 17,954 datasets and 163,123 reported points. Normal melting accounts for 1,122 datasets and 778 compound IDs. Of the 2,746 pure IDs, 2,566 resolved to eligible graphs, including 745 of the 778 melting IDs. NIST's current inclusion criteria exclude protic ILs. Two resolved graphs in its pure index nevertheless hit the N–H screen, and neither has a melting dataset. The screen alone cannot override NIST's classification. ILThermoPy 1.1.0 has 4,115 historical component rows, of which 2,872 pass the graph rules and 379 screen positive before graph deduplication. Version 1.1.3 has 3,762 component rows, of which 2,615 pass. The historical register includes compounds used only as mixture components. CEMP preserves pre-change data through June 2026. We have no official pre-change manifest against which to establish completeness for protic salts or all properties. [NIST release and criteria](https://ilthermo.boulder.nist.gov/ildocs/overview.html) · [NIST release statistics](https://ilthermo.boulder.nist.gov/ILT2/ilstats) · [ILThermoPy 1.1.0](https://pypi.org/project/ilthermopy/1.1.0/) · [ILThermoPy 1.1.3](https://pypi.org/project/ilthermopy/1.1.3/)

### Coverage by pure property

CEMP observations are source rows before the graph filter. Its pair and ion columns require a finite value and eligible graph. The last two columns include Salty values and indexed NIST sets. Source labels are retained where their scope differs. A salt can contribute to several property rows, so the rows cannot be summed to count salts.

| Property | CEMP observations | CEMP pairs | Cations | Anions | Protic pairs | Their cations | Their anions | Pooled pairs | Pooled protic pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Density | 32,952 | 1,222 | 593 | 191 | 152 | 84 | 41 | 2,226 | 190 |
| Electrical conductivity | 6,107 | 531 | 288 | 109 | 75 | 47 | 27 | 954 | 81 |
| Enthalpy | 63 | 4 | 3 | 3 | 0 | 0 | 0 | 16 | 0 |
| Enthalpy function {H(T)-H(0)}/T | 511 | 9 | 7 | 7 | 0 | 0 | 0 | 22 | 0 |
| Enthalpy of transition or fusion | 559 | 323 | 202 | 54 | 49 | 34 | 19 | 508 | 49 |
| Enthalpy of vaporization or sublimation | 155 | 93 | 62 | 24 | 1 | 1 | 1 | 202 | 1 |
| Entropy | 581 | 9 | 7 | 7 | 0 | 0 | 0 | 27 | 0 |
| Equilibrium pressure | 1,185 | 60 | 38 | 21 | 1 | 1 | 1 | 162 | 1 |
| Equilibrium temperature | 1,533 | 930 | 483 | 140 | 117 | 66 | 34 | 1,605 | 118 |
| Heat capacity at constant pressure | 11,894 | 268 | 159 | 61 | 17 | 11 | 12 | 496 | 20 |
| Heat capacity at constant pressure per unit volume | 20 | 1 | 1 | 1 | 0 | 0 | 0 | 2 | 0 |
| Heat capacity at constant volume | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| Heat capacity at vapor saturation pressure | 1,873 | 8 | 6 | 6 | 0 | 0 | 0 | 17 | 0 |
| Isobaric coefficient of volume expansion | 251 | 14 | 10 | 8 | 0 | 0 | 0 | 29 | 0 |
| Isothermal compressibility | 409 | 2 | 2 | 2 | 0 | 0 | 0 | 12 | 0 |
| Kinematic viscosity | 226 | 39 | 31 | 22 | 3 | 2 | 3 | 47 | 5 |
| Molar volume | 38 | 13 | 9 | 8 | 2 | 2 | 2 | 23 | 2 |
| Normal boiling temperature | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Normal melting temperature | 824 | 617 | 383 | 85 | 101 | 61 | 38 | 1,098 | 132 |
| Optical rotation (Na D-line) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0 |
| Refractive index | 5,314 | 472 | 246 | 92 | 65 | 33 | 20 | 808 | 65 |
| Relative permittivity | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 76 | 0 |
| Relative permittivity at zero frequency | 632 | 53 | 33 | 22 | 7 | 5 | 5 | 53 | 7 |
| Self diffusion coefficient | 78 | 16 | 11 | 8 | 0 | 0 | 0 | 49 | 0 |
| Specific volume | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| Speed of sound | 4,651 | 159 | 102 | 38 | 44 | 23 | 15 | 287 | 44 |
| Surface tension liquid-gas | 4,156 | 368 | 180 | 73 | 29 | 17 | 12 | 701 | 29 |
| Thermal conductivity | 598 | 52 | 30 | 28 | 3 | 3 | 2 | 119 | 3 |
| Thermal diffusivity | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 7 | 0 |
| Vapor or sublimation pressure | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| Viscosity | 16,398 | 1,005 | 490 | 173 | 122 | 67 | 34 | 1,855 | 137 |


### Counting rules, source files and extraction handoff

- **Graph identity.** Use the project's RDKit `read_il` canonical cation and anion SMILES. Require exactly two fragments with net charges +1 and −1, at least one carbon in the cation and no radicals. The graph drops stereo and isotopes. It can preserve alternative resonance forms. Neutral acid/base representations, multivalent salts and solvates stay in raw data for review. The N–H flag requires a positively charged nitrogen with at least one attached H in the cation. This is a reproducible screen for common protic salts and misses other proton-transfer chemistries.
- **Identity joins.** CEMP pure observations carry the structure on the row. Salty uses an exact, case-folded name matching a single historical ID. For current NIST datasets, first require matching current ID and name in 1.1.3, then try a unique graph under the exact name across the audited tables. A name fallback on the index has no independent formula confirmation. IDs are scoped to source and release. The same salt may have aliases. Preserve original SMILES, names, IDs, review status and formula alongside every canonical pair. A formula match cannot distinguish isomers.
- **Audit artifacts.** The historical prototype used ILThermoPy and Salty exports in a local `ilthermo_protic.zip`. The audit script writes a per-graph `coverage_pairs.csv` with source IDs, names, property evidence, protic flags and melting values.
- **Reproduction.** From the repo root, run `python investigate/ilthermo_coverage.py INPUT_DIR data/raw/IL/ilthermo_protic.zip` with the project installed and RDKit 2024.03.2. Put the four downloads below in `INPUT_DIR`. The script writes `coverage.json` and `coverage_pairs.csv` there. The original audit workspace is `$SCRATCH/optimIL2/coverage_20261207` on Sherlock. Scratch is temporary. The small inventory and the findings are stored alongside this document.

| Input filename | SHA-256 of audited bytes | Download |
|---|---|---|
| cemp.xlsx | `da952ee34e92e45f841abc08c8f59c36b20dc7f2ed9033016fa9d3a4fb075409` | [CEMP pure workbook](https://cleanenergymaterials.cn/ionic_liquid/ILThermo_Total_accepted_best.xlsx) |
| mixtures.zip | `3c4639214b46c07425757a754e6b2143bda3c88310d877970e87175af8e91d2a` | [CEMP mixture export](https://cleanenergymaterials.cn/ionic_liquid/ILThermo_Mixtures_full_20260616.zip) |
| latest.whl | `41cbdb9d1649bb6fc8bf4953dd998d5941b701fe6946b21a819e81189778a005` | [ILThermoPy 1.1.3 wheel](https://files.pythonhosted.org/packages/11/01/cf6eb68fd669f773b3787ef229816ed798ed89434775454ff4e54a64a92e/ilthermopy-1.1.3-py3-none-any.whl) |
| nist.json | `15fe93c8a0ac5c975a9be7f9150973022cd8fd4612369ff5824cdb215d3b5b38` | [NIST pure index (live)](https://ilthermo.boulder.nist.gov/ILT2/ilsearch?cmp=&ncmp=1&year=&auth=&keyw=&prp=) |

The historical ZIP's internal `manifest.json` pins each source member, including the precise Salty Git revision and wheel checksum. Its container hash on this run was `7da5636dd6eb5ca7de9a1e2819cecc26adfb2e6d79d5bd9e9c2993cf7cc7c452`. Rebuilding the ZIP can change its container timestamps. [Historical download code](../src/optimil2/data/raw/get_ils.py)

# Direct-source acquisition

## Archive the current release

NIST changed its inclusion criteria in July 2026 and explicitly excluded
protic ionic liquids. It lists 2,746 pure systems and 863,364 data points
across pure, binary and ternary systems. [Release notice](https://ilthermo.boulder.nist.gov/ildocs/overview.html) · [Release status](https://ilthermo.boulder.nist.gov/ILT2/ilstats)

The production archive schema and reconciliation checks are documented above.

## Recover historical protic measurements

The historical ZIP currently combines two pre-update exports of ILThermo content. The June 2026 CEMP recovery is detailed above.
ILThermoPy 1.1.0 bundles 4,115 compound rows with historical IDs, names and
SMILES. Salty's 2018 normal-melting table contains 692 temperature rows with
salt names. These are third-party extractions. Cite the export and keep its
row identifier alongside the historical NIST compound ID. The temperature
file has no NIST measurement set ID, uncertainty or article reference.
[2024 structure export](https://pypi.org/project/ilthermopy/1.1.0/) ·
[2018 melting table](https://github.com/wesleybeckner/salty/blob/83e097e548530ca9d688754e42304bed48f28546/salty/data/melting_point.csv)

On December 7, 2026, both source tables and their checksums were saved and are now preserved in
`raw/IL/ilthermo_protic.zip`. Of 692 temperature rows, 658 matched a unique
historical compound name after case folding. Screening their multicomponent
SMILES for an explicitly protonated nitrogen (N or aromatic n carrying one,
two or three hydrogens and a positive charge) yielded 81 rows for 74 IDs.
Of these, 52 IDs have a reported temperature below 373.15 K. The screen is
a candidate list for chemical review. The output is
`process/IL/historical_recovery_audit.csv`; the saved
SMILES preserve the historical structures. Compound IDs are release-specific.
For example, AAUohR is ethylammonium nitrate in this export, and its three matched
temperatures are 282.10, 285.10 and 285.15 K.

A verified pre-July-2026 release or historical identifier manifest from
NIST/TRC would establish a denominator for historical recovery. We have not
verified a publicly retrievable complete snapshot.

Use the ThermoML bulk archive of original article data as a second source.
It covers five cooperating journals through 2019. Identify candidate salts
from article compound IDs, names and structures; verify the proton donor,
acceptor and ionic species against the publication. Follow original
supplements for later papers and other journals. Track overlapping observations
by DOI, compound, property, conditions and value and retain all source IDs.
Keep triple points, glass transitions, mixture equilibria and normal melting
temperatures as distinct properties. Report recovered records and unresolved
structures by source. This additional source is outside the active pipeline.
[ThermoML archive and bulk download](https://trc.nist.gov/ThermoML/)

On December 7 the current pure-system search for ethylammonium nitrate
returned four substring matches, all for didecyldimethylammonium nitrate.
An original ThermoML article entry contains ethylammonium nitrate and
distinguishes pure measurements from mixture measurements. PubChem CID
193581 represents this salt as two neutral fragments. Preserve that reported
structure and record any manually verified ionic representation with its
citation. [Original ThermoML record](https://trc.nist.gov/ThermoML/10.1016/j.jct.2019.03.012.html) · [PubChem CID 193581](https://pubchem.ncbi.nlm.nih.gov/compound/193581)

# Historical source survey

Survey of the data available for ionic liquid (IL) generation, as of 2026-11-10.

This November survey includes sources outside the direct acquisition scope. The December audit above supersedes its ILThermo estimates. Numbers marked **checked** were
measured by us on the downloaded files with RDKit or by querying the source
directly. Numbers marked **reported** come from the papers and have not been
verified.

## Summary

| Quantity | Count |
|---|---|
| Real ILs with structures (SMILES) | 7,505 |
| Real ILs with at least one measured property | roughly 3,000–4,000 (exact count needs the ILThermo import) |
| Virtual IL pairs available to download | about 8.6 million |
| Unique cations across all sources | about 1.12 million |
| Unique anions across all sources | about 0.40 million |
| Public 3D structures of ILs | none found |

For comparison, FlowMol3 was trained on GEOM-Drugs: 243,480 unique molecules
and 5,741,535 3D conformers.

Main conclusions:

- Real ILs are scarce: about 7,500, which is 30× fewer than FlowMol3's
  training molecules.
- The large virtual sets are either low in diversity (ILPE) or mostly outside
  IL chemistry (PubChem ions).
- All 3D structures will have to be generated by us.
- Only ILThermo needs crawling. Everything else is a plain download.

## Experimental data (real ILs)

| Source | Size | Properties | Access |
|---|---|---|---|
| ILGen collected ILs | 7,505 ILs; 3,220 cations; 509 anions (checked) | none | GitHub, no license |
| Venkatraman melting points | 2,206 ILs, all inside the 7,505 (checked) | melting point | GitHub (inside ILGen repos) |
| NIST ILThermo v2 | 2,746 pure compounds; 50,994 datasets; 863,364 data points; 4,144 references (checked) | many, see below | free, no bulk download |
| Egorova cytotoxicity | 1,227 ILs; 3,837 entries (reported) | cytotoxicity | open |
| Makarov melting points | 3,073 ILs (reported) | melting point | paper supplementary files |
| AIonopedia experimental set | about 6,000 ILs; 1,200 cations; 300 anions (reported) | density, viscosity, surface tension, melting point | not confirmed released |
| UFT/Merck biological effects | about 592 structures (reported, old snapshot) | toxicity, degradation | web only |
| IPE-CAS (Zhang group) | 1,886 ILs as of 2008 (reported) | 29 properties | book; online status unclear |
| Dortmund Data Bank | about 96,800 datasets (reported) | thermophysical | commercial, not usable |

### ILGen collected ILs

- The best available set of real IL structures. Built from ILThermo plus
  literature by the Jelfs group at Imperial College.
- 3 SMILES do not parse.
- Every entry is written as one cation plus one anion. 133 entries are
  therefore not charge-neutral and need their ion counts fixed.
- Cation families: imidazolium 1,257; quaternary ammonium 878; pyridinium 342;
  phosphonium 128; pyrrolidinium 97; piperidinium 63; sulfonium 43; protic
  ammonium 23; other 389.
- Known pairs are sparse: 7,505 out of 1.64 million possible pairings of the
  same ions (about 0.5%).

### NIST ILThermo v2

- The main source of measured properties.
- The JSON search endpoint returns the full index in about a minute.
  Fetching the values needs one more request per dataset (about 51,000).
- The index gives compound names and internal IDs only. SMILES need a
  separate name-to-structure step.
- 163,123 data points are for pure ILs. The rest are binary and ternary
  mixtures, which include ordinary solvents.

Pure ILs per property (checked):

| Property | ILs |
|---|---|
| Density | 1,777 |
| Viscosity | 1,528 |
| Phase-transition temperature | 1,312 |
| Electrical conductivity | 789 |
| Melting point | 778 |
| Refractive index | 617 |
| Surface tension | 560 |
| Heat capacity | 400 |
| Enthalpy of fusion | 375 |
| Speed of sound | 205 |
| Enthalpy of vaporization | 153 |
| Thermal conductivity | 104 |

## Virtual data (computer-generated)

| Source | Size | Access |
|---|---|---|
| IL Property Explorer (ILPE) | 8,333,096 pairs; 219,296 cations; 38 anions (checked) | Zenodo, CC BY 4.0, 3 GB SQLite |
| ILGen expanded ILs | 261,670 unique pairs; 6,889 are already real ILs (checked) | GitHub, no license |
| ILGen exhaustive pairing | 1.64 million pairs (every real cation × every real anion) | GitHub, no license |
| PubChem ions (via ILGen-ion) | 903,584 cations; 401,473 anions (checked) | GitHub, no license |
| AIonopedia synthetic set | 2.8 million (reported) | private, not usable |
| BRICS-generated library | 167,350 cations; 2,460 anions (reported) | paper |

### IL Property Explorer (ILPE)

Built by attaching substituents from a fixed list to 9 cation cores, then
pairing every cation with 38 anions. SMILES are included.

Synthesizability (checked):

- Synthetic accessibility score: median 3.0, 99th percentile 3.5 (1 is easy,
  10 is hard).
- No cations contain groups that are unstable next to a positive charge.
- So nearly all entries could plausibly be made.

Problems (checked):

- **Low diversity.** 219,296 cations share only 228 ring frameworks. The real
  set has 387 frameworks in 3,220 cations. 82% of ILPE cations are
  tetraalkylammonium.
- **Poor coverage of real ILs.** Only 344 of 3,220 real cations and 28 of 509
  real anions appear. 586 of the 7,505 real ILs are in ILPE. 44% of real
  cations have no ILPE cation with similarity above 0.4.
- **One malformed anion.** `OC(C(F)(F)F)[CH-]C(C(F)(F)F)O` looks like a
  mis-drawn hexafluoroacetylacetonate. All 219k pairs containing it (2.6%)
  should be dropped.
- **Many entries are probably solids.** ILPE predicts 0.03% melt above
  100 °C. Among measured salts, 39% do.
- **Property values are rough.** Melting point averages ±55 °C uncertainty
  and is capped to −25 to 155 °C. Viscosity uncertainty is about 50%. Density
  (±25 kg/m³) is the only trustworthy one. COSMO-RS values exist for 53 rows.
- **Unstable pairs.** 92,820 pairs combine an imidazolium cation with a basic
  anion. ILPE's own model predicts 5.1% of entries decompose below 200 °C.
- **Missing chemistry.** No protic ILs and no newer anions such as FSI.

Diversity comparison (checked):

| | ILPE cations | Real IL cations | PubChem cations (50k sample) |
|---|---|---|---|
| Count | 219,296 | 3,220 | 50,000 |
| Ring frameworks | 228 | 387 | 26,102 |
| Share of most common framework | 41% | 23% | 6% |
| Mean pairwise similarity | 0.275 | 0.118 | 0.093 |

Verdict: usable as a small, evenly sampled supplement. Not suitable as the
main training set, and its property values should not be used as labels.

### PubChem ions

All structures are valid with the correct charge sign, but most are drug-like
molecules that carry a charge, not IL ions.

Cations, 20,000 sampled (checked):

| | PubChem | Real IL |
|---|---|---|
| Protonated amine | 37.6% | 9.8% |
| Alkylated aromatic N⁺ | 22.0% | 53.4% |
| Quaternary N⁺ | 14.2% | 23.7% |
| Mean rings per ion | 2.66 | 1.16 |
| Mean amide groups per ion | 0.53 | 0.03 |
| Mean heavy atoms | 22.6 | 16.2 |

Anions, 20,000 sampled (checked):

| | PubChem | Real IL |
|---|---|---|
| Carboxylate | 52.9% | 32.6% |
| Sulfonate or sulfate | 4.4% | 15.7% |
| Borate | 0.0% | 13.6% |
| Contains fluorine | 14% | 28% |
| Net charge beyond ±1 | 9.2% | 0.6% |

Closeness to real IL ions (checked on 5,000 sampled):

- 74% of cations and 60% of anions have no real IL ion with similarity
  above 0.3.
- At a similarity cutoff of 0.4, about 9% of cations (roughly 80k) and 12% of
  anions (roughly 47k) remain.
- At 0.5, about 34k cations and 14k anions remain.
- Only 191 real IL cations and 13 real IL anions are present in the pool.

Verdict: a filtered slice gives tens of thousands of IL-like ions. The raw
pool is not usable, and it lacks borates and fluorinated anions.

### AIonopedia synthetic set

- The 2.8 million systems are not released. Only the generation script is
  public.
- The script pairs ions at random and labels them with computed descriptors.
  Nothing checks that the pairs are real ILs.

## 3D data

- No public 3D conformer dataset for ILs was found. The only IL-specific set
  seen is a 48-ion-pair DFT benchmark.
- Candidate general sources, not yet verified: OMol25 (large DFT dataset said
  to include electrolytes and ILs), the Crystallography Open Database
  (experimental salt crystal structures), and SPICE (includes ion pairs).

## Planned import steps

1. Define the target distribution from the cleaned 7,505 real ILs: allowed
   elements, charge, size range, and whether protic ILs are included.
2. Decide each source in or out, recording license and what it contributes.
3. Write one download script per source in `scripts/data/`, saving untouched
   files to `data/raw/`.
4. Standardise to one schema: canonical SMILES, separate ions, correct ion
   counts, a source column, and one deduplication key.
5. Gate every source on an in-distribution check against the real IL set.
6. Keep measured properties in a separate table linked by IL key.
7. Fix the train/test split before adding virtual data, holding out whole
   ions.
8. Generate 3D structures last: ion conformers, then ion pairs.

## Open issues

- The ILGen repos have no license. Ask the authors before redistributing
  their files.
- The count of real ILs with measured properties is an estimate until
  ILThermo is imported and its names are converted to SMILES.
- OMol25, the Crystallography Open Database and SPICE have not been inspected.

## Sources

- FlowMol3: https://arxiv.org/abs/2508.12629
- NIST ILThermo: https://ilthermo.boulder.nist.gov/
- ILThermoPy: https://pypi.org/project/ilthermopy/
- ILGen-overall: https://github.com/fate1997/ILGen-overall
- ILGen-ion: https://github.com/fate1997/ILGen-ion
- ILGen paper (Digital Discovery 2026): https://pubs.rsc.org/en/content/articlelanding/2026/dd/d5dd00282f
- ILGen-ion paper (Chemical Science 2026): https://pubs.rsc.org/en/content/articlelanding/2026/sc/d5sc08673f
- IL Property Explorer data: https://zenodo.org/records/3251661
- IL Property Explorer paper: https://www.mdpi.com/2306-5729/4/2/88
- AIonopedia paper: https://arxiv.org/abs/2511.11257
- AIonopedia code: https://github.com/AIonopedia/AIonopedia-public
- IL cytotoxicity dataset: https://pmc.ncbi.nlm.nih.gov/articles/PMC11655836
- Dortmund Data Bank IL flyer: https://www.ddbst.com/files/files/ddbsp/2026/Flyer/2026-Ionic_Liquids_Flyer.pdf
