# MOF-MinerPrompt

[简体中文](README.zh-CN.md)

MOF-MinerPrompt extracts structured material records from MOF literature, checks extraction evidence, publishes a searchable MOF database, and predicts conductivity classes for Cu-based MOFs from ligand descriptors.
To use the online tools, visit [SimLDQM.cn](https://simldqm.cn/).

For copyright reasons, the original literature test materials are withheld. 

## Repository contents

| Directory | Contents |
| --- | --- |
| [01-ape](01-ape) | Automated prompt engineering for conductive, magnetic, and catalytic MOFs, selected prompts, batch preparation, and quotation checks |
| [02-scoring](02-scoring) | Reverse-verification prompt and archived per-paper evaluations for GPT-4.1 and DeepSeek-V3.2 |
| [03-database](03-database) | V3 JSON.GZ snapshot, linked material and measurement tables, 12 property subsets, schema, and a browser |
| [04-machine-learning](04-machine-learning) | Curated 106-record dataset, early-stopping GAN, model training and SHAP, current RF checkpoint, and historical 80/26 LightGBM artifacts |
| [05-demo](05-demo) | Four small command-line examples |

## Run the demos

Run the commands from the repository root. The first three use only the Python 3.9+ standard library. The predictor uses the checkpoint's Python 3.7.12 environment. All default examples run offline.

### 1. APE extraction

~~~text
python 05-demo/ape_demo.py
~~~

The runner rebuilds the input batches from three synthetic text excerpts and checks quotations in saved example extractions. The fixtures cover conductive, magnetic, and catalytic MOFs. It writes packed inputs and checked results to demo-output/ape.

Pass --live to run a new extraction using the packaged prompts. The API key comes from MOF_MINERPROMPT_API_KEY or an interactive prompt. The separate optimize command fits prompts against annotated development and holdout papers. See [APE commands and input format](01-ape/multi-domain/README.md).

### 2. Extraction evaluation

~~~text
python 05-demo/scoring_demo.py
python 05-demo/scoring_demo.py --example
~~~

The first command recomputes mean per-paper accuracy and field totals from the archived 20-paper tables. The DeepSeek-V3.2 row-level error ratio is 6/557, while its published Total row shows 6/537. The demo prints both. The second command uses the APE workflow's evidence-and-field matcher on two annotated electrical conductivity values from the synthetic conductive excerpt.

The archived tables use a separate [reverse-verification prompt](02-scoring/prompt.md) for checking extracted JSON against the source PDF and assigning deductions.

### 3. Database search

~~~text
python 05-demo/database_demo.py --query "Ni3(HITP)2" --property "electrical conductivity" --limit 3
~~~

The example searches names, formulae, article titles, and DOIs, then joins observations by record_id. Results include the reported values, original units, conditions, DOI, and source citation. The V3 snapshot contains 17,192 material records and the CSV export contains 78,432 measurement rows. Open [03-database/index.html](03-database/index.html) locally for the interactive browser.

### 4. Conductivity prediction

Activate a Python 3.7.12 environment, then run:

~~~text
python -m pip install -r 05-demo/requirements.txt
python 05-demo/predict_demo.py
~~~

The script applies the archived descriptor preprocessing and runs the bundled random forest. The default OH-DBT example gives a high-class score of about 0.7465. Pass --smiles to supply a ligand. The model was fitted to Cu-based systems. Its score is uncalibrated, and the high class corresponds to conductivity at or above 1e-4 S/cm.

## Reproduce the current modeling workflow

In a working copy, install the [full pinned dependencies](04-machine-learning/code/requirements.txt) in Python 3.7.12. The first command checks the 183 descriptors reconstructed from dataset.csv. The training command uses the provided GAN fold caches, refits the random forest, writes leave-one-out outputs, and saves the final models. Run SHAP after training has created the results.

~~~text
python 04-machine-learning/code/make_features.py --verify-dataset
python 04-machine-learning/code/train_models.py --refit-rf
python 04-machine-learning/code/shap_analysis.py
~~~

Use --regenerate-gan with the training command to retrain the GAN pools and compare the generated vectors with the provided caches. The historical LightGBM replay in 26-80sample expects original_work_set_20251028_123020.csv. The published directory currently includes the augmented training and held-out test tables.

## Database JSON field dictionary

The [V3 database](03-database/data/database-v3.json.gz) contains a `records` array of 17,192 material records. Missing fields, `null` values and source placeholders such as `unspecified` are retained.

### Material records

| Field | Meaning |
| --- | --- |
| `record_id` | Stable material record identifier. Joins the material and measurement CSV files. |
| `MOF_name`, `molecular_formula` | Extracted material name and chemical formula. |
| `source_paper`, `resolved_source_paper` | Extracted paper metadata and optional independently resolved source metadata. |
| `metal_node`, `ligand` | Metal-node and ligand descriptions. Depending on the record, these can be an object, list, or text. |
| `topology`, `Dimensionality`, `Crystal_system`, `Space_group` | Reported network topology, framework dimensionality, crystal system and space group. |
| `dimensionality`, `crystal_structure`, `crystal_system`, `space_group`, `Space_ group`, `Space_space` | Additional structure metadata and retained legacy key spellings. |
| `properties` | Reported property groups and their measurements. See the measurement fields below. |
| `synthesis_method`, `reaction_conditions`, `raw_materials`, `composition_structure` | Synthesis method, reported reaction parameters, starting materials, and composition or structural description. |
| `application`, `advantage` | Reported uses and stated advantages of the material. |
| `main_class`, `subclasses`, `sample_states` | Main material class, finer labels, and sample forms or states. `main_class` can be `null`. |
| `is_cmof`, `conductivity_kind` | Curated conductivity-related flag and list of conduction types such as electronic, protonic, or ionic. `null` in `is_cmof` represents an unresolved label. |
| `test_info` | Standardized condition summaries linked to measurements by zero-based indices. |
| `guest_species`, `bond_lengths`, `characterization_methods`, `hydrogen_bonding` | Optional chemistry and characterization details. |
| `MOFs`, `MOF_entries` | Occasional legacy arrays containing nested material extractions. |
| `SI_coverage`, `extraction_scope` | Observed supporting information coverage and extraction scope. |

### Nested material fields

| Field | Meaning |
| --- | --- |
| `source_paper.year`, `source_paper.doi`, `source_paper.name`, `source_paper.title`, `source_paper.file_name`, `source_paper.authors`, `source_paper.journal`, `source_paper.reference` | Publication year and DOI, title or source name, file name, author and journal information, and citation as available. |
| `resolved_source_paper.name`, `resolved_source_paper.doi` | Title and DOI for an independently resolved source. |
| `metal_node.metal_connector`, `metal_node.oxidation_state`, `metal_node.coordination`, `metal_node.coordination_geometry`, `metal_node.coordination_number` | Reported metal connector, oxidation state, coordination description, geometry, and number. |
| `metal_node.cluster_type`, `metal_node.cluster`, `metal_node.open_metal_site`, `metal_node.open_etal_site`, `metal_node.crystal_structure`, `metal_node.molar_ratio`, `metal_node.connectivity` | Cluster, open-site, structure, ratio and connectivity information. `open_etal_site` is a legacy spelling. These fields can also appear inside metal-node array elements. |
| `ligand.name`, `ligand.abbreviation`, `ligand.full_name`, `ligand.functional_groups`, `ligand.functionalization`, `ligand.conformation`, `ligand.conformation1`, `ligand.molecular_size`, `ligand.deprotonation_state`, `ligand.role` | Ligand identity, chemistry, conformation, size, deprotonation and role, including when the ligand is an array element. |
| `test_info[].property_index_0_based`, `test_info[].value_index_0_based` | Position of the associated property and measurement within the record. |
| `test_info[].sample_state`, `test_info[].temperature`, `test_info[].humidity`, `test_info[].atmosphere`, `test_info[].electrolyte_or_medium`, `test_info[].pH`, `test_info[].frequency`, `test_info[].measurement_method`, `test_info[].pretreatment` | Standardized per-measurement test metadata where available. |

### Properties and measurements

| Field | Meaning |
| --- | --- |
| `properties[].name`, `properties[].kind`, `properties[].conductivity_kind` | Property label and optional property or conduction categories. |
| `properties[].values` | Usually an array of measurement objects. A few legacy entries use a single object. |
| `properties[].values[].value`, `properties[].values[].unit` | Measurement value and original unit. The value is typically text and can retain a bound, such as `<1e-10`. |
| `properties[].values[].conditions`, `properties[].values[].test_conditions_round3` | Original test conditions and supplemental Round 3 test metadata. The original field may hold an object, array, or text. |
| `properties[].values[].origin`, `properties[].values[].method`, `properties[].values[].functional`, `properties[].values[].value_range` | Optional reported provenance and method details, computational functional, and range. |
| `properties[].values[].name`, `properties[].values[].values` | Nested property label and measurements retained in some legacy structures. |
| `properties[].value`, `properties[].unit`, `properties[].conditions` | Legacy direct-value representation. |
| `properties[].synthesis_method`, `properties[].reaction_conditions`, `properties[].raw_materials`, `properties[].composition_structure`, `properties[].application`, `properties[].advantage` | Record-level information that sometimes occurs within a legacy property object. |

Original conditions and reaction conditions allow paper-specific keys. Common keys include temperature, solvent, pressure, test method, and electrolyte. The observed keys in `test_conditions_round3` are listed below.

`atmosphere`, `calculation_method`, `current_density`, `electrode_configuration`, `electrode_material`, `electrolyte`, `frequency_range`, `heating_rate`, `illumination`, `instrument`, `measurement_duration`, `measurement_method`, `other`, `pressure`, `pretreatment`, `relative_humidity`, `sample_form`, `sample_orientation`, `scan_rate`, `temperature`, `voltage_range`

### Property subsets

| Field | Meaning |
| --- | --- |
| `material_name`, `value`, `unit` | Material name, property value, and original unit for one subset row. |
| `source`, `source.doi`, `source.name`, `source.title`, `source.year`, `source.file_name`, `source.authors`, `source.journal` | Citation metadata. The source can be `null` and individual citation fields are optional. |
| `test_conditions.original`, `test_conditions.v3_supplement` | Original and supplemental test conditions for a subset row. |

## File index

### Root files

| File | Purpose |
| --- | --- |
| [`.gitignore`](.gitignore) | Local output and Python cache exclusions. |
| [`README.md`](README.md) | English project guide. |
| [`README.zh-CN.md`](README.zh-CN.md) | Simplified Chinese project guide. |

### 01-ape

| File | Purpose |
| --- | --- |
| [`multi-domain/README.md`](01-ape/multi-domain/README.md) | Batch extraction and prompt optimization commands. |
| [`multi-domain/run_ape.py`](01-ape/multi-domain/run_ape.py) | API-backed extraction, prompt optimization, and evidence-aware scoring. |
| [`multi-domain/prepare_batch.py`](01-ape/multi-domain/prepare_batch.py) | Splits Markdown or text into identifiable evidence blocks. |
| [`multi-domain/check_batch.py`](01-ape/multi-domain/check_batch.py) | Groups results and flags missing literal source evidence. |
| [`multi-domain/config/seed.txt`](01-ape/multi-domain/config/seed.txt) | Seed prompt for optimization. |
| [`multi-domain/config/template.json`](01-ape/multi-domain/config/template.json) | Extraction output template. |
| [`multi-domain/config/profiles.json`](01-ape/multi-domain/config/profiles.json) | Rules and priorities for each domain. |
| [`multi-domain/prompts/conductive.txt`](01-ape/multi-domain/prompts/conductive.txt) | Selected prompt for conductive MOFs. |
| [`multi-domain/prompts/magnetic.txt`](01-ape/multi-domain/prompts/magnetic.txt) | Selected prompt for magnetic MOFs. |
| [`multi-domain/prompts/catalytic.txt`](01-ape/multi-domain/prompts/catalytic.txt) | Selected prompt for catalytic MOFs. |

### 02-scoring

| File | Purpose |
| --- | --- |
| [`prompt.md`](02-scoring/prompt.md) | PDF-based reverse-verification rubric. |
| [`GPT-4.1_accuracy.csv`](02-scoring/GPT-4.1_accuracy.csv) | GPT-4.1 per-paper scores and field error counts. |
| [`DeepSe ek-v3.2_accuracy.csv`](02-scoring/DeepSe%20ek-v3.2_accuracy.csv) | DeepSeek-V3.2 per-paper scores and field error counts. |
| [`.gitkeep`](02-scoring/.gitkeep) | Git directory placeholder. |

### 03-database

| File | Purpose |
| --- | --- |
| [`index.html`](03-database/index.html) | Static database browser and download interface. |
| [`catalog.js`](03-database/catalog.js) | Bundled catalog and release metadata read by the browser. |
| [`browse.js`](03-database/browse.js) | Search, filters, pagination and rendering. |
| [`styles.css`](03-database/styles.css) | Styles for the static browser. |
| [`manifest.json`](03-database/manifest.json) | Public release version, row counts, database checksum and subset download paths. |
| [`data/database-v3.json.gz`](03-database/data/database-v3.json.gz) | Full compressed V3 snapshot. |
| [`data/database.schema.json`](03-database/data/database.schema.json) | JSON Schema for the snapshot structure and selected fields. |
| [`data/materials.csv`](03-database/data/materials.csv) | Flat table with one row per material record. |
| [`data/measurements.csv`](03-database/data/measurements.csv) | Flat table with original and supplemental conditions. |
| [`subset/01_electrical_conductivity.json`](03-database/subset/01_electrical_conductivity.json) | Electrical conductivity. |
| [`subset/02_surface_area.json`](03-database/subset/02_surface_area.json) | Surface area. |
| [`subset/03_specific_capacity.json`](03-database/subset/03_specific_capacity.json) | Specific capacity. |
| [`subset/04_specific_capacitance.json`](03-database/subset/04_specific_capacitance.json) | Specific capacitance. |
| [`subset/05_pore_size.json`](03-database/subset/05_pore_size.json) | Pore size. |
| [`subset/06_overpotential.json`](03-database/subset/06_overpotential.json) | Overpotential. |
| [`subset/07_pore_volume.json`](03-database/subset/07_pore_volume.json) | Pore volume. |
| [`subset/08_charge_transfer_resistance.json`](03-database/subset/08_charge_transfer_resistance.json) | Charge-transfer resistance. |
| [`subset/09_activation_energy.json`](03-database/subset/09_activation_energy.json) | Activation energy. |
| [`subset/10_tafel_slope.json`](03-database/subset/10_tafel_slope.json) | Tafel slope. |
| [`subset/11_band_gap.json`](03-database/subset/11_band_gap.json) | Band gap. |
| [`subset/12_energy_density.json`](03-database/subset/12_energy_density.json) | Energy density. |

### 04-machine-learning

| File | Purpose |
| --- | --- |
| [`data/dataset.csv`](04-machine-learning/data/dataset.csv) | The 106 selected modeling observations and measurement metadata. |
| [`models/random_forest_core140_full106.joblib`](04-machine-learning/models/random_forest_core140_full106.joblib) | Full-fit random forest and its fitted descriptor preprocessing. |
| [`code/common.py`](04-machine-learning/code/common.py) | Shared input validation, preprocessing, estimators and metrics. |
| [`code/fit_rf.py`](04-machine-learning/code/fit_rf.py) | Refit one random-forest validation fold and check its archived prediction. |
| [`code/gan.py`](04-machine-learning/code/gan.py) | Conditional GAN with early stopping and best-weight restoration. |
| [`code/make_features.py`](04-machine-learning/code/make_features.py) | Compute RDKit descriptors from ligand SMILES. |
| [`code/requirements.txt`](04-machine-learning/code/requirements.txt) | Pinned training and SHAP dependencies. |
| [`code/selected106.json`](04-machine-learning/code/selected106.json) | Frozen row IDs, descriptor order and data fingerprints. |
| [`code/shap_analysis.py`](04-machine-learning/code/shap_analysis.py) | Full-fit and held-out SHAP analysis. |
| [`code/train_models.py`](04-machine-learning/code/train_models.py) | Leave-one-out training, metric aggregation and final-model fitting. |
| `cache/gan_folds/heldout_*.joblib` | 106 per-fold cache files with training-only GAN vectors, retained source IDs and archived probabilities. |
| [`cache/gan_folds/1`](04-machine-learning/cache/gan_folds/1) | Repository placeholder. The training code opens the numbered joblib caches. |
| [`26-80sample/80_26_workflow.py`](04-machine-learning/26-80sample/80_26_workflow.py) | Historical split, augmentation and classifier training code. |
| [`26-80sample/lightgbm_80_26.py`](04-machine-learning/26-80sample/lightgbm_80_26.py) | Historical LightGBM replay and optional refit. |
| [`26-80sample/set/augmented_work_set_20251028_123020.csv`](04-machine-learning/26-80sample/set/augmented_work_set_20251028_123020.csv) | Archived augmented training features and class labels. |
| [`26-80sample/set/test_set_20251028_123020.csv`](04-machine-learning/26-80sample/set/test_set_20251028_123020.csv) | Archived fixed 26-record test features and labels. |
| [`26-80sample/models/lgb_model_20251028_110128.joblib`](04-machine-learning/26-80sample/models/lgb_model_20251028_110128.joblib) | Archived 48-feature LightGBM checkpoint. |
| [`26-80sample/models/metadata_20251028_110128.json`](04-machine-learning/26-80sample/models/metadata_20251028_110128.json) | Checkpoint date, feature count and reported metrics. |

### 05-demo

| File | Purpose |
| --- | --- |
| [`ape_demo.py`](05-demo/ape_demo.py) | Offline evidence replay or optional live extraction. |
| [`scoring_demo.py`](05-demo/scoring_demo.py) | Recompute archived scoring totals or score a synthetic example. |
| [`database_demo.py`](05-demo/database_demo.py) | Search V3 material and measurement CSVs. |
| [`predict_demo.py`](05-demo/predict_demo.py) | Predict from a ligand SMILES using the archived random forest. |
| [`requirements.txt`](05-demo/requirements.txt) | Minimal pinned dependencies for the prediction demo. |
| [`ape/batch-manifest.json`](05-demo/ape/batch-manifest.json) | Synthetic source file list and domain labels. |
| [`ape/batch-output.json`](05-demo/ape/batch-output.json) | Synthetic extraction responses in the normal batch format. |
| [`ape/sources/conductive.md`](05-demo/ape/sources/conductive.md) | Synthetic conductive MOF excerpt. |
| [`ape/sources/magnetic.md`](05-demo/ape/sources/magnetic.md) | Synthetic magnetic MOF excerpt. |
| [`ape/sources/catalytic.md`](05-demo/ape/sources/catalytic.md) | Synthetic catalytic MOF excerpt. |
