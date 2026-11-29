# MOF-MinerPrompt

[English](README.md)

MOF-MinerPrompt 从金属有机框架文献抽取结构化材料记录，核对抽取证据，提供可检索的 MOF 数据库，并根据配体描述符预测铜基 MOF 的电导率类别。
** 欢迎访问在线工具 [SimLDQM.cn](https://simldqm.cn/)。**

出于版权原因，本仓库不公开原始文献测试材料。

## 仓库目录

| 目录 | 内容 |
| --- | --- |
| [01-ape](01-ape) | 导电、磁性、催化 MOF 的自动提示词优化、已选提示词、批处理和原文引文核对 |
| [02-scoring](02-scoring) | 反向核验提示词，以及 GPT-4.1 和 DeepSeek-V3.2 的逐篇评测表 |
| [03-database](03-database) | V3 压缩 JSON、可关联的材料表和测量表、12 个属性子集、数据结构和网页浏览器 |
| [04-machine-learning](04-machine-learning) | 106 条建模数据、带早停的 GAN、训练和 SHAP、当前 RF 模型及历史 80/26 LightGBM 产物 |
| [05-demo](05-demo) | 四个命令行演示 |

## 运行演示

在仓库根目录执行。前三个演示使用 Python 3.9 或以上的标准库，预测演示使用模型对应的 Python 3.7.12 环境。四个默认演示都可离线运行。

### 1. APE 文献抽取

~~~text
python 05-demo/ape_demo.py
~~~

从导电、磁性和催化三段合成文本重新构建批输入，用保存的示例抽取结果重放证据检查。批输入和核查结果写入 demo-output/ape。

加 --live 可调用现有提示词进行新抽取。API 密钥从 MOF_MINERPROMPT_API_KEY 读取，或由用户交互输入。完整的 optimize 命令使用有标注的开发集和留出集优化提示词。[APE 命令和输入格式](01-ape/multi-domain/README.md)

### 2. 抽取评测

~~~text
python 05-demo/scoring_demo.py
python 05-demo/scoring_demo.py --example
~~~

第一条命令从仓库的两份 20 篇逐篇评测表复算篇均准确率与字段计数。DeepSeek-V3.2 的逐篇错误计数合计为 6/557，原表 Total 行为 6/537，脚本并列输出这两个数字。第二条命令用 APE 的字段与引文匹配器，对 合成导电示例中两条有标注的电导率进行评测。

归档评分表对应另一套反向核验流程，按原始 PDF 核对抽取 JSON 并按规则扣分。[反向核验提示词](02-scoring/prompt.md)

### 3. 数据库检索

~~~text
python 05-demo/database_demo.py --query "Ni3(HITP)2" --property "electrical conductivity" --limit 3
~~~

可以按材料名、化学式、论文题名或 DOI 检索。示例通过 record_id 关联测量，返回原始数值、单位、条件、DOI。V3 包含 17,192 条材料记录，CSV 导出包含 78,432 条测量记录。也可以直接打开本地网页检索。[数据库浏览器](03-database/index.html)

### 4. 电导率预测

激活 Python 3.7.12 环境后运行：

~~~text
python -m pip install -r 05-demo/requirements.txt
python 05-demo/predict_demo.py
~~~

脚本复用模型保存的描述符预处理，调用仓库中的随机森林。默认示例 OH-DBT 的高导电类别分数约为 0.7465，可用 --smiles 传入自己的配体。模型面向铜基 MOF，分数未经校准。高导电类别的阈值为 1e-4 S/cm。

## 复现当前机器学习流程

在工作副本中，用 Python 3.7.12 安装[完整依赖](04-machine-learning/code/requirements.txt)。先从 dataset.csv 重算并核对 183 个描述符，再用仓库提供的 GAN 折缓存重训 RF，输出留一结果及最终模型。训练生成结果后运行 SHAP。

~~~text
python 04-machine-learning/code/make_features.py --verify-dataset
python 04-machine-learning/code/train_models.py --refit-rf
python 04-machine-learning/code/shap_analysis.py
~~~

训练时可加 --regenerate-gan 重训生成器，并与所附折缓存对照。26-80sample 下的历史 LightGBM 回放需要 original_work_set_20251028_123020.csv。当前发布目录包含增强训练表和留出测试表。

## 数据库 JSON 字段说明

[V3 数据库](03-database/data/database-v3.json.gz)的 `records` 数组包含 17,192 条材料记录。缺失信息可能表现为字段缺省、`null` 或 `unspecified` 等原有文本。

### 材料记录

| 字段 | 说明 |
| --- | --- |
| `record_id` | 材料记录的稳定 ID，用于关联材料表与测量表。 |
| `MOF_name`, `molecular_formula` | 抽取的材料名称与化学式。 |
| `source_paper`, `resolved_source_paper` | 抽取的来源论文信息及独立定位成功时补充的来源信息。 |
| `metal_node`, `ligand` | 金属节点和配体信息，按记录可能为对象、数组或文本。 |
| `topology`, `Dimensionality`, `Crystal_system`, `Space_group` | 报道的网络拓扑、框架维度、晶系及空间群。 |
| `dimensionality`, `crystal_structure`, `crystal_system`, `space_group`, `Space_ group`, `Space_space` | 补充晶体结构信息及历史抽取中保留的字段拼写。 |
| `properties` | 报道的属性组及其测量条目。见下方测量字段。 |
| `synthesis_method`, `reaction_conditions`, `raw_materials`, `composition_structure` | 合成方法、反应参数、原料及组成或结构描述。 |
| `application`, `advantage` | 报道的材料用途及所述优势。 |
| `main_class`, `subclasses`, `sample_states` | 材料主类、细分类标签和样品形态或状态。`main_class` 可为 `null`。 |
| `is_cmof`, `conductivity_kind` | 整理得到的导电相关标记及电子导电、质子导电或离子导电等类别。`is_cmof` 为 `null` 表示标记未确定。 |
| `test_info` | 按从零开始的下标指向测量条目的标准化测试条件摘要。 |
| `guest_species`, `bond_lengths`, `characterization_methods`, `hydrogen_bonding` | 可选的客体物种、键长、表征方法和氢键信息。 |
| `MOFs`, `MOF_entries` | 少数旧记录保留的嵌套材料抽取数组。 |
| `SI_coverage`, `extraction_scope` | 已发现的补充材料覆盖情况及抽取范围。 |

### 材料嵌套字段

| 字段 | 说明 |
| --- | --- |
| `source_paper.year`, `source_paper.doi`, `source_paper.name`, `source_paper.title`, `source_paper.file_name`, `source_paper.authors`, `source_paper.journal`, `source_paper.reference` | 发表年份与 DOI、论文题名或来源名、原文件名、作者、期刊和文献引用，按实际可得情况记录。 |
| `resolved_source_paper.name`, `resolved_source_paper.doi` | 独立定位的来源题名及 DOI。 |
| `metal_node.metal_connector`, `metal_node.oxidation_state`, `metal_node.coordination`, `metal_node.coordination_geometry`, `metal_node.coordination_number` | 报道的金属连接节点、氧化态、配位描述、配位几何和配位数。 |
| `metal_node.cluster_type`, `metal_node.cluster`, `metal_node.open_metal_site`, `metal_node.open_etal_site`, `metal_node.crystal_structure`, `metal_node.molar_ratio`, `metal_node.connectivity` | 团簇、开放位点、结构、摩尔比和连接性信息。`open_etal_site` 为历史拼写。金属节点本身为数组时，相同字段可出现在数组元素中。 |
| `ligand.name`, `ligand.abbreviation`, `ligand.full_name`, `ligand.functional_groups`, `ligand.functionalization`, `ligand.conformation`, `ligand.conformation1`, `ligand.molecular_size`, `ligand.deprotonation_state`, `ligand.role` | 配体名称、缩写、全名、官能团、功能化、构象、大小、去质子化状态及作用，也可出现在配体数组元素中。 |
| `test_info[].property_index_0_based`, `test_info[].value_index_0_based` | 关联的属性和测量在记录中的位置，均从零开始。 |
| `test_info[].sample_state`, `test_info[].temperature`, `test_info[].humidity`, `test_info[].atmosphere`, `test_info[].electrolyte_or_medium`, `test_info[].pH`, `test_info[].frequency`, `test_info[].measurement_method`, `test_info[].pretreatment` | 标准化后的单条测量测试信息，按可得情况记录。 |

### 属性及测量

| 字段 | 说明 |
| --- | --- |
| `properties[].name`, `properties[].kind`, `properties[].conductivity_kind` | 属性名称及可选的属性类别或导电类型。 |
| `properties[].values` | 一般是测量对象数组，少数历史条目使用单个对象。 |
| `properties[].values[].value`, `properties[].values[].unit` | 测量值及原始单位。数值通常以文本保存，可保留 `<1e-10` 之类的上限。 |
| `properties[].values[].conditions`, `properties[].values[].test_conditions_round3` | 原始测试条件和第三轮补充的测试信息。原始字段可能是对象、数组或文本。 |
| `properties[].values[].origin`, `properties[].values[].method`, `properties[].values[].functional`, `properties[].values[].value_range` | 可选的测量来源、方法细节、计算泛函和取值范围。 |
| `properties[].values[].name`, `properties[].values[].values` | 少数旧结构中保留的嵌套属性名称和测量。 |
| `properties[].value`, `properties[].unit`, `properties[].conditions` | 旧数据直接在属性对象层保存数值、单位及条件的表示方式。 |
| `properties[].synthesis_method`, `properties[].reaction_conditions`, `properties[].raw_materials`, `properties[].composition_structure`, `properties[].application`, `properties[].advantage` | 少量历史记录将合成、反应条件、原料、组成、用途和优势放在属性对象内。 |

原始测试条件和反应条件保留各论文自有的字段。常见字段包括温度、溶剂、压力、测试方法及电解质。`test_conditions_round3` 实际出现的字段列在下方。

`atmosphere`, `calculation_method`, `current_density`, `electrode_configuration`, `electrode_material`, `electrolyte`, `frequency_range`, `heating_rate`, `illumination`, `instrument`, `measurement_duration`, `measurement_method`, `other`, `pressure`, `pretreatment`, `relative_humidity`, `sample_form`, `sample_orientation`, `scan_rate`, `temperature`, `voltage_range`

### 属性子集

| 字段 | 说明 |
| --- | --- |
| `material_name`, `value`, `unit` | 属性子集中单条记录的材料名、属性值和原始单位。 |
| `source`, `source.doi`, `source.name`, `source.title`, `source.year`, `source.file_name`, `source.authors`, `source.journal` | 来源文献信息，包括 DOI、题名、年份、文件名、作者和期刊。`source` 可为 `null`，各引用字段按可得情况记录。 |
| `test_conditions.original`, `test_conditions.v3_supplement` | 属性子集中单条记录的原始测试条件及 V3 补充条件。 |

## 文件索引

### 根目录文件

| 文件 | 用途 |
| --- | --- |
| [`.gitignore`](.gitignore) | 本地运行输出和 Python 缓存的忽略规则。 |
| [`README.md`](README.md) | 英文项目说明。 |
| [`README.zh-CN.md`](README.zh-CN.md) | 简体中文项目说明。 |

### 01-ape

| 文件 | 用途 |
| --- | --- |
| [`multi-domain/README.md`](01-ape/multi-domain/README.md) | 批量抽取及提示词优化命令。 |
| [`multi-domain/run_ape.py`](01-ape/multi-domain/run_ape.py) | 调用 API 抽取、优化提示词及按证据评分的入口。 |
| [`multi-domain/prepare_batch.py`](01-ape/multi-domain/prepare_batch.py) | 将 Markdown 或文本分成带 ID 的证据块。 |
| [`multi-domain/check_batch.py`](01-ape/multi-domain/check_batch.py) | 汇总抽取结果并标记缺少逐字证据的条目。 |
| [`multi-domain/config/seed.txt`](01-ape/multi-domain/config/seed.txt) | 优化起始提示词。 |
| [`multi-domain/config/template.json`](01-ape/multi-domain/config/template.json) | 抽取输出模板。 |
| [`multi-domain/config/profiles.json`](01-ape/multi-domain/config/profiles.json) | 各领域的抽取规则和优先项。 |
| [`multi-domain/prompts/conductive.txt`](01-ape/multi-domain/prompts/conductive.txt) | 导电 MOF 提示词。 |
| [`multi-domain/prompts/magnetic.txt`](01-ape/multi-domain/prompts/magnetic.txt) | 磁性 MOF 提示词。 |
| [`multi-domain/prompts/catalytic.txt`](01-ape/multi-domain/prompts/catalytic.txt) | 催化 MOF 提示词。 |

### 02-scoring

| 文件 | 用途 |
| --- | --- |
| [`prompt.md`](02-scoring/prompt.md) | 基于 PDF 原文的反向核验评分规则。 |
| [`GPT-4.1_accuracy.csv`](02-scoring/GPT-4.1_accuracy.csv) | GPT-4.1 逐篇得分及字段错误计数。 |
| [`DeepSe ek-v3.2_accuracy.csv`](02-scoring/DeepSe%20ek-v3.2_accuracy.csv) | DeepSeek-V3.2 逐篇得分及字段错误计数。 |
| [`.gitkeep`](02-scoring/.gitkeep) | Git 目录占位文件。 |

### 03-database

| 文件 | 用途 |
| --- | --- |
| [`index.html`](03-database/index.html) | 静态数据库检索与下载页面。 |
| [`catalog.js`](03-database/catalog.js) | 网页读取的预生成目录及发布元数据。 |
| [`browse.js`](03-database/browse.js) | 搜索、筛选、分页和渲染逻辑。 |
| [`styles.css`](03-database/styles.css) | 静态检索页面的样式。 |
| [`manifest.json`](03-database/manifest.json) | 公开版本号、记录数、数据库校验值及子集下载路径。 |
| [`data/database-v3.json.gz`](03-database/data/database-v3.json.gz) | 压缩后的完整 V3 库。 |
| [`data/database.schema.json`](03-database/data/database.schema.json) | 快照结构和部分字段的 JSON Schema。 |
| [`data/materials.csv`](03-database/data/materials.csv) | 每条材料记录一行的平面表。 |
| [`data/measurements.csv`](03-database/data/measurements.csv) | 逐条测量平面表，含原始和补充测试条件。 |
| [`subset/01_electrical_conductivity.json`](03-database/subset/01_electrical_conductivity.json) | 电导率。 |
| [`subset/02_surface_area.json`](03-database/subset/02_surface_area.json) | 比表面积。 |
| [`subset/03_specific_capacity.json`](03-database/subset/03_specific_capacity.json) | 比容量。 |
| [`subset/04_specific_capacitance.json`](03-database/subset/04_specific_capacitance.json) | 比电容。 |
| [`subset/05_pore_size.json`](03-database/subset/05_pore_size.json) | 孔径。 |
| [`subset/06_overpotential.json`](03-database/subset/06_overpotential.json) | 过电位。 |
| [`subset/07_pore_volume.json`](03-database/subset/07_pore_volume.json) | 孔体积。 |
| [`subset/08_charge_transfer_resistance.json`](03-database/subset/08_charge_transfer_resistance.json) | 电荷转移电阻。 |
| [`subset/09_activation_energy.json`](03-database/subset/09_activation_energy.json) | 活化能。 |
| [`subset/10_tafel_slope.json`](03-database/subset/10_tafel_slope.json) | 塔菲尔斜率。 |
| [`subset/11_band_gap.json`](03-database/subset/11_band_gap.json) | 带隙。 |
| [`subset/12_energy_density.json`](03-database/subset/12_energy_density.json) | 能量密度。 |

### 04-machine-learning

| 文件 | 用途 |
| --- | --- |
| [`data/dataset.csv`](04-machine-learning/data/dataset.csv) | 入选建模的 106 条记录及测量元数据。 |
| [`models/random_forest_core140_full106.joblib`](04-machine-learning/models/random_forest_core140_full106.joblib) | 完整数据拟合的随机森林及其配套描述符预处理。 |
| [`code/common.py`](04-machine-learning/code/common.py) | 共用的输入校验、预处理、模型定义和指标计算。 |
| [`code/fit_rf.py`](04-machine-learning/code/fit_rf.py) | 重训一个 RF 验证折并核对归档预测。 |
| [`code/gan.py`](04-machine-learning/code/gan.py) | 带早停和最佳权重恢复的条件 GAN。 |
| [`code/make_features.py`](04-machine-learning/code/make_features.py) | 从配体 SMILES 计算 RDKit 描述符。 |
| [`code/requirements.txt`](04-machine-learning/code/requirements.txt) | 训练及 SHAP 的固定依赖版本。 |
| [`code/selected106.json`](04-machine-learning/code/selected106.json) | 冻结的行 ID、描述符顺序和数据指纹。 |
| [`code/shap_analysis.py`](04-machine-learning/code/shap_analysis.py) | 完整拟合及留出样本的 SHAP 分析。 |
| [`code/train_models.py`](04-machine-learning/code/train_models.py) | 留一训练、指标汇总及最终模型拟合。 |
| `cache/gan_folds/heldout_*.joblib` | 106 个逐折缓存，含仅由训练折生成的向量、来源 ID 及归档预测概率。 |
| [`cache/gan_folds/1`](04-machine-learning/cache/gan_folds/1) | 仓库占位文件，训练脚本读取的是带编号的 joblib 缓存。 |
| [`26-80sample/80_26_workflow.py`](04-machine-learning/26-80sample/80_26_workflow.py) | 历史划分、数据增强和分类器训练代码。 |
| [`26-80sample/lightgbm_80_26.py`](04-machine-learning/26-80sample/lightgbm_80_26.py) | 历史 LightGBM 回放及可选重训。 |
| [`26-80sample/set/augmented_work_set_20251028_123020.csv`](04-machine-learning/26-80sample/set/augmented_work_set_20251028_123020.csv) | 历史增强训练集特征及类别。 |
| [`26-80sample/set/test_set_20251028_123020.csv`](04-machine-learning/26-80sample/set/test_set_20251028_123020.csv) | 历史固定 26 条测试集的特征及类别。 |
| [`26-80sample/models/lgb_model_20251028_110128.joblib`](04-machine-learning/26-80sample/models/lgb_model_20251028_110128.joblib) | 历史 48 特征 LightGBM 模型检查点。 |
| [`26-80sample/models/metadata_20251028_110128.json`](04-machine-learning/26-80sample/models/metadata_20251028_110128.json) | 模型保存日期、特征数及归档指标。 |

### 05-demo

| 文件 | 用途 |
| --- | --- |
| [`ape_demo.py`](05-demo/ape_demo.py) | 离线证据检查回放及可选在线抽取。 |
| [`scoring_demo.py`](05-demo/scoring_demo.py) | 复算归档评分表或评测合成示例。 |
| [`database_demo.py`](05-demo/database_demo.py) | 检索 V3 材料和测量 CSV。 |
| [`predict_demo.py`](05-demo/predict_demo.py) | 输入配体 SMILES 并调用归档随机森林预测。 |
| [`requirements.txt`](05-demo/requirements.txt) | 预测演示的最小固定依赖版本。 |
| [`ape/batch-manifest.json`](05-demo/ape/batch-manifest.json) | 合成文本文件清单及领域标签。 |
| [`ape/batch-output.json`](05-demo/ape/batch-output.json) | 使用正常批处理格式保存的合成抽取结果。 |
| [`ape/sources/conductive.md`](05-demo/ape/sources/conductive.md) | 导电 MOF 的合成示例文本。 |
| [`ape/sources/magnetic.md`](05-demo/ape/sources/magnetic.md) | 磁性 MOF 的合成示例文本。 |
| [`ape/sources/catalytic.md`](05-demo/ape/sources/catalytic.md) | 催化 MOF 的合成示例文本。 |
