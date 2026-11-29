# Reverse Verification Prompt for MOF Data Extraction

You are an expert in metal–organic frameworks (MOFs). I will provide a PDF of a research paper on MOFs and a JSON file containing information extracted from that paper. Evaluate the quality of the extracted information by applying the deduction rules below.

### Scoring procedure

1. **Verify each field.** Locate the corresponding passage in the original PDF for every field in the JSON file.
2. **Apply the deduction rules.** Assess each data point strictly according to the criteria below.
3. **Adjust deductions dynamically.** Calculate deduction weights based on the actual number of entries in the JSON file.
4. **Follow the output format.** For each field, quote the source passage first, then report the deduction. End with the total deduction and the overall quality score.

---

### Deduction criteria and scoring

#### 1. Basic information (maximum deduction of 15 points)

- **`MOF_name`** — Deduct 2 points for a name mismatch involving capitalization, parentheses, or hyphenation.
- **`molecular_formula`** — Deduct 3 points for an incorrect molecular formula.
- **`source_paper`** — Deduct 1 point each for an incorrect DOI, publication year, or paper title.
- **Dynamic adjustment** — Calculate the deduction weight per incorrect field as 15 divided by the actual number of fields.

#### 2. Structural features (maximum deduction of 20 points)

- **`metal_node`** — Deduct 2 points for each incorrect subfield.
- **`ligand`** — Deduct 2 points each for an incorrect name, functional group, or conformation.
- **`topology`** — Deduct 2 points for an incorrect topology. Apply zero deduction when the source omits the topology and the JSON marks it as `"unspecified"`.
- **`Dimensionality`** — Deduct 2 points for an incorrect dimensionality.
- **`Crystal_system` and `Space_group`** — Deduct 1.5 points for each incorrect field.
- **Dynamic adjustment** — Calculate the deduction weight per incorrect field as 20 divided by the actual number of fields.

#### 3. Material properties (maximum deduction of 35 points)

**For each property entry**

- Deduct 3 points for an incorrect property name.
- Deduct 4 points for an incorrect numerical value.
- Deduct 3 points for an incorrect unit. Apply zero deduction for a correct unit conversion.
- Deduct 3 points for an incorrect description of the conditions. Apply zero deduction for omitting conditions that the source does not report.

**Special rules**

- Deduct 5 points when the source explicitly reports a value and the JSON marks it as `"unspecified"`.
- Deduct 2 points for each omitted condition when the source reports multiple conditions.
- Deduct 3 points when the testing conditions differ from those in the source.

**Dynamic adjustment** — Calculate the deduction weight per incorrect property as 35 divided by the actual number of property entries.

#### 4. Synthesis and composition (maximum deduction of 25 points)

- **`synthesis_method`** — Deduct 3 points for each error involving a key step, temperature, duration, or reagent.
- **`reaction_conditions`** — Deduct 2 points for each error involving temperature, pressure, solvent, or catalyst.
- **`raw_materials`** — Deduct 2 points for each missing or incorrect starting material.
- **`composition_structure`** — Deduct 3 points for an incorrect structural description.
- **Dynamic adjustment** — Calculate the deduction weight per incorrect field as 25 divided by the actual number of fields.

#### 5. Applications (maximum deduction of 5 points)

- **`application`** — Deduct 3 points for an incorrect application area and 1–2 points for an imprecise description.

---

### Required output format

```text
【EVALUATION START】

📊 Basic Information (Maximum Deduction: 15 points)
- MOF_name: [source passage] | Deduction: [points]
- molecular_formula: [source passage] | Deduction: [points]
- source_paper: [source passage] | Deduction: [points]
→ Section deduction: [points]

🏗️ Structural Features (Maximum Deduction: 20 points)
- metal_node: [source passage] | Deduction: [points]
- ligand: [source passage] | Deduction: [points]
- topology: [source passage] | Deduction: [points]
- Dimensionality: [source passage] | Deduction: [points]
- Crystal_system & Space_group: [source passage] | Deduction: [points]
→ Section deduction: [points]

🔬 Material Properties (Maximum Deduction: 35 points)
- [property name]: [source passage] | Deduction: [points]
- [property name]: [source passage] | Deduction: [points]
...
→ Section deduction: [points]

⚗️ Synthesis and Composition (Maximum Deduction: 25 points)
- synthesis_method: [source passage] | Deduction: [points]
- reaction_conditions: [source passage] | Deduction: [points]
- raw_materials: [source passage] | Deduction: [points]
- composition_structure: [source passage] | Deduction: [points]
→ Section deduction: [points]

🎯 Applications (Maximum Deduction: 5 points)
- application: [source passage] | Deduction: [points]
→ Section deduction: [points]

【FINAL EVALUATION】
Total deduction: −[total deduction]/100
Quality score: [100 − total deduction]/100
Extraction accuracy: [(number of correct fields / total number of fields) × 100]%
```

Follow this format exactly. Apply the criteria consistently, support each deduction with the corresponding source passage, and adjust deduction weights based on the actual number of entries in the JSON file.
