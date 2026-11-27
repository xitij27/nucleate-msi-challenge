# Reference data (curated by hand)

## `tcga_tss_codes.csv`

Maps each TCGA **Tissue Source Site (TSS) code** to the institution that contributed the tissue and to the TCGA project.

- The challenge's `hospital_site` column is the TSS code, which is also the second field of the patient barcode (`TCGA-<TSS>-<participant>`).
- `tcga_project` is `COAD` (colon adenocarcinoma) or `READ` (rectum adenocarcinoma).
- Only the 34 codes that occur in this challenge are listed.
- `institution_short` is our own abbreviation, used for plot labels.

Source: the GDC "Tissue Source Site Codes" table,
<https://gdc.cancer.gov/resources-tcga-users/tcga-code-tables/tissue-source-site-codes>.
It was retrieved on 2026-11-27. Institution names are copied verbatim, including the original capitalisation.

The table matters for validation design because **one institution can have several TSS codes**, for example one for its colon cases and one for its rectal cases. See `docs/DATA.md`, section 5.
