# 38 Reviewed Papers

## Overview

This folder contains the **38 full-text PDF articles** included in the systematic review of machine learning applications for Type 2 Diabetes prediction (2022-2026).

These papers were selected following **PRISMA 2020** guidelines from an initial pool of 847 records across 5 databases (PubMed, Scopus, Web of Science, IEEE Xplore, Google Scholar).

## Selection Process

```
847 records identified --> 234 duplicates removed --> 613 screened
--> 489 excluded by title/abstract --> 124 full-text assessed
--> 86 excluded --> 38 included in final synthesis
```

**Inter-rater reliability:** Cohen's kappa = 0.87

## Inclusion Criteria

1. Original research article (peer-reviewed)
2. Uses at least one ML/DL model
3. Applies to Type 2 Diabetes (prediction, management, complications, mortality, cost)
4. Published January 2022 -- March 2026
5. Reports at least one quantitative performance metric
6. Written in English

## Exclusion Criteria

1. Review articles, editorials, letters, commentaries
2. Exclusively Type 1 or gestational diabetes
3. Image-only diagnosis (retinal imaging without clinical features)
4. Conference abstracts without full methodology
5. Sample size < 100

## Mapping to Citations

Each paper is cited in the manuscript as `sr01` through `sr38`. The mapping between filenames and citation keys is defined in `paper/references.bib`. The metadata for all 38 papers is also available in `data/evidence_extraction.csv`.

## Study Characteristics

| Attribute | Distribution |
|-----------|-------------|
| **Countries** | China (45%), USA (15%), Iran (10%), South Korea (8%), India (8%), Others (14%) |
| **Tasks** | Onset prediction (40%), Complications (35%), Mortality (10%), Cost (10%), Other (5%) |
| **Top Models** | XGBoost (60%), Random Forest (53%), Logistic Regression (47%), Deep Learning (37%) |
| **Sample Sizes** | 320 to 13.5 million (median ~8,240) |

## Related Files

- `data/evidence_extraction.csv` -- Structured data extracted from all 38 papers
- `paper/references.bib` -- BibTeX entries (sr01-sr38) with real metadata
- `docs/systematic_review.md` -- Full systematic review methodology and findings
