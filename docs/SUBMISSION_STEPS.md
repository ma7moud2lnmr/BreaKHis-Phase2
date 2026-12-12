# Finish GitHub and Moodle submission

The paper, notebook outputs, result exports, interpretation and five actual MLflow screenshots are prepared. The group repository has not yet been created or verified. Each member's own contribution must appear in the GitHub history.

## 1. Create the group repository

1. Sign in to GitHub in your browser and create a repository named **BreaKHis-Phase2** (or your instructor's required name).
2. Choose visibility according to the course rules. If private, give the instructor the required access. Do not assume a private URL is readable by the instructor.
3. Use **Add file → Upload files**. Unzip the prepared package and upload the **contents** of its folder so README.md is at the repository root.
4. Include `notebooks/`, `reports/`, `results/`, `evidence/`, `docs/`, `environment/`, `registry_metadata/`, README.md, requirements.txt and .gitignore. Individual files are below GitHub's ordinary browser-upload size limit; the notebook is about 4.7 MB.
5. The submitting member commits the files from their own account with an accurate message, such as “Add Phase 2 notebook, measured results and MLflow evidence.” Do not claim another member authored that commit.

These steps follow [GitHub's file-upload instructions](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository). GitHub currently allows up to 100 files per browser upload and 25 MiB per file. The prepared repository is checked against those limits.

No VS Code is needed. The source code is inside the notebook, and the files can be uploaded through GitHub's website.

## 2. Record each member's real contribution

Add the second member as a collaborator if needed. Both members must review and contribute their own substantive work using their own accounts. For example, one may verify the audit/split and document those checks, while the other reviews evaluation and explanation limitations and improves the discussion. Commit the actual contribution and be prepared to explain it. Do not create cosmetic commits or backdate work just to imitate participation.

## 3. Check the published repository

- Open README.md and confirm links to the notebook, paper, result tables and screenshots work.
- Open the notebook on GitHub and confirm outputs and graphs are present.
- Confirm all five screenshot files are readable.
- Confirm the history contains each member's own actual contribution.
- Retain raw data and complete trained/registered model artifacts in Drive; they are intentionally excluded from the repository.
- Keep `models/DenseNet121_backbone.keras`, which was not included in the downloaded full-project ZIP. Its continued presence in Drive was confirmed by the user.

## 4. Submit on Moodle

Follow the course brief's single group submission rule. Submit:

1. **The actual GitHub repository URL.** It cannot be filled in until the repository exists.
2. **reports/Phase2_Updated_Paper.pdf**.
3. **The MLflow screenshots**, individually or in the evidence ZIP if Moodle accepts it. They include the run list, two parameter/metric comparisons, champion version 2 and challenger version 1.

Read the paper and discussion guide before submission. Confirm the title-page names/IDs, preserve the reported limitations and submit before the course deadline shown in Moodle. No deadline was supplied in the provided brief, so none is invented here.

## Status

| Item | Status |
|---|---|
| Source code in a single notebook, saved with outputs | Prepared |
| Audit, grouped split, baseline and two main models | Completed in supplied run |
| Validation tuning and one final test per finalist | Completed in supplied run |
| Metrics, internal fold variability and error figures | Included |
| MLflow exported run table and real UI screenshots | Included |
| Registered versions and champion/challenger evidence | Included |
| LIME global/local views, sanity diagnostics and limits | Included |
| Written explanation observations | Prepared from actual saved outputs, non-clinical |
| Updated PDF with numbered references and all 15 graphs | Prepared |
| GitHub repository URL and individual member commits | Pending group accounts |
| Moodle submission and instructor discussion | Group action required |
