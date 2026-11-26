# Making the repository public: audit, document plan and M17 checklist

Prepared on 2026-11-26 on branch chore/release (from feat/report), before any final result. No repository setting
has been changed and the history has not been rewritten.

Human decisions (2026-11-26):
- The author is Enrique Rodríguez Camacho.
- The history is kept as it is, because the provenance depends on the shas.
- From now on this repository commits with the GitHub noreply address (repo-level git config).
- Document plan approved. PROGRESS.md and the DGX docs were moved to docs/dev/, and the personal paths in them were
  replaced by <WINDOWS_DOWNLOADS> and <DGX_HOME>. scripts/dgx/make_bundles.sh now takes WINDOWS_DOWNLOADS from the
  environment.
- docs/proposals/ is deleted when the narrower guard is applied.
- .claude/ and CLAUDE.md stay, with a README section on how the project was developed.
- docs/PREREGISTRATION.md is frozen. Its line "hash goes into PROGRESS.md" stays as a historical reference; the file
  now lives at docs/dev/PROGRESS.md.

## 1. Secrets and personal data in the history

Scope: `git log -p --all` (148 commits across all local and remote branches; 44 652 patch lines). gitleaks and trufflehog
are not installed, so the scan used their main rules as regular expressions.

| Check | Result |
|---|---|
| Token formats (GitHub ghp_/github_pat_/gho_, AWS AKIA, private keys, Slack, OpenAI sk-, Google AIza, Hugging Face hf_) | none |
| Kaggle credentials (`"username"` / `"key"` JSON, KAGGLE_KEY, KAGGLE_USERNAME) | none; `kaggle.json` and `.kaggle/` appear only in .gitignore and in a test that checks they are never read |
| Generic `password` / `secret` / `api_key` / `token` assignments with a literal value | none |
| GitHub tokens in scripts | none; bootstrap.sh asks for the token interactively (GIT_ASKPASS, never written) and refuses a remote URL that contains credentials |
| `/home/enriquerodriguezcamacho` | none |
| The laptop's Windows user folder (`/mnt/c/Users/<user>`, `C:\Users\<user>`) | 18 lines; in the current tree in docs/dev/PROGRESS.md, docs/dev/DGX_QUEUE.md, docs/dev/DGX_RUNBOOK.md, docs/dev/M14_DGX_RUNBOOK.md and the default OUT of scripts/dgx/make_bundles.sh |
| `hpc.comillas.edu` | none |
| `202213390@alu.comillas.edu` | not in any file, but it is the author and committer e-mail of 147 of the 148 commits (the other one uses the GitHub noreply address) |
| Institution / machine | "ICAI DGX", H200 MIG slice, driver and CUDA versions in docs/dev/DGX_STATUS.md, DGX_RUNBOOK.md, docs/dev/PROGRESS.md and decisions.md (D-035); `<DGX_HOME>/XAI/...` and `<DGX_HOME>/ondemand/xfer` paths in the DGX scripts and runbooks |

Options for the student e-mail in commit metadata (decision for the human; nothing done):

- **Leave it.** It identifies the author's university account; it is not a secret.
- **Rewrite** with `git filter-repo --mailmap` to the GitHub noreply address, then force-push every branch and tag. This
  changes every commit sha. The provenance of the results depends on those shas: run ids such as `_597f401`,
  `_09a2650` and `_1f5de3d`, the D-035/D-043 import checks, `.m14_chain_sha`, and the `dgx-queue-*` tags. A rewrite
  would leave those references pointing at shas that no longer exist in the public history.
- **Middle way.** Keep the history and set `git config user.email <id>+<user>@users.noreply.github.com` for every
  future commit, on the laptop and on the DGX.

Recommendation: the middle way. If the e-mail must go, the rewrite has to happen before the release and the shas in
docs/decisions.md and results would need a mapping table.

## 2. Which documents stay public

| Path | Proposal | Why |
|---|---|---|
| docs/SPEC.md, MILESTONES.md, PREREGISTRATION.md, CLINICAL_MASKS.md, FIGURES.md, THIRD_PARTY.md | keep | the design the results are judged against |
| docs/decisions.md | keep | the deviation log is the main evidence of honest reporting; also cited by the report |
| docs/model_card.md, data_card.md, gallery.md, README, LICENSE, CITATION.cff | keep | public face of the project |
| docs/M14_frozen_models.yaml, m14_inputs_manifest.json, m14_expected_dev_params.json | keep | needed to verify the frozen run |
| docs/dev/PROGRESS.md | move to docs/dev/PROGRESS.md and replace the Windows paths with `<downloads>` | a session-by-session handoff log: useful provenance (incidents, critic verdicts) but internal in tone and full of machine paths |
| docs/dev/DGX_STATUS.md, DGX_QUEUE.md, DGX_RUNBOOK.md, M14_DGX_RUNBOOK.md | move to docs/dev/ and replace personal paths with placeholders | operational notes for one cluster; they document how the official numbers were produced, so moving keeps them without presenting them as user documentation |
| docs/proposals/ | delete after the narrower guard is applied (it will then live in .claude/hooks/) | a pending proposal, not documentation |
| .claude/ (agents, rules, hooks, skills, settings.json), CLAUDE.md | keep, with one line in the README | the rules and guards are part of the method (leakage hooks, pre-registration freeze, critic agents) and show how AI assistance was constrained; settings.local.json is git-ignored and never committed |
| scripts/dgx/*, scripts/kaggle/* | keep; make the default paths in make_bundles.sh come from an environment variable | they reproduce the compute path; only the default path is personal |

## 3. M17 checklist

- [ ] **Clean-clone reproduction** (the M17 verification command). `make fetch-checkpoints` now runs
  `scripts/release_checkpoints.py --fetch`. It downloads `checkpoints_v1.0.tar.gz` and its `.sha256` from the v1.0
  release, checks the archive, refuses unsafe members, verifies every file against the inner manifest, and never
  overwrites a file. Build the asset with `--pack --out <dir>`: a local test gave 275 MiB (336 files, 42 runs) and a
  verified fetch.
- [ ] **Branch protection with a ruleset** on master: block deletion, block force pushes, require the `test` job of
  the `ci` workflow. On a private repository this needs a paid plan, so apply it right after making the repository
  public:
  ```bash
  gh api -X POST repos/enriquerodriguezcamacho/ecg-xai-audit/rulesets --input - <<'JSON'
  {"name": "protect-master", "target": "branch", "enforcement": "active",
   "conditions": {"ref_name": {"include": ["~DEFAULT_BRANCH"], "exclude": []}},
   "rules": [{"type": "deletion"}, {"type": "non_fast_forward"},
             {"type": "required_status_checks", "parameters": {"strict_required_status_checks_policy": false,
               "required_status_checks": [{"context": "test"}]}}]}
  JSON
  ```
- [ ] **Description and topics:**
  ```bash
  gh repo edit --description "Pre-registered audit of the explanations of a 12-lead ECG classifier (PTB-XL): sanity checks, faithfulness, artefact control, explanation-driven actions" \
    --add-topic explainable-ai --add-topic ecg --add-topic ptb-xl --add-topic interpretability \
    --add-topic pre-registration --add-topic pytorch --add-topic model-auditing
  ```
- [ ] **Visibility:** `gh repo edit --visibility public --accept-visibility-change-consequences`, only after sections
  1 and 2 are settled.
- [ ] **Release v1.0** (after the final report): `gh release create v1.0 report/main.pdf <assets> --title "v1.0" --notes-file <notes>`.
  Assets:
  - **report/main.pdf**: the report itself.
  - **checkpoints_597f401.tar.gz**: the 42 frozen runs (about 300 MB compressed, under the 2 GB asset limit) plus
    their sha256 manifest. `make fetch-checkpoints` reads this one.
  - **results_public.tar.gz**: the metrics and figures without the attribution maps. It contains
    - results/final (the preds/ folder holds per-record fold-10 logits and PTB-XL labels; PTB-XL is CC BY 4.0, so
      this can be shared with attribution, or left out if size matters);
    - results/tables and results/figures_final;
    - the battery outputs: summary.csv, verdicts.json and the per-sample parquet tables;
    - results/reliance, results/global and results/repro;
    - not the results/xai stores (about 0.5 GB of maps, recomputable from the checkpoints with `make xai`).
- [ ] **Zenodo** (optional): connect the repository in Zenodo before publishing the release, so v1.0 gets a DOI.
  Then add `doi` and `date-released` to CITATION.cff.
- [ ] **README:** link the gallery, the report PDF from the release, the release assets and the DOI. Add one line on
  the licence, and one on how AI assistance was used and constrained (.claude/).
- [ ] **Final rubric review** recorded in docs/dev/PROGRESS.md, which then moves to docs/dev/.
