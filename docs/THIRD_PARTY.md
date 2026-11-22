# Third-party code, data and models

Record every external repository whose code is adapted, in the same commit as the adaptation.
Code from GPL-licensed repositories is never copied (re-implement from the paper and cite).

| Item | Source (repo / URL) | Commit or version | License | How it is used | Files |
|---|---|---|---|---|---|
| PTB-XL v1.0.3 | physionet.org/content/ptb-xl/1.0.3 | 1.0.3 | CC BY 4.0 | data (downloaded, not redistributed) | scripts/download_data.sh |
| PTB-XL+ v1.0.1 | physionet.org/content/ptb-xl-plus | 1.0.1 | CC BY 4.0 | features, ECGDeli fiducials | scripts/download_data.sh |
| ecg_ptbxl_benchmarking | github.com/helme/ecg_ptbxl_benchmarking | — | GPL-3.0 | NOT copied; architectures re-implemented from the paper description (Strodthoff et al. 2021) | src/ecgxai/models/ |
| TIMING | github.com/drumpt/TIMING | VERIFY | VERIFY | re-implemented from the paper (Jang et al., ICML 2025); code consulted only if license permits | src/ecgxai/xai/timing.py |
| time-interpret (tint) | pypi.org/project/time-interpret | 0.3.0 | VERIFY | optional, side env only (Tier 3) | envs/tint/ |
