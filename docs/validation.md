# Release validation

The release checks used the local macOS arm64 workstation. The training tensor checks used Python 3.12.7 and PyTorch 2.15.0 on CPU. The standard-library checks also ran with Python 3.15.2.

| Check | Result | Scope |
| --- | --- | --- |
| Python syntax and CPU entry points | Passed | Compiled all 18 Python files. Exercised mining, split, export, trainer, verifier, and figure CLI help without loading a model. The byte-pinned GPU launcher imports Transformers before parsing arguments, so its help path was blocked in this environment. |
| Unit tests with PyTorch | 7 passed | Tests cover a reviewed Git candidate with a mocked tokenizer, exact grounding and edit, exclusion matching, grouped splits, split checksums, matched export, and causal loss and ablation. |
| Unit tests with the standard library | 6 passed, 1 skipped | The skipped test needs PyTorch for the tensor comparison. |
| Fixture and archived SFT splits | Passed | Active and frozen trainers passed fixture preflight. The V2 159/40 split and both Experiment 9 179/40 splits passed integrity and CPU loss checks. |
| V2 splitter equivalence | Passed | The adapted exporter reproduced the archived train, validation, and split membership JSONL bytes from authorized local inputs. |
| Historical code preservation | Passed | The active trainer and the three frozen Experiment 9 scripts match the originals byte for byte. |
| Archived analysis reruns | Passed | Independently reran the V2 and Experiment 9 extraction on the private archive. Both pairs of CSV and JSON outputs matched the archived analyses byte for byte. |
| Public metric regeneration | Passed | The released categorical evidence regenerates `analysis/metrics.json` byte for byte. |
| Six figures | Passed | All archived PNGs match the source draft assets byte for byte. Regenerated all six from release measurements and inspected them. Two runs with Pillow 12.2.0 and a local font produced identical generated files. The generated images differ from the archived PNGs. |
| Repository and article links | Passed locally | Checked relative targets and headings, and parsed the article with Pandoc. The article retained six figures, the original equation, numerical findings, and related-work citations. GitHub links require publication. |
| Release file scan | Passed | Inspected staged content and file modes. Only the six original PNGs are binary. The largest file is 201,475 bytes and the staged content totals under 1 MB. The targeted scan reported zero matches for common secret formats, cloud resource identifiers, personal paths, private Notion links and benchmark task identifiers. |

## Checks outside the local run

- Native vLLM parser and SWE-Gemma replay require the compatible Linux harness, its separately distributed dependencies, and authorized inputs. The 199 native mechanical passes and the 12 behavioral checks are archived results. The local release checks did not recreate them.
- The frozen schedule report is archived evidence. The released verifier still requires the matching Transformers/Accelerate environment and the original freeze assets. This release check exercised the frozen trainer preflight.
- The saved mocked runner and parser-to-recorder controls support the article. Their exact archived harness environment was unavailable during this release check.
- Model fitting, GPU serving, full task evaluation, and matched next-action scoring were not rerun. Local CPU loss checks leave live model behavior and performance unmeasured.
- Competition rules, author ownership and upstream attribution are reviewed separately from the automated file scan. [Publication review](publication-safety.md)
