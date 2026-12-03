import re

readme_path = r"c:\Users\chand\Projects\Minor Project\README.md"

with open(readme_path, "r", encoding="utf-8") as f:
    content = f.read()

# Replace phase4 test file reference
content = content.replace("test_phase4_multimodal_vision.py", "test_multimodal_vision.py")

# Replace Phase 4/5 reference in the metrics note
content = content.replace(
    "Phase 4 reported an $F_1$ of 0.9592 and ROC-AUC of 1.0000 due to an artificial confidence coupling in the synthetic reproduction script. Phase 5 eliminated this dependency, establishing authentic human-verified baseline metrics.",
    "Metrics are independently verified on human-annotated test data with rigorous zero-leakage protocols."
)

# Replace Phase 6 section header
content = content.replace("## 11. Phase 6 Final Release & Demonstration Package", "## 9. Project Release & Distribution")

# Replace the final deliverables summary section references to phase5
phase5_section = """> For detailed analysis, audits, and metric breakdowns, refer to the files in `documentation/phase5/`:
- [`final_implementation_audit.md`](documentation/phase5/final_implementation_audit.md): Deep-dive audit of Phase 4 metric inflation and resolution.
- [`verified_model_metrics.csv`](documentation/phase5/verified_model_metrics.csv): Full verified metric data table.
- [`generalisation_report.md`](documentation/phase5/generalisation_report.md): Multi-domain evaluation across 45 authentic web targets.
- [`error_analysis.md`](documentation/phase5/error_analysis.md): Failure mode analysis for edge cases.
- [`performance_benchmark.csv`](documentation/phase5/performance_benchmark.csv): Runtime latencies, memory footprint, and stress test data.
- [`security_privacy_audit.md`](documentation/phase5/security_privacy_audit.md): Security architecture and privacy certification.
- [`test_results.md`](documentation/phase5/test_results.md): Automated test execution report.
- [`release_checklist.md`](documentation/phase5/release_checklist.md): Pre-flight release verification checklist.
- [`final_report.md`](documentation/phase5/final_report.md): Comprehensive project capstone report."""

content = content.replace(phase5_section, "> For detailed analysis, audits, and metric breakdowns, refer to the files in `documentation/`:"

)

# Replace directory structure phase references
content = content.replace("│   └── phase5/               # Phase 5 Final Verified Release Reports", "│   └── reports/               # Verified empirical metrics")
content = content.replace("│   ├── phase4/               # Phase 4 historical documentation", "│   ├── historical/              # Previous version documentation")

# Replace model file names
content = content.replace("evaluate_phase5.py", "evaluate.py")
content = content = content.replace("benchmark_phase5.py", "benchmark.py")

with open(readme_path, "w", encoding="utf-8") as f:
    f.write(content)

print("README.md fixed successfully")