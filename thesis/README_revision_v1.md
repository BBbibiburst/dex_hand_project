# Thesis revision V1 source package

This is an independent revision copy. The original uploaded PDF/source archive were not overwritten.

## Changed source files
- `body/ch01_introduction.tex`
- `body/ch02_simulation_platform.tex`
- `body/ch03_grasp_demonstrations.tex`
- `body/ch04_multimodal_data.tex`
- `body/ch05_sections/section_5_1.tex`
- `body/ch05_sections/section_5_4.tex`
- `body/ch05_sections/section_5_6.tex`
- `body/ch06_adversarial_evaluation.tex`
- `body/ch06_sections/section_6_1_shared_vector_field.tex`
- `body/ch06_sections/section_6_3_multi_round_adversarial.tex`
- `body/ch06_sections/section_6_4_multiview_residual_refiner.tex`
- `body/ch06_sections/section_6_5_distribution_quality_and_input_preservation.tex`
- `back/appendix.tex`
- `reference.bib`

## Compile
Run in an environment with the thesis template's required fonts and TeX packages:

```bash
latexmk -xelatex -interaction=nonstopmode -halt-on-error thesis.tex
```

The separately supplied review PDF was compiled in a restricted environment using temporary fallback Latin sans/monospace fonts because the exact TeX Gyre Heros/Cursor font files were unavailable there. The original `hithesisbook.cls` is restored unchanged in this source package. Recompile here with the official fonts before submission.

No new model training, simulation, or real-robot experiment was started for this revision.
