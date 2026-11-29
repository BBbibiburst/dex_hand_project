# 图稿清单

五张第五章原图全部替换；第三章新增两图，第四章新增一图。所有图有PDF、SVG及PNG版本。

|图号|正文页|资产|来源|
|---|---|---|---|
|3-1|32|thesis/figures/ch05_revision_20261129/object_catalog_current_100.pdf|objects_and_progress_sources.json|
|3-2|33|thesis/figures/ch05_revision_20261129/object_selection_statistics.pdf|objects_and_progress_sources.json|
|4-6|59|thesis/figures/ch05_revision_20261129/collection_target_progress.pdf|objects_and_progress_sources.json|
|5-1|67|thesis/figures/ch05_revision_20261129/gmm_prior_dictionary_evidence.pdf|ch05_figures_sources.json|
|5-2|68|thesis/figures/ch05_revision_20261129/gmm_candidate_recorded_selection.pdf|ch05_figures_sources.json|
|5-3|71|thesis/figures/ch05_revision_20261129/dual_vae_temporal_conditional.pdf|ch05_figures_sources.json|
|5-4|74|thesis/figures/ch05_revision_20261129/translator_gradient_training_deployment.pdf|ch05_figures_sources.json|
|5-5|76|thesis/figures/ch05_revision_20261129/frozen_validation_protocol_and_instances.pdf|ch05_figures_sources.json|

模型图是几何投影，非实机照片；GMM密度为冻结统计参数的静态求值，不是重新拟合。候选评分来自train_000保存记录；VAE和Translator为源码结构图，未执行模型。评价图读取既有Validation标量CSV，不读取预测或Test/Holdout数组。
