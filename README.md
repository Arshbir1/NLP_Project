# Contradiction-Gated Entailment for Factual Consistency

An NLI-based factual consistency scoring system for evaluating whether generated summaries are supported by their source documents.

## Overview

This project develops a factual consistency evaluation pipeline using Natural Language Inference (NLI). The system uses a fine-tuned DeBERTa-v3-base model to identify entailment, neutrality, and contradiction between source documents and generated summaries.

The project explores multiple aggregation strategies for converting sentence-level NLI predictions into a document-level factual consistency score.

## Pipeline

Source Document
        |
        v
Sentence Segmentation
        |
        v
NLI Model
        |
        v
Entailment / Neutral / Contradiction Probabilities
        |
        v
Aggregation Strategies
        |
        v
Document-Level Consistency Score

## NLI Model

The core model is `microsoft/deberta-v3-base`, fine-tuned for three-way Natural Language Inference:

- Entailment
- Neutral
- Contradiction

The initial NLI backbone is trained using SNLI and MNLI data, followed by additional fine-tuning using VitaminC for fact verification.

The final model is used as the semantic reasoning component of the factual consistency scoring pipeline.

## Training Pipeline

The project is organized into three main stages:

1. NLI Backbone Training
2. VitaminC Fine-tuning
3. Temperature Scaling and Calibration

The NLI backbone is trained on approximately 550K SNLI + MNLI examples. VitaminC augmentation is subsequently used to improve contradiction detection and factual verification performance.

Temperature scaling is applied to calibrate the model's predicted probabilities before they are used by the downstream consistency scoring system.

## Factual Consistency Scoring

For each document-summary pair, the system computes NLI probabilities between relevant source and summary sentences.

The scoring framework considers:

- Entailment probability
- Contradiction probability
- Neutral probability
- Confidence margins
- Relevant document sentence selection
- Claim weighting
- Aggregation strategy

Instead of relying on a single maximum-entailment score, the project evaluates multiple strategies for combining sentence-level evidence into a document-level consistency score.

## Contradiction-Gated Scoring

The central approach explicitly incorporates contradiction evidence into the consistency score.

A summary claim with strong entailment evidence is rewarded, while evidence of contradiction reduces the resulting score. This helps distinguish genuinely supported claims from statements that are merely semantically related to the source.

The approach was evaluated across multiple aggregation strategies on the SummaC factual consistency benchmark.

## Datasets

### NLI Training

- SNLI
- MNLI
- VitaminC

### Factual Consistency Evaluation

The project uses the SummaC benchmark, including its available factual consistency evaluation datasets.

## Results

The fine-tuned NLI model achieved:

- 67.25% accuracy
- 2.54 percentage-point improvement over the baseline
- 1.02 percentage-point improvement over the evaluated ensemble

The scoring pipeline evaluates multiple aggregation strategies to study how different methods of combining NLI evidence affect factual consistency evaluation.

## Project Structure

```text
NLP_Project/
├── baseline_summac_zs.py
├── download_datasets.py
├── evaluate_summac_benchmark.py
├── scorer_all_strategies.py
├── scorer_sifid_cwcs.py
├── stage1_train_nli_backbone.py
├── stage2_finetune_vitaminc.py
├── stage3_temperature_calibration.py
├── new_results.json
└── improved_results.json
