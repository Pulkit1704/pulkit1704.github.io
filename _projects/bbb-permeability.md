---
layout: page
title: Blood Brain Barrier Permeability Predictor
order: 1
category: Machine Learning
technologies:
  - Python
  - PyTorch
  - RDKit
  - GNN
---

## Introduction

The blood-brain barrier (BBB) is a highly selective biological barrier that protects the brain by regulating which substances can enter from the bloodstream. While essential for brain protection, it also presents a major challenge in drug development, as many promising drug candidates cannot effectively reach their intended targets in the central nervous system.

Predicting BBB permeability can help identify potential CNS drug candidates early in the drug discovery process.

This project uses Graph Neural Networks (GNNs) to predict whether a small molecule can cross the blood-brain barrier, learning directly from its molecular structure rather than relying solely on conventional molecular descriptors.

## The ML Pipeline

### From Molecules to Graphs

Molecules are represented as SMILES strings, but instead of treating them as plain text, they are converted into molecular graphs using RDKit.

Each graph captures the structure and chemistry of a molecule:

* **Nodes (Atoms)**: Encoded with features such as atomic number, degree, formal charge, hybridization and aromaticity.

* **Edges (Bonds)**: Capture bond type, conjugation, ring membership and stereochemistry.

This allows the model to learn directly from the molecular structure and the relationships between atoms.

### Learning Graph representation

At the heart of the pipeline is a Graph Isomorphism Network with Edge Features (GINE), implemented using PyTorch Geometric.

Unlike standard GIN, GINE incorporates bond information during message passing. This is particularly useful for molecular data, where the type of bond connecting two atoms can be just as important as the atoms themselves.

The network progressively learns molecular representations by aggregating information from neighboring atoms. Graph-level pooling then combines these learned features into a single molecular representation, which is passed to a classification head to predict BBB permeability.

### Training and Evaluation

The model was trained as a binary classifier using molecular data from two publicly available sources:
<!-- TODO: add the links to the databases-->
* **BBBP**: Blood-brain barrier permeability dataset.

* **B3DB**: Blood-Brain Barrier Database.

Rather than relying on a conventional random split, the evaluation uses Bemis-Murcko scaffold splitting.

Two molecules can have very similar structures and behave similarly. A random split can accidentally place structurally related molecules in both training and testing sets, making performance look better than it really is.

Scaffold splitting separates molecules based on their core chemical frameworks, providing a more challenging test of how well the model handles unfamiliar molecular structures.

## Model Performance


**Accuracy**: 83%

**Macro F1-score**: 0.81

The model achieves a macro F1-score of 0.81 on the held-out test set, demonstrating its ability to distinguish between BBB-permeable and non-permeable molecules under scaffold-based evaluation.