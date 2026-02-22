# SVD Image Compression

Image compression using Singular Value Decomposition (SVD), implemented from scratch with NumPy.

## Overview

Demonstrates how SVD can be used to compress images by retaining only the most significant singular values. Shows the tradeoff between compression ratio and image quality across different rank approximations.

## Key Results

- **Rank-50 approximation:** 17x compression with <6% error
- **99.7% energy retention** at rank-50 (perceptual quality threshold)
- Compression ratio scales linearly with rank reduction

## How It Works

Any image matrix A can be decomposed as A = U S V^T. By keeping only the top-k singular values and their corresponding vectors, we get a rank-k approximation that captures the most important structure of the image.

Storage comparison:
- Original (m x n): m*n values
- Rank-k approximation: k*(m + 1 + n) values
- Compression ratio: (m*n) / (k*(m+n+1))

## Techniques Used

- **SVD decomposition** via numpy.linalg.svd
- **Rank-k approximation** — truncated reconstruction
- **Frobenius norm error** — quantifies reconstruction quality
- **Energy analysis** — cumulative singular value energy retention

## Tech Stack

- Python 3, NumPy, matplotlib
- Jupyter Notebooks

## How to Run

`bash
pip install numpy matplotlib jupyter
jupyter notebook
`

Open SVD_Walkthrough.py or the notebook and run all cells.

## Background

Built to demonstrate numerical linear algebra concepts: matrix factorization, low-rank approximation, and the relationship between singular values and image information content.
