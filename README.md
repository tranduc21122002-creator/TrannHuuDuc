1. Project Overview
Sentiment analysis in the Vietnamese context presents unique challenges such as the lack of inflectional morphology, heavy dependence on context, and the frequent use of negation and intensifiers. This study aims to bridge the gap between computational results and linguistic insights.
2. Dataset Description
Source: Approximately 8,000 sentences collected from student feedback in an educational context.
Labels: Each instance is annotated as Positive, Negative, or Neutral.
Preprocessing: The text is standardized to lowercase and tokenized using the underthesea library to ensure correct segmentation of Vietnamese compound words.
3. Methodology
Feature Extraction: TF-IDF (Term Frequency-Inverse Document Frequency) is used to convert text into numerical vectors, with a limit of 5,000 features to control dimensionality.
Models:
Naive Bayes: A probabilistic classifier that assumes feature independence.
Logistic Regression: A discriminative model that learns relationships between features to capture more complex patterns.
Split: The dataset is divided into training (70%) and testing (30%) subsets using stratified sampling.
4. Evaluation Results
The experimental results indicate that Logistic Regression consistently outperforms Naive Bayes across all standard metrics:
Metric	Naive Bayes	Logistic Regression
Accuracy	0.74 	0.80 
Precision	0.75 	0.80 
Recall	0.74 	0.80 
F1-score	0.72 	0.80 

5. Key Findings & Error Analysis
Model Performance: Logistic Regression is better at handling subtle variations and context-dependent expressions compared to the independence assumption of Naive Bayes.
Linguistic Challenges: Both models struggle with negation (e.g., "không tốt" being classified as positive) because they rely on surface-level lexical features rather than capturing the scope of negation.
Neutral Sentiment: Interpreting neutral sentences remains difficult as they lack strong sentiment indicators.
6. Requirements
To run the implementation found in the appendices, the following Python libraries are required:
pandas 
scikit-learn 
underthesea 
numpy 
matplotlib 
Author: TRẦN HỮU ĐỨC Course: An Introduction to Computational Linguistics Institution: HO CHI MINH CITY UNIVERSITY OF FOREIGN LANGUAGES - INFORMATION TECHNOLOGY (HUFLIT)
